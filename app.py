from flask import Flask, render_template, request, send_from_directory
from flask_socketio import SocketIO, emit
import os
import uuid
import base64
import imageio
import numpy as np
from skimage.transform import resize
from skimage import img_as_ubyte
from demo import load_checkpoints, make_animation
from animate import normalize_kp
import torch

# Initialize the Flask application
app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
socketio = SocketIO(app)

# Configure the upload and result folders
app.config['UPLOAD_FOLDER'] = 'Inputs'
app.config['RESULT_FOLDER'] = 'output'

# Global variables to store the models and keypoints
generator = None
kp_detector = None
source_image = None
kp_source = None
kp_driving_initial = None


@app.route('/')
def index():
    """Render the main page of the web application."""
    return render_template('index.html')


@app.route('/animate', methods=['POST'])
def animate():
    """Handle the animation process when the user uploads files."""
    global generator, kp_detector

    # Check if the required files are in the request
    if 'source_image' not in request.files or 'driving_video' not in request.files:
        return 'Missing files', 400

    # Get the uploaded files
    source_image_file = request.files['source_image']
    driving_video_file = request.files['driving_video']

    # Create the full paths for the uploaded files
    source_image_path = os.path.join(app.config['UPLOAD_FOLDER'], source_image_file.filename)
    driving_video_path = os.path.join(app.config['UPLOAD_FOLDER'], driving_video_file.filename)

    # Save the uploaded files
    source_image_file.save(source_image_path)
    driving_video_file.save(driving_video_path)

    # Load the source image and driving video
    source_image = imageio.imread(source_image_path)
    reader = imageio.get_reader(driving_video_path)
    fps = reader.get_meta_data()['fps']
    driving_video = []
    try:
        for im in reader:
            driving_video.append(im)
    except RuntimeError:
        pass
    reader.close()

    source_image = resize(source_image, (256, 256))[..., :3]
    driving_video = [resize(frame, (256, 256))[..., :3] for frame in driving_video]

    # Generate the animation
    predictions = make_animation(source_image, driving_video, generator, kp_detector, relative=True, adapt_movement_scale=True, cpu=False)

    # Generate a unique filename for the output video
    output_filename = f"{uuid.uuid4()}.mp4"
    output_video_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)

    # Save the animation
    imageio.mimsave(output_video_path, [img_as_ubyte(frame) for frame in predictions], fps=fps)

    # Render the main page with the generated video
    return render_template('index.html', result_video=output_filename)


@socketio.on('start_animation')
def start_animation(data):
    global source_image, kp_source, kp_driving_initial

    # Decode the source image
    source_image_data = base64.b64decode(data['source_image'].split(',')[1])
    source_image = imageio.imread(source_image_data)
    source_image = resize(source_image, (256, 256))[..., :3]

    # Pre-process the source image and get the keypoints
    with torch.no_grad():
        source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        source = source.cuda()
        kp_source = kp_detector(source)
        kp_driving_initial = None


@socketio.on('video_frame')
def handle_video_frame(data):
    global source_image, kp_source, kp_driving_initial

    # Decode the driving frame
    driving_frame_data = base64.b64decode(data['frame'].split(',')[1])
    driving_frame = imageio.imread(driving_frame_data)
    driving_frame = resize(driving_frame, (256, 256))[..., :3]

    # Animate the frame
    with torch.no_grad():
        driving = torch.tensor(driving_frame[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        driving = driving.cuda()
        kp_driving = kp_detector(driving)

        if kp_driving_initial is None:
            kp_driving_initial = kp_detector(driving)

        kp_norm = normalize_kp(kp_source=kp_source, kp_driving=kp_driving, kp_driving_initial=kp_driving_initial, adapt_movement_scale=True)
        out = generator(source, kp_source=kp_source, kp_driving=kp_norm)

        # Encode the animated frame and send it back to the client
        animated_frame = np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0]
        animated_frame = (animated_frame * 255).astype(np.uint8)
        animated_frame_data = imageio.imencode('.jpg', animated_frame)
        animated_frame_base64 = base64.b64encode(animated_frame_data).decode('utf-8')

        emit('animated_frame', {'frame': 'data:image/jpeg;base64,' + animated_frame_base64})


@socketio.on('connect')
def test_connect():
    emit('my response', {'data': 'Connected'})


@socketio.on('disconnect')
def test_disconnect():
    print('Client disconnected')


@app.route('/output/<filename>')
def uploaded_file(filename):
    """Serve the generated video file."""
    return send_from_directory(app.config['RESULT_FOLDER'], filename)


if __name__ == '__main__':
    # Run the Flask application
    socketio.run(app, debug=True, allow_unsafe_werkzeug=True)