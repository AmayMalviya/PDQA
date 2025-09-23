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
from rembg import remove
from pydub import AudioSegment
import webrtcvad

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

# Global for voice dubbing
audio_vad_segments = []
current_dubbing_frame_time = 0 # in milliseconds

# Load the models once when the application starts
config_path = 'config/vox-256.yaml'
checkpoint_path = 'checkpoints/vox-cpk.pth.tar'
generator, kp_detector = load_checkpoints(config_path, checkpoint_path, cpu=True)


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
    predictions = make_animation(source_image, driving_video, generator, kp_detector, relative=True, adapt_movement_scale=True, cpu=True)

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
        # source = source.cuda() # Removed .cuda()
        kp_source = kp_detector(source)
        kp_driving_initial = None


@socketio.on('video_frame')
def handle_video_frame(data):
    global source_image, kp_source, kp_driving_initial

    # Decode the driving frame
    driving_frame_data = base64.b64decode(data['frame'].split(',')[1])
    driving_frame = imageio.imread(driving_frame_data)
    driving_frame = resize(driving_frame, (256, 256))[..., :3]

    # Background replacement logic
    background_mode = data.get('background_mode', 'none')
    custom_background_image_data = data.get('custom_background_image')
    solid_background_color = data.get('solid_background_color')

    # Convert driving_frame to RGBA for rembg
    # rembg expects a PIL Image or numpy array with 4 channels (RGBA)
    # Ensure driving_frame is 3 channels (RGB) before adding alpha
    if driving_frame.shape[-1] == 4: # If it's already RGBA, convert to RGB first
        driving_frame = driving_frame[..., :3]

    driving_frame_rgba = np.concatenate([driving_frame, np.full((driving_frame.shape[0], driving_frame.shape[1], 1), 255, dtype=np.uint8)], axis=-1)
    foreground_rgba = remove(driving_frame_rgba)

    # Composite foreground onto background
    if background_mode == 'image' and custom_background_image_data:
        # Decode and resize custom background image
        bg_image_bytes = base64.b64decode(custom_background_image_data.split(',')[1])
        bg_image = imageio.imread(bg_image_bytes)
        bg_image = resize(bg_image, (256, 256))[..., :3]
        # Ensure bg_image is also uint8 for compositing
        bg_image = img_as_ubyte(bg_image)
    elif background_mode == 'color' and solid_background_color:
        # Create a solid color background
        color_hex = solid_background_color.lstrip('#')
        rgb_color = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
        bg_image = np.full((256, 256, 3), rgb_color, dtype=np.uint8)
    else:
        bg_image = None # No custom background, or 'none' mode selected

    if bg_image is not None:
        # Extract alpha channel from foreground
        alpha = foreground_rgba[..., 3:] / 255.0
        # Composite foreground onto background
        processed_frame = (foreground_rgba[..., :3] * alpha + bg_image * (1 - alpha)).astype(np.uint8)
    else:
        # If no custom background, use the foreground with its original background (or transparent if rembg makes it so)
        # For 'none' mode, we want the original driving frame if rembg makes it transparent
        if background_mode == 'none':
            processed_frame = driving_frame # Use original driving frame if no background replacement
        else:
            processed_frame = foreground_rgba[..., :3] # Use foreground with transparent background (RGB)

    # Animate the frame
    with torch.no_grad():
        # Ensure processed_frame is float32 and has 3 channels for the model
        driving = torch.tensor(processed_frame[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        # driving = driving.cuda() # Removed .cuda()
        kp_driving = kp_detector(driving)

        global current_dubbing_frame_time, audio_vad_segments
        # Assuming each frame is processed at roughly 100ms intervals (10 FPS)
        # This needs to be more precise if the actual frame rate varies
        current_dubbing_frame_time += 100

        is_speaking = False
        for segment in audio_vad_segments:
            if segment['start'] <= current_dubbing_frame_time < segment['end']:
                is_speaking = True
                break

        if is_speaking:
            # Apply a small vertical displacement to simulate mouth opening
            # This is a very basic approximation and might need tuning
            # Assuming keypoints related to mouth are at certain indices
            # This part is highly dependent on the specific keypoint detector output
            # For demonstration, let's assume keypoints 5-10 are around the mouth
            # and we want to move them slightly down (increase y-coordinate)
            # You might need to inspect kp_driving structure to find correct indices
            # kp_driving['value'] is likely a tensor of shape [1, num_keypoints, 2 (x,y)]
            mouth_keypoint_indices = list(range(5, 11)) # Example indices, adjust as needed
            mouth_open_offset = 0.01 # Small offset, adjust as needed
            kp_driving['value'][0, mouth_keypoint_indices, 1] += mouth_open_offset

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


@socketio.on('start_dubbing')
def start_dubbing(data):
    print("Received start_dubbing event")
    global audio_vad_segments

    audio_data = base64.b64decode(data['audio_data'].split(',')[1])
    source_image_data = base64.b64decode(data['source_image'].split(',')[1])

    # Save audio to a temporary file
    audio_filename = f"{uuid.uuid4()}.wav"
    audio_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
    with open(audio_path, 'wb') as f:
        f.write(audio_data)

    # Process audio with pydub and webrtcvad
    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_channels(1).set_frame_rate(16000) # VAD requires 16kHz mono

    vad = webrtcvad.Vad(3) # aggressiveness mode (0-3)
    frames = audio[::30] # Process in 30ms chunks

    audio_vad_segments = []
    for i, frame in enumerate(frames):
        is_speech = vad.is_speech(frame.raw_data, 16000)
        if is_speech:
            audio_vad_segments.append({'start': i * 30, 'end': (i + 1) * 30})

    print(f"VAD segments: {audio_vad_segments}")

    # Clean up temporary audio file
    os.remove(audio_path)

    global current_dubbing_frame_time
    current_dubbing_frame_time = 0

    emit('dubbing_status', {'status': 'processing', 'message': 'Audio processed. Starting dubbing animation.'})


@app.route('/output/<filename>')
def uploaded_file(filename):
    """Serve the generated video file."""
    return send_from_directory(app.config['RESULT_FOLDER'], filename)


if __name__ == '__main__':
    # Run the Flask application
    socketio.run(app, debug=True, allow_unsafe_werkzeug=True)