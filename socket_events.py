"""
This module handles the Socket.IO events for the real-time image animation application.
"""
from flask import render_template, request
from flask_socketio import emit
import base64
import imageio
import numpy as np
from skimage.transform import resize
from skimage import img_as_ubyte
from rembg import remove
from pydub import AudioSegment
import webrtcvad
import os
import uuid
import torch

from animate import normalize_kp
from app import app, socketio, generator, kp_detector, source_image, kp_source, kp_driving_initial, audio_vad_segments, current_dubbing_frame_time
from demo import make_animation


@app.route('/')
def index():
    """Render the main page of the web application."""
    return render_template('index.html')


@app.route('/animate', methods=['POST'])
def animate_route():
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
    """
    Handles the start of the animation process.
    """
    global source_image, kp_source, kp_driving_initial

    # Decode the source image
    source_image_data = base64.b64decode(data['source_image'].split(',')[1])
    source_image = imageio.imread(source_image_data)
    source_image = resize(source_image, (256, 256))[..., :3]

    # Pre-process the source image and get the keypoints
    with torch.no_grad():
        source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        kp_source = kp_detector(source)
        kp_driving_initial = None


@socketio.on('video_frame')
def handle_video_frame(data):
    """
    Handles a single video frame from the client.
    """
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
    if driving_frame.shape[-1] == 4:
        driving_frame = driving_frame[..., :3]

    driving_frame_rgba = np.concatenate([driving_frame, np.full((driving_frame.shape[0], driving_frame.shape[1], 1), 255, dtype=np.uint8)], axis=-1)
    foreground_rgba = remove(driving_frame_rgba)

    # Composite foreground onto background
    if background_mode == 'image' and custom_background_image_data:
        bg_image_bytes = base64.b64decode(custom_background_image_data.split(',')[1])
        bg_image = imageio.imread(bg_image_bytes)
        bg_image = resize(bg_image, (256, 256))[..., :3]
        bg_image = img_as_ubyte(bg_image)
    elif background_mode == 'color' and solid_background_color:
        color_hex = solid_background_color.lstrip('#')
        rgb_color = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
        bg_image = np.full((256, 256, 3), rgb_color, dtype=np.uint8)
    else:
        bg_image = None

    if bg_image is not None:
        alpha = foreground_rgba[..., 3:] / 255.0
        processed_frame = (foreground_rgba[..., :3] * alpha + bg_image * (1 - alpha)).astype(np.uint8)
    else:
        if background_mode == 'none':
            processed_frame = driving_frame
        else:
            processed_frame = foreground_rgba[..., :3]

    # Animate the frame
    with torch.no_grad():
        driving = torch.tensor(processed_frame[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        kp_driving = kp_detector(driving)

        global current_dubbing_frame_time, audio_vad_segments
        current_dubbing_frame_time += 100

        is_speaking = False
        for segment in audio_vad_segments:
            if segment['start'] <= current_dubbing_frame_time < segment['end']:
                is_speaking = True
                break

        if is_speaking:
            mouth_keypoint_indices = list(range(5, 11))
            mouth_open_offset = 0.01
            kp_driving['value'][0, mouth_keypoint_indices, 1] += mouth_open_offset

        if kp_driving_initial is None:
            kp_driving_initial = kp_detector(driving)

        kp_norm = normalize_kp(kp_source=kp_source, kp_driving=kp_driving, kp_driving_initial=kp_driving_initial, adapt_movement_scale=True)
        out = generator(source, kp_source=kp_source, kp_driving=kp_norm)

        animated_frame = np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0]
        animated_frame = (animated_frame * 255).astype(np.uint8)
        animated_frame_data = imageio.imencode('.jpg', animated_frame)
        animated_frame_base64 = base64.b64encode(animated_frame_data).decode('utf-8')

        emit('animated_frame', {'frame': 'data:image/jpeg;base64,' + animated_frame_base64})


@socketio.on('connect')
def test_connect():
    """
    Handles a client connection.
    """
    emit('my response', {'data': 'Connected'})


@socketio.on('disconnect')
def test_disconnect():
    """
    Handles a client disconnection.
    """
    print('Client disconnected')


@socketio.on('start_dubbing')
def start_dubbing(data):
    """
    Handles the start of the dubbing process.
    """
    print("Received start_dubbing event")
    global audio_vad_segments

    audio_data = base64.b64decode(data['audio_data'].split(',')[1])
    source_image_data = base64.b64decode(data['source_image'].split(',')[1])

    audio_filename = f"{uuid.uuid4()}.wav"
    audio_path = os.path.join(app.config['UPLOAD_FOLDER'], audio_filename)
    with open(audio_path, 'wb') as f:
        f.write(audio_data)

    audio = AudioSegment.from_file(audio_path)
    audio = audio.set_channels(1).set_frame_rate(16000)

    vad = webrtcvad.Vad(3)
    frames = audio[::30]

    audio_vad_segments = []
    for i, frame in enumerate(frames):
        is_speech = vad.is_speech(frame.raw_data, 16000)
        if is_speech:
            audio_vad_segments.append({'start': i * 30, 'end': (i + 1) * 30})

    print(f"VAD segments: {audio_vad_segments}")

    os.remove(audio_path)

    global current_dubbing_frame_time
    current_dubbing_frame_time = 0

    emit('dubbing_status', {'status': 'processing', 'message': 'Audio processed. Starting dubbing animation.'})
