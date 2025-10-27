from flask import Flask, send_from_directory
from flask_socketio import SocketIO
import os
from demo import load_checkpoints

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

# Import socket events after initializing app and models
import socket_events

@app.route('/output/<filename>')
def uploaded_file(filename):
    """Serve the generated video file."""
    return send_from_directory(app.config['RESULT_FOLDER'], filename)


if __name__ == '__main__':
    # Run the Flask application
    socketio.run(app, debug=True)