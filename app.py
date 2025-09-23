
from flask import Flask, render_template, request, send_from_directory
import os
import subprocess
import uuid

# Initialize the Flask application
app = Flask(__name__)

# Configure the upload and result folders
app.config['UPLOAD_FOLDER'] = 'Inputs'
app.config['RESULT_FOLDER'] = 'output'


@app.route('/')
def index():
    """Render the main page of the web application."""
    return render_template('index.html')


@app.route('/animate', methods=['POST'])
def animate():
    """Handle the animation process when the user uploads files."""
    # Check if the required files are in the request
    if 'source_image' not in request.files or 'driving_video' not in request.files:
        return 'Missing files', 400

    # Get the uploaded files
    source_image = request.files['source_image']
    driving_video = request.files['driving_video']

    # Create the full paths for the uploaded files
    source_image_path = os.path.join(app.config['UPLOAD_FOLDER'], source_image.filename)
    driving_video_path = os.path.join(app.config['UPLOAD_FOLDER'], driving_video.filename)

    # Save the uploaded files
    source_image.save(source_image_path)
    driving_video.save(driving_video_path)

    # Define the path to the checkpoint file
    checkpoint_path = './checkpoints/vox-cpk.pth.tar'

    # Generate a unique filename for the output video
    output_filename = f"{uuid.uuid4()}.mp4"
    output_video_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)

    # Construct the command to run the animation script
    command = [
        'python',
        'image_animation.py',
        '-i', source_image_path,
        '-c', checkpoint_path,
        '-v', driving_video_path,
        '--result_video', output_video_path
    ]

    # Run the animation script as a subprocess
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        return f"Error during animation: {e}", 500

    # Render the main page with the generated video
    return render_template('index.html', result_video=output_filename)


@app.route('/output/<filename>')
def uploaded_file(filename):
    """Serve the generated video file."""
    return send_from_directory(app.config['RESULT_FOLDER'], filename)


if __name__ == '__main__':
    # Run the Flask application
    app.run(debug=True)
