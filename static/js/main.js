document.addEventListener('DOMContentLoaded', () => {
    const socket = io();

    // Left Column Elements
    const modelSelect = document.getElementById('model-select');
    const sourceImageInput = document.getElementById('source_image');
    const drivingVideoInput = document.getElementById('driving_video');
    const animateButton = document.getElementById('animate-button');
    const webcamButton = document.getElementById('webcam-button');
    const webcamFeed = document.getElementById('webcam-feed');
    const startButton = document.getElementById('start-button');
    const stopButton = document.getElementById('stop-button');
    const speedSlider = document.getElementById('speed-slider');
    const backgroundModeRadios = document.querySelectorAll('input[name="background_mode"]');
    const backgroundImageInput = document.getElementById('background_image_input');
    const backgroundColorInput = document.getElementById('background_color_input');
    const audioFileInput = document.getElementById('audio_file_input');
    const startDubbingButton = document.getElementById('start-dubbing-button');

    // Right Column Elements
    const animatedFrame = document.getElementById('animated-frame');
    const keypointsCanvas = document.getElementById('keypoints-canvas');
    const canvasContext = keypointsCanvas.getContext('2d');

    let stream;
    let intervalId;
    let selectedBackgroundMode = 'none';
    let customBackgroundImage = null;
    let solidBackgroundColor = '#000000';
    let audioFile = null;
    let animationSpeed = 1.0;

    // Event Listeners
    modelSelect.addEventListener('change', () => {
        const selectedModel = modelSelect.value;
        console.log(`Selected model: ${selectedModel}`);
        // You can emit a socket event here to inform the server about the model change
        socket.emit('model_change', { model: selectedModel });
    });

    animateButton.addEventListener('click', () => {
        const sourceImage = sourceImageInput.files[0];
        const drivingVideo = drivingVideoInput.files[0];

        if (!sourceImage || !drivingVideo) {
            alert('Please select a source image and a driving video.');
            return;
        }

        const formData = new FormData();
        formData.append('source_image', sourceImage);
        formData.append('driving_video', drivingVideo);

        fetch('/animate', {
            method: 'POST',
            body: formData
        })
        .then(response => response.text())
        .then(html => {
            const parser = new DOMParser();
            const doc = parser.parseFromString(html, 'text/html');
            const newResult = doc.querySelector('.result').innerHTML;
            document.querySelector('.result').innerHTML = newResult;
        })
        .catch(error => console.error('Error animating from video:', error));
    });

    webcamButton.addEventListener('click', async () => {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            webcamFeed.style.display = 'none';
            startButton.style.display = 'none';
            stopButton.style.display = 'none';
            stream = null;
            webcamButton.textContent = 'Use Webcam';
        } else {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                webcamFeed.srcObject = stream;
                webcamFeed.style.display = 'block';
                startButton.style.display = 'inline-block';
                stopButton.style.display = 'inline-block';
                webcamButton.textContent = 'Stop Webcam';
            } catch (err) {
                console.error('Error accessing webcam:', err);
                alert('Error accessing webcam: ' + err);
            }
        }
    });

    startButton.addEventListener('click', () => {
        const sourceImage = sourceImageInput.files[0];
        if (!sourceImage) {
            alert('Please select a source image first.');
            return;
        }

        const reader = new FileReader();
        reader.onload = function(event) {
            const sourceImage = event.target.result;
            socket.emit('start_animation', { source_image: sourceImage });

            intervalId = setInterval(() => {
                const canvas = document.createElement('canvas');
                canvas.width = webcamFeed.videoWidth;
                canvas.height = webcamFeed.videoHeight;
                const context = canvas.getContext('2d');
                context.drawImage(webcamFeed, 0, 0, canvas.width, canvas.height);
                const data = canvas.toDataURL('image/jpeg');
                socket.emit('video_frame', {
                    frame: data,
                    background_mode: selectedBackgroundMode,
                    custom_background_image: customBackgroundImage,
                    solid_background_color: solidBackgroundColor
                });
            }, 1000 / (10 * animationSpeed)); // Adjust frame rate based on speed
        };
        reader.readAsDataURL(sourceImage);
    });

    stopButton.addEventListener('click', () => {
        clearInterval(intervalId);
    });

    speedSlider.addEventListener('input', (event) => {
        animationSpeed = parseFloat(event.target.value);
    });

    backgroundModeRadios.forEach(radio => {
        radio.addEventListener('change', (event) => {
            selectedBackgroundMode = event.target.value;
            backgroundImageInput.style.display = (selectedBackgroundMode === 'image') ? 'block' : 'none';
            backgroundColorInput.style.display = (selectedBackgroundMode === 'color') ? 'block' : 'none';
        });
    });

    backgroundImageInput.addEventListener('change', (event) => {
        const file = event.target.files[0];
        if (file) {
            const reader = new FileReader();
            reader.onload = (e) => {
                customBackgroundImage = e.target.result;
            };
            reader.readAsDataURL(file);
        }
    });

    backgroundColorInput.addEventListener('input', (event) => {
        solidBackgroundColor = event.target.value;
    });

    audioFileInput.addEventListener('change', (event) => {
        audioFile = event.target.files[0];
        if (audioFile) {
            startDubbingButton.style.display = 'inline-block';
        } else {
            startDubbingButton.style.display = 'none';
        }
    });

    startDubbingButton.addEventListener('click', () => {
        if (!audioFile) {
            alert('Please upload an audio file first.');
            return;
        }

        const sourceImage = sourceImageInput.files[0];
        if (!sourceImage) {
            alert('Please select a source image first.');
            return;
        }

        const audioReader = new FileReader();
        audioReader.onload = function(audioEvent) {
            const audioData = audioEvent.target.result;
            const imageReader = new FileReader();
            imageReader.onload = function(imageEvent) {
                const sourceImage = imageEvent.target.result;
                socket.emit('start_dubbing', {
                    source_image: sourceImage,
                    audio_data: audioData,
                });
            };
            imageReader.readAsDataURL(sourceImage);
        };
        audioReader.readAsDataURL(audioFile);
    });

    // Socket.IO Event Handlers
    socket.on('animated_frame', (data) => {
        animatedFrame.src = data.frame;
        if (data.keypoints) {
            drawKeypoints(data.keypoints);
        }
    });

    socket.on('dubbing_status', (data) => {
        console.log(data.message);
    });

    // Helper Functions
    function drawKeypoints(keypoints) {
        canvasContext.clearRect(0, 0, keypointsCanvas.width, keypointsCanvas.height);
        canvasContext.fillStyle = 'red';
        keypoints.forEach(kp => {
            canvasContext.beginPath();
            canvasContext.arc(kp[0], kp[1], 3, 0, 2 * Math.PI);
            canvasContext.fill();
        });
    }
});