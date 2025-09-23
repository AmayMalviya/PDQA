# Real-Time Image Animation

This project provides a real-time image animation application using a first-order motion model. You can animate a source image using a driving video, and the application will transfer the motion from the video to the image.

This is an enhanced version of the original project, with a user-friendly web interface, improved face alignment, and a refactored codebase.

![test demo](animate.gif)

## Features

*   **Web Interface:** An easy-to-use web interface for animating images. Upload a source image and a driving video, and the application will generate the animated video.
*   **Face Alignment:** The application automatically detects and aligns faces in the source image and driving video, which improves the quality of the animations.
*   **Command-Line Interface:** You can also use the command-line interface to animate images, which is useful for batch processing and testing.
*   **First-Order Motion Model:** The core of the application is the first-order motion model, which can animate objects of various types, not just faces.

## Setup and Installation

1.  **Create a virtual environment:**

    ```bash
    pip install virtualenv
    virtualenv env
    ```

2.  **Activate the virtual environment:**

    *   **Windows:** `env\Scripts\activate`
    *   **Linux/macOS:** `source env/bin/activate`

3.  **Install the required modules:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Download the pre-trained model:**

    Download the `vox-cpk.pth.tar` file from [here](https://drive.google.com/uc?id=1wCzJP1XJNB04vEORZvPjNz6drkXm5AUK) and place it in the `checkpoints` directory.

## Usage

### Web Interface

1.  **Start the Flask application:**

    ```bash
    python app.py
    ```

2.  **Open your web browser and go to `http://127.0.0.1:5000`**.

3.  **Upload a source image and a driving video.**

4.  **Click the "Animate" button.**

5.  **The animated video will be displayed on the page.**

### Command-Line Interface

You can also use the `demo.py` script to animate images from the command line.

**Example:**

```bash
python demo.py --config config/vox-256.yaml --driving_video path/to/driving_video.mp4 --source_image path/to/source_image.png --checkpoint checkpoints/vox-cpk.pth.tar --result_video result.mp4
```

## Credits

This project is based on the following research paper:

```
@InProceedings{Siarohin_2019_NeurIPS,
  author={Siarohin, Aliaksandr and Lathuilière, Stéphane and Tulyakov, Sergey and Ricci, Elisa and Sebe, Nicu},
  title={First Order Motion Model for Image Animation},
  booktitle = {Conference on Neural Information Processing Systems (NeurIPS)},
  month = {December},
  year = {2019},
  url = {https://github.com/AliaksandrSiarohin/first-order-model}
}
```

*   **Original Project:** [AliaksandrSiarohin/first-order-model](https://github.com/AliaksandrSiarohin/first-order-model)

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.