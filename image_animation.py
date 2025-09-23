import imageio
import torch
from tqdm import tqdm
from animate import normalize_kp
from demo import load_checkpoints
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from skimage import img_as_ubyte
from skimage.transform import resize
import cv2
import os
import argparse
import mediapipe as mp

def align_face(image):
    """Detect, align, and crop a face in an image."""
    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

    # Convert the image to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Process the image to detect face landmarks
    results = face_mesh.process(image_rgb)

    # If no face is detected, return None
    if not results.multi_face_landmarks:
        return None

    # Get the landmarks of the first detected face
    face_landmarks = results.multi_face_landmarks[0]
    
    # Get the bounding box of the face
    h, w, _ = image.shape
    x_min, y_min = w, h
    x_max, y_max = 0, 0

    for landmark in face_landmarks.landmark:
        x, y = int(landmark.x * w), int(landmark.y * h)
        if x < x_min:
            x_min = x
        if x > x_max:
            x_max = x
        if y < y_min:
            y_min = y
        if y > y_max:
            y_max = y

    # Add some padding to the bounding box
    x_min = max(0, x_min - 20)
    y_min = max(0, y_min - 20)
    x_max = min(w, x_max + 20)
    y_max = min(h, y_max + 20)

    # Crop the face from the image
    cropped_face = image[y_min:y_max, x_min:x_max]

    # Resize the face to a standard size
    resized_face = resize(cropped_face, (256, 256))

    return resized_face


if __name__ == '__main__':
    # Set up the argument parser
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input_image", required=True,help="Path to image to animate")
    ap.add_argument("-c", "--checkpoint", required=True,help="Path to checkpoint")
    ap.add_argument("-v","--input_video", required=False, help="Path to video input")
    ap.add_argument("--result_video", required=False, help="Path to output video")
    args = vars(ap.parse_args())

    print("[INFO] loading source image and checkpoint...")
    source_path = args['input_image']
    checkpoint_path = args['checkpoint']
    if args['input_video']:
        video_path = args['input_video']
    else:
        video_path = None

    if args['result_video']:
        output_path = args['result_video']
    else:
        output_path = 'output/test.avi'

    # Load the source image and align the face
    source_image = imageio.imread(source_path)
    source_image = align_face(source_image)
    if source_image is None:
        print("No face detected in the source image.")
        exit()
    source_image = resize(source_image,(256,256))[..., :3]

    # Load the generator and keypoint detector models
    generator, kp_detector = load_checkpoints(config_path='config/vox-256.yaml', checkpoint_path=checkpoint_path)

    # Create the output directory if it doesn't exist
    if not os.path.exists('output'):
        os.mkdir('output')

    # Set the animation parameters
    relative=True
    adapt_movement_scale=True
    cpu=False

    # Open the video capture
    if video_path:
        cap = cv2.VideoCapture(video_path) 
        print("[INFO] Loading video from the given path")
    else:
        cap = cv2.VideoCapture(0)
        print("[INFO] Initializing front camera...")

    # Set up the video writer
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out1 = cv2.VideoWriter(output_path, fourcc, 12, (256*3 , 256), True)

    # Convert the source image to the correct format
    cv2_source = cv2.cvtColor(source_image.astype('float32'),cv2.COLOR_BGR2RGB)

    # Process the video frame by frame
    with torch.no_grad() :
        predictions = []
        source = torch.tensor(source_image[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
        if not cpu:
            source = source.cuda()
        kp_source = kp_detector(source)
        count = 0
        while(True):
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame,1)

            # Align the face in the driving video frame
            frame = align_face(frame)
            if frame is None:
                continue

            frame1 = resize(frame,(256,256))[..., :3]
            
            if count == 0:
                source_image1 = frame1
                source1 = torch.tensor(source_image1[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)
                kp_driving_initial = kp_detector(source1)
            
            frame_test = torch.tensor(frame1[np.newaxis].astype(np.float32)).permute(0, 3, 1, 2)

            driving_frame = frame_test
            if not cpu:
                driving_frame = driving_frame.cuda()
            kp_driving = kp_detector(driving_frame)

            # Normalize the keypoints
            kp_norm = normalize_kp(kp_source=kp_source,
                                kp_driving=kp_driving,
                                kp_driving_initial=kp_driving_initial, 
                                use_relative_movement=relative,
                                use_relative_jacobian=relative, 
                                adapt_movement_scale=adapt_movement_scale)
            
            # Generate the animated frame
            out = generator(source, kp_source=kp_source, kp_driving=kp_norm)
            predictions.append(np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0])
            im = np.transpose(out['prediction'].data.cpu().numpy(), [0, 2, 3, 1])[0]
            im = cv2.cvtColor(im,cv2.COLOR_RGB2BGR)

            # Concatenate the source image, animated frame, and driving frame
            joinedFrame = np.concatenate((cv2_source,im,frame1),axis=1)
            
            # Display the result
            cv2.imshow('Test',joinedFrame)

            # Write the frame to the output video
            out1.write(img_as_ubyte(joinedFrame))
            count += 1

            # Break the loop if the 'q' key is pressed
            if cv2.waitKey(20) & 0xFF == ord('q'):
                break
        
    # Release the video capture and writer
    cap.release()
    out1.release()
    cv2.destroyAllWindows()