import numpy as np
import datetime
import cv2
import torch
from absl import app, flags, logging
from absl.flags import FLAGS
from deep_sort_realtime.deepsort_tracker import DeepSort
from super_gradients.training import models
from super_gradients.common.object_names import Models
from PIL import Image
from IPython.display import display, clear_output
import time

username="admin"
password="ecerit2024"
ip="192.168.0.122"
rtsp="554"
s="/stream1"
url = f"rtsp://{username}:{password}@{ip}:{rtsp}{s}"
# Define command line flags
flags.DEFINE_string('model', r'yolo_nas_s', 'yolo_nas_l or yolo_nas_m or yolo_nas_s')
flags.DEFINE_string('video', url, 'path to input video or set to 0 for webcam')
flags.DEFINE_string('output', r'/home/ecgpu/Downloads/output/output.mp4', 'path to output video')
flags.DEFINE_float('conf', 0.6, 'confidence threshhold')
flags.DEFINE_integer('class_id', None, 'class id 0 for person check coco.names for others')
flags.DEFINE_integer('blur_id', None, 'class id to blurring the object')
track_history = {}

def main(_argv):
    # Initialize the video capture and the video writer objects
    video_cap = cv2.VideoCapture(FLAGS.video)
    fps = int(video_cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize the video writer object
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    writer = cv2.VideoWriter(FLAGS.output, fourcc, fps, (frame_width, frame_height))

    # Initialize the DeepSort tracker
    tracker = DeepSort(max_age=40)

    # Check if GPU is available, otherwise use CPU
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # Load the YOLO model
    model = models.get(FLAGS.model, checkpoint_path=r'/home/ecgpu/Downloads/yolo_nas_s/RUN_20240309_131514_869208/ckpt_best.pth',
    num_classes=2).to(device)

    # Load the COCO class labels the YOLO model was trained on
    classes_path = r"/home/ecgpu/Downloads/configs/drone.names"
    with open(classes_path, "r") as f:
        class_names = f.read().strip().split("\n")

    # Create a list of random colors to represent each class
    np.random.seed(42)  # to get the same colors
    colors = np.random.randint(0, 255, size=(len(class_names), 3))  # (80, 3)

    while True:
        # Start time to compute the FPS
        start = datetime.datetime.now()
        
        # Read a frame from the video
        ret, frame = video_cap.read()

        # If there is no frame, we have reached the end of the video
        if not ret:
            print("End of the video file...")
            break

        # Run the YOLO model on the frame

        # Perform object detection using the YOLO model on the current frame
        detect = model.predict(frame, iou=0.55, conf=FLAGS.conf)

        # Extract the bounding box coordinates, confidence scores, and class labels from the detection results
        bboxes_xyxy = torch.from_numpy(detect.prediction.bboxes_xyxy).tolist()
        confidence = torch.from_numpy(detect.prediction.confidence).tolist()
        labels = torch.from_numpy(detect.prediction.labels).tolist()
        # Combine the bounding box coordinates and confidence scores into a single list
        concate = [sublist + [element] for sublist, element in zip(bboxes_xyxy, confidence)]
        # Combine the concatenated list with the class labels into a final prediction list
        final_prediction = [sublist + [element] for sublist, element in zip(concate, labels)]

        # Initialize the list of bounding boxes and confidences
        results = []

        # Loop over the detections
        for data in final_prediction:
            # Extract the confidence (i.e., probability) associated with the detection
            confidence = data[4]

            # Filter out weak detections by ensuring the confidence is greater than the minimum confidence and with the class_id
            if FLAGS.class_id == None:
                if float(confidence) < FLAGS.conf:
                    continue
            else:
                if ((int(data[5] != FLAGS.class_id)) or (float(confidence) < FLAGS.conf)):
                    continue

            # If the confidence is greater than the minimum confidence, draw the bounding box on the frame
            xmin, ymin, xmax, ymax = int(data[0]), int(data[1]), int(data[2]), int(data[3])
            class_id = int(data[5])
            
            # Add the bounding box (x, y, w, h), confidence, and class ID to the results list
            results.append([[xmin, ymin, xmax - xmin, ymax - ymin], confidence, class_id])
            
            # Store tracking history for the current object
            track_id = len(track_history) + 1
            track_history[track_id] = []
            track_history[track_id].append((int((xmin + xmax) / 2), int((ymin + ymax) / 2)))

        # Update the tracker with the new detections
        tracks = tracker.update_tracks(results, frame=frame)
        # Initialize colors array with valid numeric values
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]  # Example: Red, Green, Blue
        
        # Loop over the tracks
        for track in tracks:
            # If the track is not confirmed, ignore it
            if not track.is_confirmed():
                continue

            # Get the track ID and the bounding box
            track_id = track.track_id
            ltrb = track.to_ltrb()
            class_id = track.get_det_class()
            x1, y1, x2, y2 = int(ltrb[0]), int(ltrb[1]), int(ltrb[2]), int(ltrb[3])
            
            # Store tracking history for the current object
            if track_id not in track_history:
                track_history[track_id] = []  # Initialize list if track_id not present
            track_history[track_id].append((int((x1 + x2) / 2), int((y1 + y2) / 2))) 
            
            
            # Get the color for the class
            color = colors[class_id % len(colors)]  # Use modulo to ensure within range of colors array
            
            # Plot tracks
            points = np.array(track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [points], isClosed=False, color=colors[class_id], thickness=2)

            
            # Get the color for the class
            color = colors[class_id]
            B, G, R = int(color[0]), int(color[1]), int(color[2])
            
            # Create text for track ID and class name
            text = str(track_id) + " - " + str(class_names[class_id])
            
            #Apply Gaussian Blur
            if FLAGS.blur_id is not None and class_id == FLAGS.blur_id:
                if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= frame.shape[1] and y2 <= frame.shape[0]:
                    frame[y1:y2, x1:x2] = cv2.GaussianBlur(frame[y1:y2, x1:x2], (99,99), 5)

            # Draw bounding box and text on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (B, G, R), 2)
            cv2.rectangle(frame, (x1 - 1, y1 - 20), (x1 + len(text) * 12, y1), (B, G, R), -1)
            cv2.putText(frame, text, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # End time to compute the FPS
        end = datetime.datetime.now()
        
        # Show the time it took to process 1 frame
        print(f"Time to process 1 frame: {(end - start).total_seconds() * 1000:.0f} milliseconds")
        
        # Calculate the frames per second and draw it on the frame
        fps = f"FPS: {1 / (end - start).total_seconds():.2f}"
        cv2.putText(frame, fps, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 8)

        cv2.imshow("Frame", frame)
        
        writer.write(frame)
        
        # Check for 'q' key press to exit the loop
        if cv2.waitKey(1) == ord("q"):
            break

    # Release video capture and video writer objects
    video_cap.release()
    writer.release()

    # Close all windows
    cv2.destroyAllWindows()

if __name__ == '__main__':
    try:
        app.run(main)
    except SystemExit:
        pass




