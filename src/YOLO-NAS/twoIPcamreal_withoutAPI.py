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

url1 = "https://192.168.0.111:8080/video"
url2 = "https://192.168.0.128:8080/video"


# Define command line flags
flags.DEFINE_string('model', r'yolo_nas_s', 'yolo_nas_l or yolo_nas_m or yolo_nas_s')
flags.DEFINE_string('video1', url1, 'URL or path to input video or set to 0 for webcam')
flags.DEFINE_string('video2', url2, 'URL or path to input video or set to 0 for webcam')
flags.DEFINE_string('output', r'C:\Users\Anirudh\OneDrive\Desktop\Project\output\output.mp4', 'path to output video')
flags.DEFINE_float('conf', 0.6, 'confidence threshold')
flags.DEFINE_integer('class_id', 1, 'class id 0 for person check coco.names for others')
flags.DEFINE_integer('blur_id', None, 'class id to blur the object')

track_history = {}

def main(_argv):
    # Initialize the video capture objects for both cameras
    video_cap1 = cv2.VideoCapture(FLAGS.video1)
    video_cap2 = cv2.VideoCapture(FLAGS.video2)
    
    fps1 = int(video_cap1.get(cv2.CAP_PROP_FPS))
    fps2 = int(video_cap2.get(cv2.CAP_PROP_FPS))
    
    frame_width1 = int(video_cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height1 = int(video_cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    frame_width2 = int(video_cap2.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height2 = int(video_cap2.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize the video writer object
    fourcc = cv2.VideoWriter_fourcc(*'MP4V')
    writer = cv2.VideoWriter(FLAGS.output, fourcc, fps1, (frame_width1 + frame_width2, max(frame_height1, frame_height2)))

    # Initialize the DeepSort tracker
    tracker = DeepSort(max_age=60)

    # Check if GPU is available, otherwise use CPU
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # Load the YOLO model
    model = models.get(FLAGS.model,checkpoint_path=r'C:\Users\Anirudh\OneDrive\Desktop\Project\data\ckpt_best.pth',
    num_classes=2).to(device)
    
    # Load the COCO class labels the YOLO model was trained on
    classes_path =  r"C:\Users\Anirudh\OneDrive\Desktop\Project\configs\drone.names"
    with open(classes_path, "r") as f:
        class_names = f.read().strip().split("\n")

    # Create a list of random colors to represent each class
    np.random.seed(42)  # to get the same colors
    colors = np.random.randint(0, 255, size=(len(class_names), 3))  # (80, 3)

    while True:
        # Read a frame from each video source
        ret1, frame1 = video_cap1.read()
        ret2, frame2 = video_cap2.read()

        # If there is no frame, we have reached the end of one of the videos
        if not ret1 or not ret2:
            print("End of one of the video files...")
            break

        # Resize frames if needed to match dimensions
        frame2 = cv2.resize(frame2, (frame_width1, frame_height1))

        # Combine frames horizontally
        combined_frame = np.hstack((frame1, frame2))

        # Process each frame individually (for detection and tracking)
        # Frame1
        detect = model.predict(frame1, iou=0.55, conf=FLAGS.conf)
        results1 = process_frame(detect, frame1)
        
        # Frame2
        detect = model.predict(frame2, iou=0.55, conf=FLAGS.conf)
        results2 = process_frame(detect, frame2)
        
        # Update the tracker with the new detections for both frames
        tracks1 = tracker.update_tracks(results1, frame=frame1)
        tracks2 = tracker.update_tracks(results2, frame=frame2)

        # Draw bounding boxes, text, and tracks on the combined frame
        combined_frame = draw_on_combined_frame(tracks1, tracks2, combined_frame)

        # Display the combined frame in a window
        cv2.imshow("Combined Frame", combined_frame)
        
        # Write the combined frame to the output video file
        writer.write(combined_frame)
        
        # Check for 'q' key press to exit the loop
        if cv2.waitKey(1) == ord("q"):
            break

    # Release video capture and video writer objects
    video_cap1.release()
    video_cap2.release()
    writer.release()

    # Close all windows
    cv2.destroyAllWindows()


def process_frame(detect, frame):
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

    return results

def draw_on_combined_frame(tracks1, tracks2, combined_frame):
    # Loop over the tracks for camera 1
    for track in tracks1:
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
        cv2.polylines(combined_frame, [points], isClosed=False, color=colors[class_id], thickness=2)

        # Get the color for the class
        color = colors[class_id]
        B, G, R = int(color[0]), int(color[1]), int(color[2])

        # Create text for track ID and class name
        text = str(track_id) + " - " + str(class_names[class_id])

        # Apply Gaussian Blur
        if FLAGS.blur_id is not None and class_id == FLAGS.blur_id:
            if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= combined_frame.shape[1] and y2 <= combined_frame.shape[0]:
                combined_frame[y1:y2, x1:x2] = cv2.GaussianBlur(combined_frame[y1:y2, x1:x2], (99,99), 5)

        # Draw bounding box and text on the frame
        cv2.rectangle(combined_frame, (x1, y1), (x2, y2), (B, G, R), 2)
        cv2.rectangle(combined_frame, (x1 - 1, y1 - 20), (x1 + len(text) * 12, y1), (B, G, R), -1)
        cv2.putText(combined_frame, text, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # Loop over the tracks for camera 2
    for track in tracks2:
        # If the track is not confirmed, ignore it
        if not track.is_confirmed():
            continue

        # Get the track ID and the bounding box
        track_id = track.track_id
        ltrb = track.to_ltrb()
        class_id = track.get_det_class()
        x1, y1, x2, y2 = int(ltrb[0]) + frame_width1, int(ltrb[1]), int(ltrb[2]) + frame_width1, int(ltrb[3])

        # Store tracking history for the current object
        if track_id not in track_history:
            track_history[track_id] = []  # Initialize list if track_id not present
        track_history[track_id].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        # Get the color for the class
        color = colors[class_id % len(colors)]  # Use modulo to ensure within range of colors array

        # Plot tracks
        points = np.array(track_history[track_id], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(combined_frame, [points], isClosed=False, color=colors[class_id], thickness=2)

        # Get the color for the class
        color = colors[class_id]
        B, G, R = int(color[0]), int(color[1]), int(color[2])

        # Create text for track ID and class name
        text = str(track_id) + " - " + str(class_names[class_id])

        # Apply Gaussian Blur
        if FLAGS.blur_id is not None and class_id == FLAGS.blur_id:
            if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= combined_frame.shape[1] and y2 <= combined_frame.shape[0]:
                combined_frame[y1:y2, x1:x2] = cv2.GaussianBlur(combined_frame[y1:y2, x1:x2], (99,99), 5)

        # Draw bounding box and text on the frame
        cv2.rectangle(combined_frame, (x1, y1), (x2, y2), (B, G, R), 2)
        cv2.rectangle(combined_frame, (x1 - 1, y1 - 20), (x1 + len(text) * 12, y1), (B, G, R), -1)
        cv2.putText(combined_frame, text, (x1 + 5, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return combined_frame

if __name__ == '__main__':
    try:
        app.run(main)
    except SystemExit:
        pass
