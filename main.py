import cv2
import numpy as np
import time

from ultralytics import YOLO
from sort import Sort


# Load YOLO model
model = YOLO("yolo11n.pt")

# Initialize SORT tracker
tracker = Sort(
    max_age=20,
    min_hits=3,
    iou_threshold=0.3
)

# Store object classes for tracking IDs
track_classes = {}

# Open webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initialize FPS timer
previous_time = 0


while True:

    # Read frame from webcam
    success, frame = camera.read()

    if not success:
        print("Error: Could not read frame.")
        break

    # Run YOLO detection
    results = model(frame)

    # Get detection result
    result = results[0]

    # Store detections
    detections = []

    # Store detected class names
    detection_classes = []

    # Extract YOLO detections
    for box in result.boxes:

        # Get bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0]

        # Get confidence score
        confidence = float(box.conf[0])

        # Get object class
        class_id = int(box.cls[0])
        class_name = model.names[class_id]

        # Ignore low-confidence detections
        if confidence < 0.5:
            continue

        # Add detection for SORT
        detections.append([
            float(x1),
            float(y1),
            float(x2),
            float(y2),
            confidence
        ])

        # Store class name
        detection_classes.append(class_name)

    # Convert detections to NumPy array
    if detections:
        detections = np.array(
            detections,
            dtype=np.float32
        )

        # Update SORT tracker
        tracks = tracker.update(detections)

    else:
        # Update tracker with no detections
        tracks = tracker.update()

    # Match tracking IDs with object classes
    if len(tracks) > 0 and len(detections) > 0:

        for track in tracks:

            x1, y1, x2, y2, track_id = track
            track_id = int(track_id)

            best_iou = 0
            best_class = "Object"

            # Compare tracker with YOLO detections
            for i, detection in enumerate(detections):

                dx1, dy1, dx2, dy2, _ = detection

                # Calculate intersection
                ix1 = max(x1, dx1)
                iy1 = max(y1, dy1)
                ix2 = min(x2, dx2)
                iy2 = min(y2, dy2)

                width = max(0, ix2 - ix1)
                height = max(0, iy2 - iy1)

                intersection = width * height

                # Calculate box areas
                track_area = (x2 - x1) * (y2 - y1)
                detection_area = (dx2 - dx1) * (dy2 - dy1)

                # Calculate union
                union = (
                    track_area
                    + detection_area
                    - intersection
                )

                # Calculate IoU
                if union > 0:
                    iou = intersection / union
                else:
                    iou = 0

                # Select best class match
                if iou > best_iou:
                    best_iou = iou
                    best_class = detection_classes[i]

            # Save class for tracking ID
            if best_iou > 0.1:
                track_classes[track_id] = best_class

    # Draw tracked objects
    for track in tracks:

        x1, y1, x2, y2, track_id = track

        # Convert coordinates to integers
        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)
        track_id = int(track_id)

        # Get object class
        object_class = track_classes.get(
            track_id,
            "Object"
        )

        # Draw bounding box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Create object label
        label = f"{object_class} | ID: {track_id}"

        # Draw object label
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Calculate FPS
    current_time = time.time()

    if previous_time != 0:
        fps = 1 / (current_time - previous_time)
    else:
        fps = 0

    previous_time = current_time

    # Count tracked objects
    object_count = len(tracks)

    # Display FPS
    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display object count
    cv2.putText(
        frame,
        f"Objects: {object_count}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Display project title
    cv2.putText(
        frame,
        "YOLO + SORT Object Tracking",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # Show output window
    cv2.imshow(
        "Object Detection and Tracking",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Release webcam
camera.release()

# Close OpenCV windows
cv2.destroyAllWindows()