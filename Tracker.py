import cv2 # opening cv library for image/video processing
import numpy as np # library for numbers, operations and arrays
from ultralytics import YOLO # importing yolo for object detection
import matplotlib.pyplot as plt # library for displaying images and graphs

def detect_objects(image_path): # function to detect objects in image
    """
    Detect objects in an image using Yolov8

    Args:
        image_path: Path to the input image

    Returns:
        Detected objects and class labels

    """

    # loading yolo
    model = YOLO('yolov8n.pt') # load the model

    # read image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # converts image Blue, Green, Red to Red, Green, Blue

    # perform detection
    results = model(image_rgb)[0] # run object detection and take first result

    # create a copy of the image for drawing
    annotated_image = image_rgb.copy() # creating copy of image to draw bounding box 

    # generate random colors for classes
    np.random.seed(42) # for consistent colors
    colors = np.random.randint(0, 255, size=(100, 3), dtype=np.uint8) # generate random colors for boxes

    # to hold class names and their corresponding colors
    class_labels = {} # creates a dictonary for store colors and class names

    # process detections
    boxes = results.boxes # get bounding box detection from yolo results

    return boxes, results.names, annotated_image, colors

def show_results(image_path, confidence_threshold): # function to display detection results
    
    """
    Show original image and detection results side by side.

    Args:
        image_path: Path to the input image
        confidence_threshold: Minimum confidence score for detection

    """

    # read original image
    original_image = cv2.imread(image_path) # loading the original image
    original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB) # converting image from BGR to RGB

    # get detection results
    boxes, class_names, annotated_image, colors = detect_objects(image_path) # running object detection

    # process each detected object and apply confidence threshold filtering
    class_labels = {} # create dictonary to store class names and colors
    for box in boxes: # looping through every detected object
        # get box coordinates
        confidence = float(box.conf[0]) # gets confidence score of detected object

        # only show detections above confidence threshold
        if confidence > confidence_threshold: # only keep object above confidence threshold
            # extract coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0]) # get bounding box coordinates as decimals and convert it to integer
            # get class id and name
            class_id = int(box.cls[0]) # get class ID of detected object
            class_name = class_names[class_id] # convert class id to object name 

            # get color for this class
            color = colors[class_id % len(colors)].tolist() # select color for this object class

            # draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2) # draw bounding box around the object
            cv2.putText(annotated_image, f"{class_name} {confidence:.2f}",
                        (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2) # draw lebal and confident score above box

            # store class name and color for legend
            class_labels[class_name] = color # store class name and color for legend display

        # create figure
        plt.figure(figsize=(15, 7))

        # show original image
        plt.subplot(1, 2, 1)
        plt.title('Original Image')
        plt.imshow(original_image)
        plt.axis('off')

        # show detection results
        plt.subplot(1, 2, 2)
        plt.title('Detected Objects')
        plt.imshow(annotated_image)
        plt.axis('off')

        # create legend
        legend_handles = []
        for class_name, color in class_labels.items():
            normalized_color = np.array(color) / 255.0 # normalize the color
            legend_handles.append(plt.Line2D([0], [0], marker='o', color='w', label=class_name,
                                             markerfacecolor=normalized_color, markersize=10))

        plt.legend(handles=legend_handles, loc='upper right', title='Classes')

        plt.tight_layout()
        plt.show()

#example usage:
show_results('dog.jpg', confidence_threshold=0.3)

