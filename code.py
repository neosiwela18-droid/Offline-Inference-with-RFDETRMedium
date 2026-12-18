import cv2 as cv 
from roboflow import Roboflow
from rfdetr import RFDETRMedium
import supervision as sv
 
API_KEY= ''

rf = Roboflow(api_key=API_KEY)
project = rf.workspace('').project('')
model = project.version(1).models()[0]
model.download()

#########################################

model = RFDETRMedium(pretrained_weights = r'file location of the pt file, to load models params')
predictor = model.inference()

CUSTOM_CLASSES =  {
                    1: "boots",
                    2: "construction_vest",
                    3: "3",
                    4: "gloves",
                    5: "googles",
                    6: "helmet",
                    7: "no_boots",
                    8: "no_gloves",
                    9: "no_googles",
                    10: "no_helmet",
                    11: "no_construction_vest",
                    12: 'Person'
                    }


image_path = r"C:\Users\siwel\OneDrive\Documents\MEGA\code\odd\roboflow\inference_sdk\fredick.jpg"
frame_bgr = cv.imread(image_path)
frame_rgb = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)

detections = predictor.predict(
                                frame_rgb, 
                                threshold=0.5
                                )

labels = [
            f"{CUSTOM_CLASSES.get(int(class_id), f'class_{class_id}')} {confidence:.2f}"
            for class_id, confidence in zip(detections.class_id, detections.confidence)
            ]

annotated_frame = sv.BoxAnnotator().annotate(frame_bgr.copy(), detections)
annotated_frame = sv.LabelAnnotator().annotate(annotated_frame, detections, labels)

cv.imwrite("outcome.jpg", annotated_frame)
