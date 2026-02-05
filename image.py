from inference import get_model
import supervision as sv
import cv2

image_file = r"C:\Users\HP\Downloads\PPE3.png"
image = cv2.imread(image_file)

model = get_model(
    model_id="ppe-qyupq-dlytc/1",
    api_key="YOUR_KEY"
)

results = model.infer(image)[0]
detections = sv.Detections.from_inference(results)

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

annotated = box_annotator.annotate(scene=image.copy(), detections=detections)
annotated = label_annotator.annotate(scene=annotated, detections=detections)

cv2.imshow("Result", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
