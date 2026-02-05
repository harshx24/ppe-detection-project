from inference import get_model
import supervision as sv
import cv2
import time

API_KEY = "D1HIxZpUsuhXSfUBUatR"
MODEL_ID = "ppe-qyupq-dlytc/1"

model = get_model(model_id=MODEL_ID, api_key=API_KEY)

cap = cv2.VideoCapture(0)

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

start_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.infer(frame)[0]
    detections = sv.Detections.from_inference(results)

    annotated = box_annotator.annotate(scene=frame.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections)

    # FPS
    fps = 1 / (time.time() - start_time)
    start_time = time.time()
    cv2.putText(annotated, f"FPS: {int(fps)}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("PPE Detection - Roboflow", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
