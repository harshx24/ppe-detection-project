import os
import cv2
import time
import tensorflow as tf
import numpy as np
from tensorflow.python.keras.utils.data_utils import get_file

np.random.seed(123)



class Detector:
    def __init__(self):
        pass

    def readClasses(self, labelMapPath):
        self.classesList = []

        with open(labelMapPath, 'r') as f:
            for line in f:
                line = line.strip()

                if line.startswith("name:"):
                    # Remove name: and quotes
                    class_name = line.split("name:")[1].strip()
                    class_name = class_name.replace('"', '').replace("'", "")

                    self.classesList.append(class_name)

        self.colorlist = np.random.uniform(
            low=0, high=255,
            size=(len(self.classesList), 3)
        )

        print("Classes loaded:", self.classesList)

    def downloadModel(self, modelURL):
        fileName = os.path.basename(modelURL)
        self.modelName = fileName[:fileName.index(".")]

        self.cacheDir = "./pretrained_models"
        os.makedirs(self.cacheDir, exist_ok=True)

        get_file(
            fname=fileName,
            origin=modelURL,
            cache_dir=self.cacheDir,
            cache_subdir="checkpoints",
            extract=True
        )

    def loadModel(self):
        print("Loading Model " + self.modelName)
        tf.keras.backend.clear_session()
        self.model = tf.saved_model.load(os.path.join(self.cacheDir, "checkpoints", self.modelName))
        print("Model " + self.modelName + " loaded successfully...")

    def createBoundigBox(self, image, threshold=0.5):
        inputTensor = cv2.cvtColor(image.copy(), cv2.COLOR_BGR2RGB)
        inputTensor = tf.convert_to_tensor(inputTensor, dtype=tf.uint8)
        inputTensor = inputTensor[tf.newaxis, ...]

        detections = self.model(inputTensor)

        bboxs = detections["detection_boxes"][0].numpy()
        classIndexes = detections["detection_classes"][0].numpy().astype(np.int32)
        classScores = detections["detection_scores"][0].numpy()

        imH, imW, _ = image.shape

        bboxIdx = tf.image.non_max_suppression(
            bboxs,
            classScores,
            max_output_size=50,
            iou_threshold=0.5,
            score_threshold=threshold
        )

        for i in bboxIdx:
            bbox = bboxs[i]
            classConfidence = round(100 * classScores[i])
            classIndex = classIndexes[i] - 1  # COCO class starts from 1

            if classIndex < 0 or classIndex >= len(self.classesList):
                continue

            classLabelText = self.classesList[classIndex]
            classColor = self.colorlist[classIndex]

            displayText = f"{classLabelText}: {classConfidence}%"

            ymin, xmin, ymax, xmax = bbox
            xmin = int(xmin * imW)
            xmax = int(xmax * imW)
            ymin = int(ymin * imH)
            ymax = int(ymax * imH)

            cv2.rectangle(image, (xmin, ymin), (xmax, ymax), classColor, 2)
            cv2.putText(image, displayText, (xmin, ymin - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, classColor, 2)

        return image

    def predictImage(self, imagePath, threshold=0.5):
        image = cv2.imread(imagePath)
        bboxImage = self.createBoundigBox(image, threshold)

        cv2.imshow("Result", bboxImage)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def predictVideo(self, videoPath: object = 0, threshold: object = 0.5) -> object:
        cap = cv2.VideoCapture(videoPath)

        if not cap.isOpened():
            print("Error opening webcam/video.")
            return

        startTime = time.time()

        while True:
            success, image = cap.read()
            if not success:
                break

            currentTime = time.time()
            fps = 1 / (currentTime - startTime)
            startTime = currentTime

            bboxImage = self.createBoundigBox(image, threshold)

            cv2.putText(bboxImage, f"FPS: {int(fps)}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow("Result", bboxImage)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()
