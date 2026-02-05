from Detector import Detector

# Paths
modelPath = r"C:\Users\HP\OneDrive\Desktop\Test PPE\workspace\models\ppe_model\exported-models\saved_model"
labelMap = r"C:\Users\HP\OneDrive\Desktop\Test PPE\workspace\annotations\label_map.pbtxt"

imagePath = r"C:\Users\HP\Downloads\PPE3.png"
videoPath = 0
threshold = 0.5

detector = Detector()

detector.readClasses(labelMap)
detector.loadModel()

detector.predictImage(imagePath, threshold)
detector.predictVideo(videoPath, threshold)
