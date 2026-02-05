import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

from Detector import Detector

modelURL = "http://download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz"
classFile = "Detector.py"

imagePath = r"C:\Users\HP\Downloads\PPE3.png"
videoPath = 0
threshold = 0.5

detector = Detector()
detector.readClasses(classFile)
detector.downloadModel(modelURL)
detector.loadModel()

detector.predictImage(imagePath, threshold)
detector.predictVideo(videoPath, threshold)
