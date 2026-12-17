import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("Rohan_Room.keras")

categories = ['bed_room', 'dining_room', 'living_room']

img = cv2.imread('/mnt/d/Code/AI-ML/TensorFlow/roomdataset/bed_room/apartment-2094734__340.jpg')
img = np.expand_dims(cv2.resize(img, (64, 64)) / 255.0, axis=0)

prediction = model.predict(img)

class_index = np.argmax(prediction)

print("Predictiction : ", categories[class_index])