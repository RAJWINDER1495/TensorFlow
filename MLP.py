import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

dataset_path = '/mnt/d/Code/AI-ML/TensorFlow/roomdataset'
categories = ['bed_room', 'dining_room', 'living_room']

X = []
Y = []

img_size = 64

for category in categories:
    folder_path = f"{dataset_path}/{category}"
    label = categories.index(category)
    for image_name in os.listdir(folder_path):
        image_path = os.path.join(folder_path, image_name)
        img = cv2.imread(image_path)

        if img is not None:
            img = cv2.resize(img, (img_size, img_size))
            X.append(img)
            Y.append(label)

X = np.array(X)
Y = np.array(Y)

X = X / 255.0
Y = to_categorical(Y, num_classes = 3)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = Sequential()
model.add(Flatten(input_shape = (64, 64, 3)))
model.add(Dense(512, activation = 'relu'))
model.add(Dense(256, activation = 'relu'))
model.add(Dense(3, activation = 'softmax'))

model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])

model.fit(X, Y, epochs = 100, batch_size = 32)

loss, accuracy = model.evaluate(X_test, Y_test)

print("Accuracy : ", accuracy)

model.save("Rohan_Room.keras")
print("Model Saved")