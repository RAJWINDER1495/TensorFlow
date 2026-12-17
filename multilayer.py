
import os
import cv2
import numpy as np

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -----------------------------------
# Dataset Path
# -----------------------------------

dataset_path = "D:/Codes/roomdataset"

# -----------------------------------
# Categories
# -----------------------------------

categories = ["bed_room", "dining_room", "living_room"]

# -----------------------------------
# Lists
# -----------------------------------

X = []
Y = []

# -----------------------------------
# Image Size
# -----------------------------------

img_size = 64

# -----------------------------------
# Load Images
# -----------------------------------

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    label = categories.index(category)

    for image_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, image_name)

        # Read Image
        img = cv2.imread(image_path)

        if img is not None:

            # Resize Image
            img = cv2.resize(img, (img_size, img_size))

            # Convert Image into Array
            X.append(img)

            # Store Label
            Y.append(label)

# -----------------------------------
# Convert into NumPy Array
# -----------------------------------

X = np.array(X)
Y = np.array(Y)

print("Total Images:", len(X))

# -----------------------------------
# Normalize Images
# -----------------------------------

X = X / 255.0

# -----------------------------------
# Convert Labels into Categorical
# -----------------------------------

Y = to_categorical(Y, num_classes=3)

# -----------------------------------
# Split Dataset
# -----------------------------------

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42,
    stratify=np.argmax(Y, axis=1)
)

print("Training Images:", len(X_train))
print("Testing Images:", len(X_test))

# -----------------------------------
# Create MLP Model
# -----------------------------------

model = Sequential()

# Input Layer
model.add(Input(shape=(64, 64, 3)))

# Flatten Layer
model.add(Flatten())

# Hidden Layers
model.add(Dense(512, activation='relu'))
model.add(Dense(256, activation='relu'))

# Output Layer
model.add(Dense(3, activation='softmax'))

# -----------------------------------
# Compile Model
# -----------------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -----------------------------------
# Train Model
# -----------------------------------

model.fit(
    X_train,
    Y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2
)

# -----------------------------------
# Evaluate Model
# -----------------------------------

loss, accuracy = model.evaluate(X_test, Y_test)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")

# -----------------------------------
# Save Model
# -----------------------------------

model.save("sappal_room.keras")

print("Model Saved Successfully!")
