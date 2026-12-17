
import cv2
import numpy as np
import os
import tensorflow as tf

# -----------------------------------
# FOLDERS
# -----------------------------------

rose_path = "D:/Codes/flowers/rose"
tulip_path = "D:/Codes/flowers/tulip"

# -----------------------------------
# DATASET LISTS
# -----------------------------------

X = []
y = []

# -----------------------------------
# LOAD ROSE IMAGES
# Label = 0
# -----------------------------------

for file in os.listdir(rose_path):

    img_path = os.path.join(rose_path, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (50, 50))
    img = img.flatten()
    img = img / 255.0

    X.append(img)
    y.append(0)

# -----------------------------------
# LOAD TULIP IMAGES
# Label = 1
# -----------------------------------

for file in os.listdir(tulip_path):

    img_path = os.path.join(tulip_path, file)

    img = cv2.imread(img_path)

    if img is None:
        continue

    img = cv2.resize(img, (50, 50))
    img = img.flatten()
    img = img / 255.0

    X.append(img)
    y.append(1)

# -----------------------------------
# CONVERT TO NUMPY
# -----------------------------------

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

if len(X) == 0:
    raise ValueError("No valid images found!")

print("Total Images:", len(X))
print("Dataset Shape:", X.shape)

# -----------------------------------
# SHUFFLE DATASET
# -----------------------------------

indices = np.random.permutation(len(X))
X = X[indices]
y = y[indices]

# -----------------------------------
# CONVERT TO TENSOR
# -----------------------------------

X = tf.constant(X, dtype=tf.float32)
y = tf.constant(y, dtype=tf.float32)

# -----------------------------------
# INPUT SIZE
# -----------------------------------

input_size = 50 * 50 * 3

# -----------------------------------
# WEIGHT AND BIAS
# -----------------------------------

w = tf.Variable(
    tf.random.normal([input_size], stddev=0.01)
)

b = tf.Variable(0.0)

# -----------------------------------
# LEARNING RATE
# -----------------------------------

lr = 0.01

# -----------------------------------
# LOSS FUNCTION
# -----------------------------------

loss_fn = tf.keras.losses.BinaryCrossentropy()

# -----------------------------------
# TRAINING
# -----------------------------------

for epoch in range(100):

    with tf.GradientTape() as tape:

        # Linear Equation
        z = tf.reduce_sum(X * w, axis=1) + b

        # Sigmoid Activation
        y_pred = tf.sigmoid(z)

        # Loss
        loss = loss_fn(y, y_pred)

    # Gradients
    dw, db = tape.gradient(loss, [w, b])

    # Update Weights
    w.assign_sub(lr * dw)
    b.assign_sub(lr * db)

    print("Epoch:", epoch + 1,
          "Loss:", loss.numpy())

# -----------------------------------
# ACCURACY
# -----------------------------------

final_z = tf.reduce_sum(X * w, axis=1) + b
final_predictions = tf.cast(tf.sigmoid(final_z) >= 0.5, tf.float32)

accuracy = tf.reduce_mean(
    tf.cast(final_predictions == y, tf.float32)
)

print("\nTraining Accuracy:", accuracy.numpy() * 100, "%")

# -----------------------------------
# TEST NEW IMAGE
# -----------------------------------

test_img = cv2.imread("D:/Codes/flowers/mtulip.jpg")

if test_img is None:
    raise FileNotFoundError("Test image not found!")

test_img = cv2.resize(test_img, (50, 50))
test_img = test_img.flatten()
test_img = test_img / 255.0

test_img = tf.constant(test_img, dtype=tf.float32)

# Prediction
z_test = tf.reduce_sum(test_img * w) + b

prediction = tf.sigmoid(z_test)

print("\nPrediction Value:", prediction.numpy())

# -----------------------------------
# FINAL OUTPUT
# -----------------------------------

if prediction.numpy() >= 0.5:
    print("Tulip")
else:
    print("Rose")
