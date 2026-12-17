
import cv2
import numpy as np

from tensorflow.keras.models import load_model

# -----------------------------------
# Load Model
# -----------------------------------

model = load_model("sappal_room.keras")

# -----------------------------------
# Class Names
# -----------------------------------

categories = ["bed_room", "dining_room", "living_room"]

# -----------------------------------
# Read User Image
# -----------------------------------

img = cv2.imread("f:/data/room.jpeg")

if img is None:
    print("Image Not Found!")

else:

    # -----------------------------------
    # Resize Image
    # -----------------------------------

    img = cv2.resize(img, (64, 64))

    # -----------------------------------
    # Normalize Image
    # -----------------------------------

    img = img / 255.0

    # -----------------------------------
    # Convert into Batch
    # -----------------------------------

    img = np.expand_dims(img, axis=0)

    # -----------------------------------
    # Prediction
    # -----------------------------------

    prediction = model.predict(img, verbose=0)

    # -----------------------------------
    # Highest Probability Index
    # -----------------------------------

    class_index = np.argmax(prediction)

    confidence = np.max(prediction) * 100

    # -----------------------------------
    # Result
    # -----------------------------------

    print("Predicted Room :", categories[class_index])

    print("Confidence :", round(confidence, 2), "%")

    # -----------------------------------
    # Display Image
    # -----------------------------------

    cv2.imshow("Room Image", cv2.imread("f:/data/room.jpeg"))

    cv2.waitKey(0)
    cv2.destroyAllWindows()
