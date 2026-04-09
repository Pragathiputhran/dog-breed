##import numpy as np
##import tensorflow as tf
##import json
##from tensorflow.keras.preprocessing import image
##
### load model
##model = tf.keras.models.load_model("dog_breed_model.h5")
##
### load class labels
##with open("labels.json", "r") as f:
##    class_indices = json.load(f)
##
### convert dict keys to list
##labels = list(class_indices.keys())
##
##
##def predict(img_path):
##    img = image.load_img(img_path, target_size=(224,224))
##    img = image.img_to_array(img)
##    img = img/255.0
##    img = np.expand_dims(img, axis=0)
##
##    result = model.predict(img)
##    idx = np.argmax(result)
##
##    print("Prediction:", labels[idx])
##
##
### run test
##predict("dataset/test/Beagle/Beagle_96.jpg")
##

# test_gui.py

import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import json
from tensorflow.keras.preprocessing import image

# ------------------------------------------------
# load model & labels
# ------------------------------------------------
model = tf.keras.models.load_model("dog_breed_model.h5")

with open("labels.json", "r") as f:
    class_indices = json.load(f)

labels = list(class_indices.keys())


# ------------------------------------------------
# predict function
# ------------------------------------------------
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224,224))
    img = image.img_to_array(img)
    img = img/255.0
    img = np.expand_dims(img, axis=0)

    result = model.predict(img)
    idx = np.argmax(result)
    return labels[idx]


# ------------------------------------------------
# select image
# ------------------------------------------------
def open_image():
    global img_path, panel

    img_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )

    img = Image.open(img_path)
    img = img.resize((300, 300))
    img_tk = ImageTk.PhotoImage(img)

    panel.config(image=img_tk)
    panel.image = img_tk  # keep reference

    result_label.config(text="")


# ------------------------------------------------
# button event
# ------------------------------------------------
def classify():
    if img_path:
        label = predict_image(img_path)
        result_label.config(text=f"Prediction: {label}")


# ------------------------------------------------
# Tkinter window UI
# ------------------------------------------------
root = tk.Tk()
root.title("Dog Breed Classifier")
root.geometry("400x500")

panel = tk.Label(root)
panel.pack(pady=10)

btn_load = tk.Button(root, text="Load Image", command=open_image)
btn_load.pack(pady=10)

btn_predict = tk.Button(root, text="Classify", command=classify)
btn_predict.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=20)

img_path = ""

root.mainloop()
