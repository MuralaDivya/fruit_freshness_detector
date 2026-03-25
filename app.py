from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2
import os

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model.h5")

# Binary classes
class_names = ['fresh', 'rotten']

# Benefits text
benefits_text = "Rich in nutrients, vitamins, and good for health 💪"

# -------- ROUTES -------- #

# Splash screen
@app.route('/start')
def splash():
    return render_template('splash.html')

# Main page
@app.route('/')
def home():
    return render_template('index.html')

# Prediction
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']

    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)[0][0]

    confidence = prediction if prediction > 0.5 else (1 - prediction)

    if confidence < 0.7:
      result = "⚠️ Image not recognized as fruit Try uploading a fruit image 🍎"
      benefit = ""
    else:
         if prediction < 0.5:
           result = f"Fresh ✅ ({(1 - prediction)*100:.2f}%)"
           benefit = "Good for health 💪"
         else:
           result = f"Rotten ❌ ({prediction*100:.2f}%)"
           benefit = "Not safe to eat ❌"
    return render_template(
          'index.html',
           prediction=result,
           benefit=benefit,
          img_path=filepath
           )

# Run
if __name__ == "__main__":
    app.run(debug=True)
