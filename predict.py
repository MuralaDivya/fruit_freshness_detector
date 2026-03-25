# app.py
from flask import Flask, request, render_template
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)

# Load your trained model
model = tf.keras.models.load_model("model.h5")

@app.route('/')
def home():
    return '''
    <h2>Fruits Freshness Detector 🍌</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="file" accept="image/*" required>
        <input type="submit" value="Predict">
    </form>
    '''

@app.route('/predict', methods=['POST'])
def predict():
    # Get uploaded file
    file = request.files.get('file')
    if file is None:
        return "❌ No file uploaded", 400

    # Convert file to OpenCV image
    npimg = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if img is None:
        return "❌ Invalid image", 400

    # --- FIX: Resize and preprocess correctly for MobileNetV2 ---
    img = cv2.resize(img, (224, 224))           # Resize to 224x224
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # Convert BGR → RGB
    img = np.expand_dims(img, axis=0)           # Add batch dimension
    img = preprocess_input(img)                 # MobileNetV2 preprocessing

    # Make prediction
    prediction = model.predict(img)

    # Interpret prediction
    if prediction[0][0] > 0.5:
        result = "Rotten ❌"
    else:
        result = "Fresh ✅"

    return f"<h3>Prediction: {result}</h3>"

if __name__ == '__main__':
    app.run(debug=True)