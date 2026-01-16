from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_wine

app = Flask(__name__)

# Load trained model
model = load_model("model.h5")

# Load Wine dataset to get feature scaler
data = load_wine()
scaler = StandardScaler()
scaler.fit(data.data)  # Fit on original dataset

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = ""
    if request.method == "POST":
        try:
            # Get input values from form
            features = [float(request.form[f"f{i}"]) for i in range(13)]
            features = np.array(features).reshape(1, -1)

            # Scale features
            features_scaled = scaler.transform(features)

            # Make prediction
            pred_class = np.argmax(model.predict(features_scaled, verbose=0), axis=1)[0]
            prediction = f"Predicted Wine Cultivator Class: {pred_class}"
        except Exception as e:
            prediction = f"Error: {str(e)}"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    app.run(host="0.0.0.0", port=port, debug=True)
