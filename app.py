import numpy as np
from flask import Flask, request, jsonify, render_template
import pickle

# Create flask app
app = Flask(__name__)

# Load the pickle model
model = pickle.load(open("E:\prediction_hours\model.pkl", "rb"))

@app.route("/")
def home():
    """
    Renders the home page.
    """
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles the prediction request.
    Takes form data, makes a prediction using the loaded model,
    and renders the result on the home page.
    """
    try:
        # Get float values from the form
        float_features = [float(x) for x in request.form.values()]
        features = [np.array(float_features)]
        
        # Make a prediction
        prediction = model.predict(features)

        return render_template("index.html", prediction_text="The predicted math score is {}".format(prediction[0]))
    except Exception as e:
        return render_template("index.html", prediction_text="Error making prediction: {}".format(e))

if __name__ == "__main__":
    app.run(debug=True)
