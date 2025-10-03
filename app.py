from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and pipeline
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)


@app.route("/")
def home():
    return render_template("form.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # If request is JSON (API call)
        if request.is_json:
            data = request.get_json()
            input_df = pd.DataFrame([data])
        else:
            # If request is from web form
            data = {
                "longitude": float(request.form["longitude"]),
                "latitude": float(request.form["latitude"]),
                "housing_median_age": float(request.form["housing_median_age"]),
                "total_rooms": float(request.form["total_rooms"]),
                "total_bedrooms": float(request.form["total_bedrooms"]),
                "population": float(request.form["population"]),
                "households": float(request.form["households"]),
                "median_income": float(request.form["median_income"]),
                "ocean_proximity": request.form["ocean_proximity"],
            }
            input_df = pd.DataFrame([data])

        # Transform input
        transformed = pipeline.transform(input_df)

        # Predict
        prediction = model.predict(transformed)[0]

        # If web form, render HTML
        if not request.is_json:
            return render_template("form.html", prediction=round(prediction, 2))

        # If API, return JSON
        return jsonify({"prediction": float(prediction)})

    except Exception as e:
        if request.is_json:
            return jsonify({"error": str(e)}), 400
        return render_template("form.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
