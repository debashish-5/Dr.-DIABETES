from flask import Flask, request, render_template_string
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained pipeline and feature list
model_pipeline = joblib.load("model.pkl")
features = joblib.load("features.pkl")

# HTML Template (1 page, inline CSS)
html_page = """
<!DOCTYPE html>
<html>
<head>
    <title>Diabetes Prediction App</title>
    <style>
      body { font-family: Arial, sans-serif; background:#7f37ff; margin:0; padding:20px; }
      .container { background: #9b63ff; border-radius: 10px; padding: 30px; max-width:600px; margin:auto; box-shadow: 0 3px 8px rgba(0,0,0,0.2); }
      h1 { text-align:center; }
      input[type=text], input[type=file] { width:100%; padding:10px; margin-top:8px; border:1px solid #ccc; border-radius:5px; }
      button { background:#1e90ff; color:white; padding:10px; border:none; width:100%; margin-top:10px; border-radius:5px; cursor:pointer; }
      button:hover { opacity:0.9; }
      .result { margin-top:20px; padding:10px; background:#e1ffe1; border:1px solid #3bb13b; border-radius:5px; }
    </style>
</head>
<body>
<div class="container">
    <h1>Diabetes Predictor</h1>

    <form method="POST" enctype="multipart/form-data">
      <h3>1. Upload CSV file (whole file prediction)</h3>
      <input type="file" name="file">
      <br><br>
      <h3>2. Or enter values one by one</h3>
      <input type="text" placeholder="Pregnancies" name="a"><br>
      <input type="text" placeholder="Glucose" name="b"><br>
      <input type="text" placeholder="BloodPressure" name="c"><br>
      <input type="text" placeholder="SkinThickness" name="d"><br>
      <input type="text" placeholder="Insulin" name="e"><br>
      <input type="text" placeholder="BMI" name="f"><br>
      <input type="text" placeholder="DiabetesPedigreeFunction" name="g"><br>
      <input type="text" placeholder="Age" name="h"><br>
      <button type="submit">Predict</button>
    </form>

    {% if result %}
       <div class="result">{{ result }}</div>
    {% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        # If CSV file is given
        if "file" in request.files and request.files["file"].filename != "":
            file = request.files["file"]
            df = pd.read_csv(file)
            df = df[features]  # ensure correct order
            predictions = model_pipeline.predict(df)
            df['prediction'] = predictions
            result = df.head().to_html(index=False)  # show first rows as table

        # If one-by-one values are given
        elif request.form.get("a"):
            a = float(request.form["a"])
            b = float(request.form["b"])
            c = float(request.form["c"])
            d = float(request.form["d"])
            e = float(request.form["e"])
            f = float(request.form["f"])
            g = float(request.form["g"])
            h = float(request.form["h"])

            input_features = [[a, b, c, d, e, f, g, h]]
            pred_class = model_pipeline.predict(input_features)[0]
            pred_proba = model_pipeline.predict_proba(input_features)[0][1]
            
            result = f"Prediction: <b>{'Diabetic' if pred_class == 1 else 'Not Diabetic'}</b>  |   Probability: <b>{pred_proba:.2%}</b>"

    return render_template_string(html_page, result=result)


if __name__ == "__main__":
    app.run(debug=True)
