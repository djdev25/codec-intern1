from flask import Flask, render_template, request
import os
from model import predict_image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(file_path)

            label, confidence = predict_image(file_path)

            return render_template(
                "index.html",
                prediction=label,
                confidence=round(confidence * 100, 2),
                image=file.filename
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
