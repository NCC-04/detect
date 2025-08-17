from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import base64, io
from PIL import Image
from collections import Counter
import cv2

app = Flask(__name__)
model = YOLO("yolov8s.pt")  # Use any YOLOv8 model you want

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image provided"}), 400

    image = Image.open(file.stream).convert("RGB")
    results = model.predict(image)

    # Collect labels
    all_labels = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            all_labels.append(label)

    counts = Counter(all_labels)
    text = ", ".join([f"{v} {k}{'s' if v>1 else ''}" for k, v in counts.items()]) or "No objects detected"

    # Convert YOLO output to RGB image
    annotated = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    im_pil = Image.fromarray(annotated_rgb)

    buffer = io.BytesIO()
    im_pil.save(buffer, format="JPEG")
    img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return jsonify({"image": img_str, "text": text})

if __name__ == "__main__":
    app.run(debug=True)
