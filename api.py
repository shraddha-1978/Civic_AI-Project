from flask import Flask, request, render_template, send_from_directory
from flask_cors import CORS
import torch
from torchvision import transforms, models
from PIL import Image
import os
from issue_classifier import IssueClassifier

app = Flask(__name__)
CORS(app)

# Folder to save uploads
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load model
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 5)
model.load_state_dict(torch.load("civic_model.pth", map_location="cpu"))
model.eval()

classes = ["garbage", "irrelevant","other_issues","road_damage", "street_light"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# Route for image display
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Main route (connects HTML + model)
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    filename = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            # Process image
            img = Image.open(filepath).convert('RGB')
            img = transform(img).unsqueeze(0)

            with torch.no_grad():
                outputs = model(img)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                conf, pred = torch.max(probs, 1)

            prediction = classes[pred.item()]
            confidence = round(conf.item() * 100, 2)
            filename = file.filename

    return render_template("index.html",
                           prediction=prediction,
                           confidence=confidence,
                           filename=filename)

if __name__ == "__main__":
    import socket
    s = socket.socket()
    s.bind(('', 0))
    port = s.getsockname()[1]
    s.close()

    print("Running on port:", port)
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)