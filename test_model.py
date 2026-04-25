import torch
from torchvision import transforms
from PIL import Image
import torchvision
import torch.nn as nn

# Classes (MUST match training order)
classes = ['garbage', 'irrelevant', 'road_damage', 'street_light', 'other_issue']

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = torchvision.models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 5)

model.load_state_dict(torch.load("civic_model.pth", map_location=device))
model.to(device)
model.eval()

# Image transform (same as training, but WITHOUT augmentation)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Prediction function
def predict(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    return classes[predicted.item()]

# TEST IMAGE (change this file name)
img_path = "test.jpg"

print("Prediction:", predict(img_path))