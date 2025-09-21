import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 4
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "no_tumor"]

model = models.resnet34(pretrained=False)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(torch.load("brain_tumor_classifier.pth", map_location=DEVICE))
model = model.to(DEVICE).eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def predict(img_path):
    img = Image.open(img_path).convert("L")
    img = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        outputs = model(img)
        pred = outputs.argmax(1).item()
    return CLASS_NAMES[pred]

if __name__ == "__main__":
    test_img = "data/test/sample1.jpg"
    result = predict(test_img)
    print(f"🧠 Prediction: {result}")