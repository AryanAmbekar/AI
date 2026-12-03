import io
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "image_detector.pt")

try:
    import torch
    import torch.nn as nn
    from PIL import Image
    from torchvision import models, transforms
    TORCH_OK = True
except OSError:
    # Windows blocked torch's DLLs; keep the server running without image scoring
    TORCH_OK = False

_model = None
_classes = None

def _load():
    global _model, _classes
    if not TORCH_OK or _model is not None or not os.path.exists(MODEL_PATH):
        return _model, _classes
    ck = torch.load(MODEL_PATH, map_location="cpu")
    m = models.resnet18()
    m.fc = nn.Linear(m.fc.in_features, 2)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    _model, _classes = m, ck["classes"]
    return _model, _classes

def score_image(data: bytes):
    if not TORCH_OK:
        return None
    model, classes = _load()
    if model is None:
        return None
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(io.BytesIO(data)).convert("RGB")
    x = tfm(img).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    return round(probs[classes.index("fake")].item(), 3)