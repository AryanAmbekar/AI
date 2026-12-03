import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

DATA = "data/images"          # run this script from the ai-detector folder
EPOCHS = 5
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

tfm = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(f"{DATA}/train", transform=tfm)
val_ds = datasets.ImageFolder(f"{DATA}/val", transform=tfm)
print("Classes:", train_ds.classes)   # alphabetical, e.g. ['fake', 'real']
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=32)

# Start from a pretrained ResNet18 and replace the final layer for 2 classes
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    print(f"Epoch {epoch + 1}/{EPOCHS}  validation accuracy: {correct / total:.3f}")

torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes},
           "backend/models/image_detector.pt")
print("Saved backend/models/image_detector.pt")