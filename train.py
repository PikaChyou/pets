# %%
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import csv
from PIL import Image
from torchvision import transforms, models


# %%
import os

# %%
torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# %%
transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# %%


class PetDaraset(Dataset):
    def __init__(self, file_path):
        with open(file_path, 'r') as f:
            reader = csv.reader(f, delimiter='\t')
            self.image = []
            self.label = []
            for row in reader:
                if int(row[1]) >= 192:
                    continue
                self.label.append(int(row[1]))
                self.image.append(row[0].replace('*', '_'))

    def __len__(self):
        return len(self.image)

    def __getitem__(self, idx):
        img = Image.open("dataset/pic/"+self.image[idx]).convert('RGB')
        label = torch.zeros(192)
        label[self.label[idx]] = 1
        return transforms(img), label


# %%
pets = PetDaraset('dataset/annotations/train.txt')

# %%
pets_loader = DataLoader(pets, batch_size=8, shuffle=True)

# %% [markdown]
# 改成16个输出

# %%


class AgePrediction(nn.Module):
    def __init__(self):
        super(AgePrediction, self).__init__()
        self.model = models.efficientnet_b2()
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1408, 192)
        )

    def forward(self, x):
        return self.model(x)


# %%
model = AgePrediction().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# %%
X, y = next(iter(pets_loader))
print(X.shape)
print(y.shape)
print(model(X.to(device)).shape)

# %%

# %%


def test(model, file_path):
    model.eval()

    image = []
    label = []

    with open(file_path, 'r') as f:
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            label.append(int(row[1]))
            image.append(row[0])

    with open('result.txt', 'w') as f:
        for i in range(len(image)):
            img = transforms(Image.open(
                "dataset/pic/"+image[i].replace('*', '_')).convert('RGB'))
            output = torch.argmax(model(img.unsqueeze(0).to(device)))
            f.write(f'{image[i]}\t{output.item()}\n')


# %%
val_data = PetDaraset('dataset/annotations/val.txt')
# val_loader = DataLoader(val_data, batch_size=1, shuffle=False)

# %%


def evaluate(model, val_data):
    model.eval()
    mae = 0
    with torch.no_grad():
        for images, labels in val_data:
            outputs = model(images.unsqueeze(0).to(device))
            mae += torch.abs(torch.argmax(outputs) -
                             torch.argmax(labels)).item()
    return mae / len(val_data)


# %%
num_epochs = 5
print(device)
for epoch in range(num_epochs):
    running_loss = 0.0
    model.train()
    for images, labels in tqdm(pets_loader, desc=f'Epoch {epoch+1}/{num_epochs}', unit='batch'):
        # 前向传播

        outputs = model(images.to(device))
        loss = criterion(outputs, labels.to(device))

        # 反向传播和优化
        optimizer.zero_grad()
        # loss.requires_grad = True
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(
        f'Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(pets_loader):.4f}')
    print(evaluate(model, val_data))
