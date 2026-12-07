# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset
This code implements a Denoising Autoencoder using PyTorch to clean noisy images from the MNIST dataset. It uses a convolutional neural network architecture, where the encoder compresses the input image into a lower-dimensional representation, and the decoder reconstructs the original image from this compressed form. To train the model to remove noise, Gaussian noise is added to the clean images, and the network learns to recover the original from the noisy version. The training process uses Mean Squared Error (MSE) as the loss function to measure the reconstruction error and the Adam optimizer to update the model weights. The autoencoder is trained over multiple epochs using mini-batches of data for efficiency. After training, the model's performance is visually evaluated by displaying the original, noisy, and denoised images side by side.


## DESIGN STEPS

## STEP 1:
Load MNIST data and add noise to images.

## STEP 2:
Build a convolutional autoencoder.

## STEP 3:
Train the model with noisy images, minimizing MSE loss.

## STEP 4:
Update weights using backpropagation.

## STEP 5:
Test the model and visualize original, noisy, and denoised images.

## STEP 6:
Repeat through multiple epochs for better denoising performance.




## PROGRAM

### Name: AJAYRAJA RATHINAM T

### Register Number: 212224240006

```python

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
from torchsummary import summary
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([
    transforms.ToTensor()
])
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)
class DenoisingAutoencoder(nn.Module):
    def __init__(self):

      super(DenoisingAutoencoder, self).__init__()

      # Encoder
      self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

      # Decoder
      self.decoder = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.view(-x.size(0), 28 * 28) if False else x.view(x.size(0), -1)
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        decoded = decoded.view(-1, 1, 28, 28)
        return decoded
model = DenoisingAutoencoder().to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=0.001)
summary(model, input_size=(1, 28, 28))
def train(model, loader, criterion, optimizer, epochs=5):

 for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, _ in loader:

            images = images.to(device)

            # Add noise
            noisy_images = add_noise(images)

            # Forward pass
            outputs = model(noisy_images)

            # Calculate loss using original images
            loss = criterion(outputs, images)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(loader):.4f}")
def visualize_denoising(model, loader, num_images=10):
    model.eval()
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            noisy_images = add_noise(images).to(device)
            outputs = model(noisy_images)
            break

    images = images.cpu().numpy()
    noisy_images = noisy_images.cpu().numpy()
    outputs = outputs.cpu().numpy()

    print("Name: AJAYRAJA RATHINAM T                  ")
    print("Register Number:  212224240006                ")
    plt.figure(figsize=(18, 6))
    for i in range(num_images):
        # Original
        ax = plt.subplot(3, num_images, i + 1)
        plt.imshow(images[i].squeeze(), cmap='gray')
        ax.set_title("Original")
        plt.axis("off")

        # Noisy
        ax = plt.subplot(3, num_images, i + 1 + num_images)
        plt.imshow(noisy_images[i].squeeze(), cmap='gray')
        ax.set_title("Noisy")
        plt.axis("off")

        # Denoised
        ax = plt.subplot(3, num_images, i + 1 + 2 * num_images)
        plt.imshow(outputs[i].squeeze(), cmap='gray')
        ax.set_title("Denoised")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
train(model, train_loader, criterion, optimizer, epochs=5)

visualize_denoising(model, test_loader)


```

### OUTPUT

### Model Summary

<img width="476" height="367" alt="image" src="https://github.com/user-attachments/assets/f0bcab62-073c-4058-8b10-4fc8e9819f3b" />


### Training loss

<img width="470" height="235" alt="image" src="https://github.com/user-attachments/assets/b9224873-59c8-4d9d-8a12-36a67f9e8c3e" />


## Original vs Noisy Vs Reconstructed Image

<img width="1487" height="487" alt="image" src="https://github.com/user-attachments/assets/cf76d1d0-e94e-4975-ab74-949117685a53" />


## RESULT
Thus, a convolutional autoencoder for image denoising application has been developed.
