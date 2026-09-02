# Copyright 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

## Training

# Run this script with no arguments to train a simple U-Net on MNIST,
# and export the model weights to models/simple-unet.safetensors
# (relative to the repository root).
#
# Can be run from either the repo root or examples/simple-unet:
#   python examples/simple-unet/train.py
#   cd examples/simple-unet && python train.py

import sys, os, pathlib

# Locate repo root (contains CMakeLists.txt) by walking up from this script.
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
_REPO_ROOT  = _SCRIPT_DIR
while not (_REPO_ROOT / "CMakeLists.txt").exists():
    _REPO_ROOT = _REPO_ROOT.parent
    if _REPO_ROOT == _REPO_ROOT.parent:
        raise RuntimeError("Could not locate repository root (no CMakeLists.txt found)")

# Ensure diffmodel.py is importable regardless of cwd.
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from diffmodel import *

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from safetensors.torch import save_file

# Output path: <repo_root>/models/simple-unet.safetensors
_OUTPUT_DIR  = _REPO_ROOT / "models"
_OUTPUT_FILE = _OUTPUT_DIR / "simple-unet.safetensors"

def trainModel():  
    # --- DATA SETUP ---
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Lambda(lambda t: (t * 2) - 1) # Normalize to [-1, 1]
    ])
    # We use MNIST because it's built-in and fast
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # --- INIT MODELS ---
    # Note: You need to modify the U-Net code I gave you earlier
    # to accept "in_channels=1" (MNIST is grayscale) or change the dataset to CIFAR10.
    # For now, let's assume we use the U-Net from before but update the input conv to 1 channel.
    model = SimpleDiffusionUNet().to(DEVICE) 
    # HACK: If using the previous code, change self.conv0 = nn.Conv2d(1, ...) inside the class.

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()
    diffusion = DiffusionManager(noise_steps=NOISE_STEPS, img_size=IMG_SIZE, device=DEVICE)

    # --- TRAINING LOOP ---
    print("Starting training...")
    for epoch in range(3): # Train for 3 epochs
        for i, (images, _) in enumerate(dataloader):
            images = images.to(DEVICE)
            
            # 1. Sample random timestamps
            t = torch.randint(low=1, high=NOISE_STEPS, size=(images.shape[0],)).to(DEVICE)
            
            # 2. Add noise to images
            x_t, noise = diffusion.noise_images(images, t)
            
            # 3. Predict noise
            predicted_noise = model(x_t, t)
            
            # 4. Calculate Loss & Backprop
            loss = loss_fn(noise, predicted_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            if i % 100 == 0:
                print(f"Epoch {epoch} | Step {i} | Loss: {loss.item()}")
    # Fold BatchNorm into Conv2d for inference efficiency.
    # After folding, BN layers become Identity and their parameters
    # are absorbed into the preceding conv weights/biases.
    model.eval()
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    for name, module in model.named_modules():
        if hasattr(module, 'conv1') and hasattr(module, 'bnorm1') and isinstance(module.bnorm1, nn.BatchNorm2d):
            module.conv1 = fuse_conv_bn_eval(module.conv1, module.bnorm1)
            module.bnorm1 = nn.Identity()
        if hasattr(module, 'conv2') and hasattr(module, 'bnorm2') and isinstance(module.bnorm2, nn.BatchNorm2d):
            module.conv2 = fuse_conv_bn_eval(module.conv2, module.bnorm2)
            module.bnorm2 = nn.Identity()

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_file(model.state_dict(), str(_OUTPUT_FILE))
    print(f"--- Exported {_OUTPUT_FILE} (BatchNorm folded) ---")
    
    # --- GENERATE A PREVIEW ---
    gen_imgs = diffusion.sample(model, n=1)

    # Plot
    plt.imshow(gen_imgs[0].permute(1, 2, 0).cpu().numpy().astype('uint8'), cmap="gray")
    plt.show()

trainModel()
