import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.encoder import ImageEncoder

# Create dummy image
dummy_images = torch.randn(1, 3, 224, 224)

encoder = ImageEncoder()
features = encoder(dummy_images)

print("Output shape:", features.shape)
