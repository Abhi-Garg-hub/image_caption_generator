import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision import transforms
from PIL import Image

from models.encoder import ImageEncoder
from models.decoder import TransformerDecoder
from utils.tokenizer import Tokenizer


# ---------------- CONFIG ----------------
DEVICE = "cpu"
EPOCHS = 3
LR = 1e-4
IMAGE_DIR = "data/images"
CAPTION_FILE = "data/captions.json"
IMAGE_SIZE = 224
# ----------------------------------------


# Load captions
with open(CAPTION_FILE, "r") as f:
    captions_data = json.load(f)

# Build tokenizer
tokenizer = Tokenizer()
all_captions = []
for caps in captions_data.values():
    all_captions.extend(caps)

tokenizer.build_vocab(all_captions)
VOCAB_SIZE = tokenizer.vocab_size

# Image transform
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# Models
encoder = ImageEncoder().to(DEVICE)
decoder = TransformerDecoder(vocab_size=VOCAB_SIZE).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = Adam(decoder.parameters(), lr=LR)


print("Starting training...")
print("Vocabulary size:", VOCAB_SIZE)

# ---------------- TRAIN LOOP ----------------
for epoch in range(EPOCHS):
    total_loss = 0
    step = 0

    for img_name, captions in captions_data.items():
        img_path = os.path.join(IMAGE_DIR, img_name)
        if not os.path.exists(img_path):
               continue
        image = Image.open(img_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            image_features = encoder(image)
            image_features = image_features.view(1, -1, 2048)

        for caption in captions:
            tokens = tokenizer.encode(caption)
            input_seq = torch.tensor(tokens[:-1]).unsqueeze(0)
            target_seq = torch.tensor(tokens[1:]).unsqueeze(0)

            optimizer.zero_grad()
            outputs = decoder(image_features, input_seq)
            loss = criterion(
                outputs.view(-1, VOCAB_SIZE),
                target_seq.view(-1)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            step += 1

    avg_loss = total_loss / step
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")

print("Training completed!")

# Save model
torch.save(decoder.state_dict(), "decoder.pth")
print("Model saved as decoder.pth")
