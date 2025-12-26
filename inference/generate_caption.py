import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "utils"))

import torch
from torchvision import transforms
from PIL import Image

from models.encoder import ImageEncoder
from models.decoder import TransformerDecoder
from tokenizer import Tokenizer

import json


DEVICE = "cpu"
IMAGE_SIZE = 224
MAX_LEN = 20

IMAGE_DIR = "data/images"
CAPTION_FILE = "data/captions.json"


# Load captions to rebuild tokenizer
with open(CAPTION_FILE, "r") as f:
    captions_data = json.load(f)

tokenizer = Tokenizer()
all_captions = []
for caps in captions_data.values():
    all_captions.extend(caps)

tokenizer.build_vocab(all_captions)
VOCAB_SIZE = tokenizer.vocab_size

# Load models
encoder = ImageEncoder().to(DEVICE)
decoder = TransformerDecoder(vocab_size=VOCAB_SIZE).to(DEVICE)
decoder.load_state_dict(torch.load("decoder.pth", map_location=DEVICE))
decoder.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        image_features = encoder(image)
        image_features = image_features.view(1, -1, 2048)

        caption = [tokenizer.word2idx["<START>"]]

        for _ in range(MAX_LEN):
            input_seq = torch.tensor(caption).unsqueeze(0)
            outputs = decoder(image_features, input_seq)
            next_word = outputs.argmax(dim=-1)[0, -1].item()

            if next_word == tokenizer.word2idx["<END>"]:
                break

            caption.append(next_word)

    return tokenizer.decode(caption)


# ----------- RUN DEMO -----------
test_image = os.path.join(IMAGE_DIR, list(captions_data.keys())[0])
result = generate_caption(test_image)

print("Image:", test_image)
print("Generated Caption:", result)
