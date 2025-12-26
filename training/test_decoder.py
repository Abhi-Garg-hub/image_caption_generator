import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.decoder import TransformerDecoder

batch_size = 1
vocab_size = 1000
seq_len = 10

# Fake image features from encoder
image_features = torch.randn(batch_size, 196, 2048)

# Fake caption tokens
captions = torch.randint(0, vocab_size, (batch_size, seq_len))

decoder = TransformerDecoder(vocab_size=vocab_size)
output = decoder(image_features, captions)

print("Output shape:", output.shape)
