import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=512,
        num_heads=8,
        num_layers=6,
        dropout=0.1,
    ):
        super().__init__()

        # 🔹 Project image features (2048 → 512)
        self.image_proj = nn.Linear(2048, embed_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoding = PositionalEncoding(embed_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, image_features, captions):
        """
        image_features: (batch, 196, 2048)
        captions: (batch, seq_len)
        """

        # ✅ FIX: project image features
        memory = self.image_proj(image_features)

        # Embed captions
        embeddings = self.embedding(captions)
        embeddings = self.pos_encoding(embeddings)
        embeddings = self.dropout(embeddings)

        # Transformer decoding
        output = self.transformer_decoder(
            tgt=embeddings,
            memory=memory,
        )

        logits = self.fc_out(output)
        return logits
