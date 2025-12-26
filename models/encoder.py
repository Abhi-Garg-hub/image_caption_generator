import torch
import torch.nn as nn
from torchvision import models


class ImageEncoder(nn.Module):
    """
    CNN Encoder that extracts feature vectors from images.
    We use a pretrained ResNet50 and remove its classification head.
    """

    def __init__(self, encoded_image_size=14):
        super(ImageEncoder, self).__init__()

        self.encoded_image_size = encoded_image_size

        # Load pretrained ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # Remove the last fully connected layer
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)

        # Adaptive pooling to get fixed-size feature maps
        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            (encoded_image_size, encoded_image_size)
        )

        # Freeze ResNet parameters
        for param in self.resnet.parameters():
            param.requires_grad = False

    def forward(self, images):
        """
        images: (batch_size, 3, H, W)
        returns: encoded image features
        """
        features = self.resnet(images)
        features = self.adaptive_pool(features)
        features = features.permute(0, 2, 3, 1)
        return features
