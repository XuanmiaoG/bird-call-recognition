"""A compact CNN that scores each bird species independently."""
import torch
from torch import nn


class BirdCNN(nn.Module):
    def __init__(self, n_species):
        super().__init__()
        layers = []
        for channels_in, channels_out in [(1, 24), (24, 48), (48, 96), (96, 128)]:
            layers.extend([
                nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(256, n_species))

    def forward(self, x):
        x = self.encoder(x)
        # Average pooling captures background context, while max pooling picks up short calls.
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1)
        return self.classifier(pooled)
