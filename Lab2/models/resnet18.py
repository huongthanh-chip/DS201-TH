import torch
from torch import nn


class ResNetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out = out + identity
        out = self.relu(out)

        return out


class ResNet18(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 21
    ):
        super().__init__()

        # Input: (B, 3, 224, 224)
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels, 64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(
                kernel_size=3,
                stride=2,
                padding=1
            )
        )  # (B, 64, 56, 56)

        # conv2_x: 2 residual blocks
        self.layer1 = nn.Sequential(
            ResNetBlock(64, 64),
            ResNetBlock(64, 64)
        )

        self.pool1 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=0
        )  # (B, 64, 27, 27)

        # conv3_x: 2 residual blocks
        self.layer2 = nn.Sequential(
            ResNetBlock(64, 128),
            ResNetBlock(128, 128)
        )

        self.pool2 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=0
        )  # (B, 128, 13, 13)

        # conv4_x: 2 residual blocks
        self.layer3 = nn.Sequential(
            ResNetBlock(128, 256),
            ResNetBlock(256, 256)
        )

        self.pool3 = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=0
        )  # (B, 256, 6, 6)

        # conv5_x: 2 residual blocks
        self.layer4 = nn.Sequential(
            ResNetBlock(256, 512),
            ResNetBlock(512, 512)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(
            in_features=512,
            out_features=num_classes
        )

    def forward(self, x):
        x = self.stem(x)

        x = self.layer1(x)
        x = self.pool1(x)

        x = self.layer2(x)
        x = self.pool2(x)

        x = self.layer3(x)
        x = self.pool3(x)

        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x)

        return logits