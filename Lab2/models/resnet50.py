import torch.nn as nn
from transformers import ResNetForImageClassification

class PretrainedResNet50(nn.Module):
    def __init__(
        self,
        num_classes: int = 21,
        freeze_backbone: bool = False,
        model_name: str = "microsoft/resnet-50"
    ):
        super().__init__()
        self.backbone = ResNetForImageClassification.from_pretrained(
            model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True
        )

        if freeze_backbone:
            for param in self.backbone.resnet.parameters():
                param.requires_grad = False

    def forward(self, x):
        return self.backbone(pixel_values=x).logits
