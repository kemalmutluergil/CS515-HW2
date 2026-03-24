import torch
import torch.nn as nn
import torchvision.models as models

class MobileNetCIFAR(nn.Module):
    """
    MobileNetV3 Small implementation adapted for CIFAR-10.
    
    Attributes:
        model (nn.Module): The underlying MobileNetV3 model from torchvision.
    """
    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        """
        Initializes the MobileNet model.
        
        Args:
            num_classes (int): Number of output classes (default 10 for CIFAR-10).
            pretrained (bool): Whether to load ImageNet pre-trained weights.
        """
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.mobilenet_v3_small(weights=weights)
        
        # Adapt classifier for CIFAR-10. The original classifier[3] is the last linear layer
        self.model.classifier[3] = nn.Linear(self.model.classifier[3].in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Output logits.
        """
        return self.model(x)
