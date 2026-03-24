import torch
import torch.nn as nn
import torchvision.models as models

class ResNetCIFAR(nn.Module):
    """
    ResNet18 implementation adapted for CIFAR-10.
    
    Attributes:
        model (nn.Module): The underlying ResNet model from torchvision.
    """
    def __init__(self, num_classes: int = 10, pretrained: bool = False, transfer_learning_option: int = 0):
        """
        Initializes the ResNet model.
        
        Args:
            num_classes (int): Number of output classes (default 10 for CIFAR-10).
            pretrained (bool): Whether to load ImageNet pre-trained weights.
            transfer_learning_option (int): 0 for standard/scratch, 1 for Option 1 (freeze early, train FC), 2 for Option 2 (finetune early layers).
        """
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet18(weights=weights)
        
        if transfer_learning_option == 1:
            for param in self.model.parameters():
                param.requires_grad = False
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        elif transfer_learning_option == 2:
            self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.model.maxpool = nn.Identity() 
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            for param in self.model.parameters():
                param.requires_grad = True
        else:
            self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.model.maxpool = nn.Identity() # type: ignore
            self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.
        
        Args:
            x (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Output logits.
        """
        return self.model(x)
