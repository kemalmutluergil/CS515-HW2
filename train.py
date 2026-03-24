import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional

def get_loss_function(label_smoothing: float = 0.0) -> nn.Module:
    """
    Returns the appropriate loss function based on label smoothing.
    
    Args:
        label_smoothing (float): Epsilon for label smoothing.
        
    Returns:
        nn.Module: Loss function.
    """
    if label_smoothing > 0.0:
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    else:
        return nn.CrossEntropyLoss()

def distillation_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                      labels: torch.Tensor, temperature: float, alpha: float,
                      kd_true_class_only: bool = False) -> torch.Tensor:
    """
    Computes the knowledge distillation loss.
    
    Args:
        student_logits (torch.Tensor): Logits from the student model.
        teacher_logits (torch.Tensor): Logits from the teacher model.
        labels (torch.Tensor): True labels.
        temperature (float): Temperature for softening probabilities.
        alpha (float): Weight for the distillation loss component.
        kd_true_class_only (bool): If True, assign teacher probability only to true class, rest equally.
        
    Returns:
        torch.Tensor: The calculated loss.
    """
    student_log_probs = nn.functional.log_softmax(student_logits / temperature, dim=1)
    
    if kd_true_class_only:
        teacher_probs = nn.functional.softmax(teacher_logits / temperature, dim=1)
        batch_size, num_classes = teacher_probs.shape
        
        true_class_probs = teacher_probs[torch.arange(batch_size), labels].unsqueeze(1)
        
        remaining_prob = (1.0 - true_class_probs) / (num_classes - 1)
        
        modified_teacher_probs = remaining_prob.repeat(1, num_classes)
        modified_teacher_probs[torch.arange(batch_size), labels] = true_class_probs.squeeze(1)
        
        distill_loss = nn.functional.kl_div(student_log_probs, modified_teacher_probs, reduction='batchmean') * (temperature ** 2)
    else:
        teacher_probs = nn.functional.softmax(teacher_logits / temperature, dim=1)
        distill_loss = nn.functional.kl_div(student_log_probs, teacher_probs, reduction='batchmean') * (temperature ** 2)
        
    hard_loss = nn.functional.cross_entropy(student_logits, labels)
    
    return alpha * distill_loss + (1.0 - alpha) * hard_loss

def train_epoch(model: nn.Module, dataloader: DataLoader, optimizer: optim.Optimizer,
                device: torch.device, label_smoothing: float = 0.0,
                teacher_model: Optional[nn.Module] = None,
                temperature: float = 4.0, alpha: float = 0.5,
                kd_true_class_only: bool = False) -> float:
    """
    Trains the model for one epoch.
    
    Args:
        model (nn.Module): The model to train.
        dataloader (DataLoader): Training data loader.
        optimizer (optim.Optimizer): Optimizer.
        device (torch.device): Device to train on.
        label_smoothing (float): Epsilon for label smoothing.
        teacher_model (nn.Module, optional): Teacher model for distillation.
        temperature (float): Temperature for KD.
        alpha (float): Alpha for KD.
        kd_true_class_only (bool): Variant for KD.
        
    Returns:
        float: Average training loss for the epoch.
    """
    model.train()
    if teacher_model:
        teacher_model.eval()
        
    criterion = get_loss_function(label_smoothing)
    total_loss = 0.0
    
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        if teacher_model:
            with torch.no_grad():
                teacher_outputs = teacher_model(inputs)
            loss = distillation_loss(outputs, teacher_outputs, labels, temperature, alpha, kd_true_class_only)
        else:
            loss = criterion(outputs, labels)
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * inputs.size(0)
        
    return total_loss / len(dataloader.dataset)
