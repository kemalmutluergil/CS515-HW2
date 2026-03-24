import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ptflops import get_model_complexity_info
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np

def test_model(model: nn.Module, dataloader: DataLoader, device: torch.device) -> tuple[float, float]:
    """
    Evaluates the model on the test set.
    
    Args:
        model (nn.Module): The model to evaluate.
        dataloader (DataLoader): Test data loader.
        device (torch.device): Device to evaluate on.
        
    Returns:
        tuple[float, float]: Tuple containing (average_loss, accuracy).
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy

def count_flops(model: nn.Module, input_res: tuple[int, int, int] = (3, 32, 32)) -> tuple[str, str]:
    """
    Counts properties (FLOPs and parameters) of the model.
    
    Args:
        model (nn.Module): The model to profile.
        input_res (tuple): Input resolution.
        
    Returns:
        tuple[str, str]: Mac/FLOPs count and parameter count.
    """
    macs, params = get_model_complexity_info(model, input_res, as_strings=True,
                                             print_per_layer_stat=False, verbose=False)
    return macs, params

def visualize_tsne(model: nn.Module, dataloader: DataLoader, device: torch.device,
                   save_path: str, num_samples: int = 1000) -> None:
    """
    Visualizes the pre-classification features of the model using t-SNE.
    
    Args:
        model (nn.Module): The model to extract features from.
        dataloader (DataLoader): Data loader to use for visualization.
        device (torch.device): Device to evaluate on.
        save_path (str): Path to save the resulting plot.
        num_samples (int): Max number of samples to plot.
    """
    model.eval()
    features_list = []
    labels_list = []
    
    features_captured = None
    
    def hook(module, input, output):
        nonlocal features_captured
        features_captured = input[0].detach().cpu().numpy()

    hook_handle = None

    try:
        layer_to_hook = None
        if hasattr(model, 'model') and hasattr(model.model, 'fc'):
            layer_to_hook = model.model.fc
        elif hasattr(model, 'classifier'):
            if isinstance(model.classifier, nn.Sequential):
                layer_to_hook = model.classifier[-1]
        elif hasattr(model, 'model') and hasattr(model.model, 'classifier'):
            if isinstance(model.model.classifier, nn.Sequential):
                layer_to_hook = model.model.classifier[-1]
                
        if layer_to_hook is not None:
            hook_handle = layer_to_hook.register_forward_hook(hook)
    except Exception as e:
        print(f"Warning: Could not attach t-SNE hook -> {e}")

    collected = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            _ = model(inputs)
            
            if features_captured is not None:
                batch_features = features_captured.reshape(features_captured.shape[0], -1)
                features_list.append(batch_features)
                labels_list.append(labels.numpy())
                collected += batch_features.shape[0]
                features_captured = None
                
            if collected >= num_samples:
                break
                
    if hook_handle:
        hook_handle.remove()
        
    if not features_list:
        print("No features captured for t-SNE plot.")
        return
        
    features = np.concatenate(features_list, axis=0)[:num_samples]
    labels_arr = np.concatenate(labels_list, axis=0)[:num_samples]
    
    features_2d = TSNE(n_components=2, random_state=42).fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels_arr, cmap='tab10', alpha=0.7)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.title("t-SNE Visualization of Model Features")
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
