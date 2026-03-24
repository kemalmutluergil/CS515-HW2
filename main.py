import os
import torch
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from parameters import parse_args, TrainingArgs, ModelArgs, EnvironmentArgs
from models import ResNetCIFAR, SimpleCNN, MobileNetCIFAR
from train import train_epoch
from test import test_model, count_flops, visualize_tsne

def get_dataloaders(env_args: EnvironmentArgs, model_args: ModelArgs, train_args: TrainingArgs) -> tuple[DataLoader, DataLoader]:
    """
    Creates and returns the training and testing dataloaders for CIFAR-10.
    """
    if model_args.transfer_learning_option == 1:
        # Resize to ImageNet dimensions
        transform_train = transforms.Compose([
            transforms.Resize(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
    else:
        # Standard CIFAR-10 dimensions
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])

    os.makedirs(env_args.data_dir, exist_ok=True)
    
    trainset = torchvision.datasets.CIFAR10(root=env_args.data_dir, train=True,
                                            download=True, transform=transform_train)
    trainloader = DataLoader(trainset, batch_size=train_args.batch_size,
                             shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root=env_args.data_dir, train=False,
                                           download=True, transform=transform_test)
    testloader = DataLoader(testset, batch_size=train_args.batch_size,
                            shuffle=False, num_workers=2)
                            
    return trainloader, testloader

def get_model(model_args: ModelArgs) -> torch.nn.Module:
    """
    Instantiates the model based on configuration.
    """
    if model_args.model_type == "resnet18":
        model = ResNetCIFAR(num_classes=model_args.num_classes,
                            pretrained=model_args.pretrained,
                            transfer_learning_option=model_args.transfer_learning_option)
    elif model_args.model_type == "mobilenet":
        model = MobileNetCIFAR(num_classes=model_args.num_classes,
                               pretrained=model_args.pretrained)
    elif model_args.model_type == "simple_cnn":
        model = SimpleCNN(num_classes=model_args.num_classes)
    else:
        raise ValueError(f"Unknown model type: {model_args.model_type}")
        
    return model

def main():
    train_args, model_args, env_args = parse_args()

    torch.manual_seed(env_args.seed)
    
    device = torch.device(env_args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    trainloader, testloader = get_dataloaders(env_args, model_args, train_args)
    
    model = get_model(model_args)

    teacher_model = None
    if train_args.teacher_model_path:
        teacher_model = ResNetCIFAR(num_classes=model_args.num_classes, pretrained=False, transfer_learning_option=0)
        teacher_model.load_state_dict(torch.load(train_args.teacher_model_path, map_location=device))
        teacher_model = teacher_model.to(device)
        teacher_model.eval()
        print(f"Loaded teacher model from {train_args.teacher_model_path}")
        
    exp_name = env_args.experiment_name if env_args.experiment_name else model_args.model_type

    input_res = (3, 224, 224) if model_args.transfer_learning_option == 1 else (3, 32, 32)
    macs, params = count_flops(model, input_res=input_res)
    flops_str = f"[{exp_name}] Complexity: {macs} Mac, {params} parameters\n"
    print(flops_str.strip())
    os.makedirs(env_args.save_dir, exist_ok=True)
    with open(os.path.join(env_args.save_dir, f"{exp_name}_flops.txt"), "w") as f:
        f.write(flops_str)
    
    optimizer = optim.Adam(model.parameters(), lr=train_args.learning_rate, weight_decay=train_args.weight_decay)
    
    best_acc = 0.0
    
    train_losses = []
    test_losses = []
    test_accs = []
    
    for epoch in range(1, train_args.epochs + 1):
        train_loss = train_epoch(model, trainloader, optimizer, device,
                                 label_smoothing=train_args.label_smoothing,
                                 teacher_model=teacher_model,
                                 temperature=train_args.temperature,
                                 alpha=train_args.alpha,
                                 kd_true_class_only=train_args.kd_true_class_only)
                                 
        test_loss, test_acc = test_model(model, testloader, device)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        
        print(f"Epoch [{epoch}/{train_args.epochs}] Train Loss: {train_loss:.4f} "
              f"| Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
              
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(env_args.save_dir, f"{exp_name}_best.pth")
            torch.save(model.state_dict(), save_path)
            
    print(f"Training completed. Best Test Accuracy: {best_acc:.2f}%")

    epochs_range = range(1, train_args.epochs + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(epochs_range, train_losses, label='Train Loss')
    ax1.plot(epochs_range, test_losses, label='Test Loss')
    ax1.set_title('Loss over Epochs')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    ax2.plot(epochs_range, test_accs, label='Test Accuracy', color='green')
    ax2.set_title('Accuracy over Epochs')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(env_args.save_dir, f"{exp_name}_curves.png"))
    plt.close()

    best_model_path = os.path.join(env_args.save_dir, f"{exp_name}_best.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        tsne_save_path = os.path.join(env_args.save_dir, f"{exp_name}_tsne.png")
        print(f"Generating t-SNE plot at {tsne_save_path}...")
        visualize_tsne(model, testloader, device, save_path=tsne_save_path, num_samples=1000)
    
if __name__ == "__main__":
    main()
