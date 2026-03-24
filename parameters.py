import argparse
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class TrainingArgs:
    """Arguments related to the training loop."""
    epochs: int = field(default=10, metadata={"help": "Number of training epochs."})
    batch_size: int = field(default=128, metadata={"help": "Batch size for training and testing."})
    learning_rate: float = field(default=0.001, metadata={"help": "Learning rate."})
    weight_decay: float = field(default=1e-4, metadata={"help": "Weight decay for optimizer."})
    label_smoothing: float = field(default=0.0, metadata={"help": "Label smoothing epsilon."})
    teacher_model_path: Optional[str] = field(default=None, metadata={"help": "Path to the teacher model for distillation."})
    temperature: float = field(default=4.0, metadata={"help": "Temperature for knowledge distillation."})
    alpha: float = field(default=0.5, metadata={"help": "Alpha for knowledge distillation."})
    kd_true_class_only: bool = field(default=False, metadata={"help": "Assign probability only to true class for KD."})

@dataclass
class ModelArgs:
    """Arguments related to the model architecture."""
    model_type: str = field(default="resnet18", metadata={"help": "Type of model: resnet18, mobilenet, simple_cnn."})
    pretrained: bool = field(default=False, metadata={"help": "Whether to use pretrained weights."})
    transfer_learning_option: int = field(default=0, metadata={"help": "0: none, 1: resize config (freeze early), 2: change early conv (finetune)."})
    num_classes: int = field(default=10, metadata={"help": "Number of classes for CIFAR-10."})

@dataclass
class EnvironmentArgs:
    """Arguments related to the environment."""
    seed: int = field(default=42, metadata={"help": "Random seed."})
    device: str = field(default="cuda", metadata={"help": "Device to run on (cuda or cpu)."})
    data_dir: str = field(default="./data", metadata={"help": "Directory for CIFAR-10 data."})
    save_dir: str = field(default="./checkpoints", metadata={"help": "Directory to save models and plots."})
    experiment_name: str = field(default="", metadata={"help": "Name of the experiment."})

def parse_args() -> tuple[TrainingArgs, ModelArgs, EnvironmentArgs]:
    """
    Parses command line arguments into dataclasses.
    
    Returns:
        tuple[TrainingArgs, ModelArgs, EnvironmentArgs]: Parsed configurations.
    """
    parser = argparse.ArgumentParser(description="CS515 HW1b Run Script")
    parser.add_argument('--epochs', type=int, default=10, help="Number of training epochs.")
    parser.add_argument('--batch_size', type=int, default=128, help="Batch size.")
    parser.add_argument('--learning_rate', type=float, default=0.001, help="Learning rate.")
    parser.add_argument('--weight_decay', type=float, default=1e-4, help="Weight decay.")
    parser.add_argument('--label_smoothing', type=float, default=0.0, help="Label smoothing epsilon.")
    parser.add_argument('--teacher_model_path', type=str, default=None, help="Path to teacher model.")
    parser.add_argument('--temperature', type=float, default=4.0, help="Temperature for KD.")
    parser.add_argument('--alpha', type=float, default=0.5, help="Alpha for KD.")
    parser.add_argument('--kd_true_class_only', action='store_true', help="KD variant keeping probability only for true class.")
    
    parser.add_argument('--model_type', type=str, default="resnet18", help="Model type: resnet18, mobilenet, simple_cnn.")
    parser.add_argument('--pretrained', action='store_true', help="Use pretrained model.")
    parser.add_argument('--transfer_learning_option', type=int, default=0, help="Transfer learning option (0, 1, 2).")
    parser.add_argument('--num_classes', type=int, default=10, help="Num classes.")
    
    parser.add_argument('--seed', type=int, default=42, help="Random seed.")
    parser.add_argument('--device', type=str, default="cuda", help="Device (cuda/cpu).")
    parser.add_argument('--data_dir', type=str, default="./data", help="Data directory.")
    parser.add_argument('--save_dir', type=str, default="./checkpoints", help="Save directory.")
    parser.add_argument('--experiment_name', type=str, default="", help="Experiment name.")

    args = parser.parse_args()

    training_args = TrainingArgs(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        teacher_model_path=args.teacher_model_path,
        temperature=args.temperature,
        alpha=args.alpha,
        kd_true_class_only=args.kd_true_class_only
    )
    model_args = ModelArgs(
        model_type=args.model_type,
        pretrained=args.pretrained,
        transfer_learning_option=args.transfer_learning_option,
        num_classes=args.num_classes
    )
    env_args = EnvironmentArgs(
        seed=args.seed,
        device=args.device,
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        experiment_name=args.experiment_name
    )

    return training_args, model_args, env_args
