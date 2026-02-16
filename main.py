"""
Main Entry Point for CFD Trustworthiness Prediction Project

This script provides a command-line interface to:
1. Train the basic CNN model
2. Train the ResNet18 model
3. Generate saliency maps
4. Generate synthetic faces (StyleGAN2)
5. Evaluate trained models
6. Run full pipeline

Usage:
    python main.py --task train_basic
    python main.py --task train_resnet
    python main.py --task saliency --model resnet
    python main.py --task evaluate
    python main.py --task all
"""

import argparse
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src import config
from src.data_loader import create_data_loaders, load_norming_data, denormalize_trustworthiness
from src.basic_nn import BasicCNN, BasicCNNTrainer, create_basic_cnn, load_trained_basic_cnn
from src.resnet_model import ResNetTrustworthiness, ResNetTrainer, create_resnet_model, load_trained_resnet
from src.saliency import (
    generate_saliency_report, compare_saliency_methods,
    VanillaGradient, SmoothGrad
)


def set_seed(seed: int = None):
    """Set random seeds for reproducibility."""
    seed = seed or config.RANDOM_SEED
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"Random seed set to {seed}")


def train_basic_cnn():
    """Train the basic CNN model."""
    print("\n" + "=" * 60)
    print("TRAINING BASIC CNN")
    print("=" * 60)
    
    # Create data loaders
    train_loader, val_loader, test_loader, _ = create_data_loaders(
        include_expressions=True
    )
    
    # Create model
    model = create_basic_cnn()
    print(f"\nModel architecture:\n{model}")
    
    # Create trainer
    trainer = BasicCNNTrainer(model)
    
    # Train
    history = trainer.train(train_loader, val_loader)
    
    # Plot training curves
    plot_training_curves(
        history['train_losses'],
        history['val_losses'],
        'Basic CNN Training',
        config.OUTPUTS_DIR / 'basic_cnn_training.png'
    )
    
    # Evaluate on test set
    test_loss, test_r2 = trainer.validate(test_loader)
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.6f}")
    print(f"  R²: {test_r2:.4f}")
    
    return model, history


def train_resnet():
    """Train the ResNet18 model."""
    print("\n" + "=" * 60)
    print("TRAINING RESNET18")
    print("=" * 60)
    
    # Create data loaders
    train_loader, val_loader, test_loader, _ = create_data_loaders(
        include_expressions=True
    )
    
    # Create model
    model = create_resnet_model(pretrained=True, freeze_features=False)
    
    # Create trainer
    trainer = ResNetTrainer(model, differential_lr=True)
    
    # Train
    history = trainer.train(train_loader, val_loader)
    
    # Plot training curves
    plot_training_curves(
        history['train_losses'],
        history['val_losses'],
        'ResNet18 Training',
        config.OUTPUTS_DIR / 'resnet_training.png'
    )
    
    # Evaluate on test set
    test_loss, test_r2 = trainer.validate(test_loader)
    print(f"\nTest Results:")
    print(f"  Loss: {test_loss:.6f}")
    print(f"  R²: {test_r2:.4f}")
    
    return model, history


def generate_saliency(model_type: str = 'resnet'):
    """Generate saliency maps for a trained model."""
    print("\n" + "=" * 60)
    print(f"GENERATING SALIENCY MAPS ({model_type.upper()})")
    print("=" * 60)
    
    # Load model
    if model_type == 'basic':
        model = load_trained_basic_cnn()
    else:
        model = load_trained_resnet()
    
    # Create dataset
    _, _, _, full_dataset = create_data_loaders(include_expressions=True)
    
    # Generate saliency reports with different methods
    for method in ['vanilla', 'smoothgrad']:
        print(f"\nGenerating {method} saliency maps...")
        output_dir = config.SALIENCY_DIR / model_type / method
        generate_saliency_report(
            model,
            full_dataset,
            num_samples=config.SALIENCY_CONFIG['num_samples'],
            output_dir=output_dir,
            method=method
        )
    
    # Generate comparison for a few samples
    print("\nGenerating method comparisons...")
    comparison_dir = config.SALIENCY_DIR / model_type / 'comparisons'
    comparison_dir.mkdir(parents=True, exist_ok=True)
    
    for i in range(min(5, len(full_dataset))):
        image, trust, model_id = full_dataset[i]
        compare_saliency_methods(
            model,
            image,
            model_id,
            save_path=comparison_dir / f"comparison_{model_id}.png",
            show=False
        )


def evaluate_models():
    """Evaluate and compare both models."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    # Create test loader
    _, _, test_loader, full_dataset = create_data_loaders(include_expressions=True)
    
    results = {}
    
    # Evaluate Basic CNN
    try:
        basic_model = load_trained_basic_cnn()
        basic_trainer = BasicCNNTrainer(basic_model)
        basic_loss, basic_r2 = basic_trainer.validate(test_loader)
        results['Basic CNN'] = {'loss': basic_loss, 'r2': basic_r2}
        print(f"\nBasic CNN - Loss: {basic_loss:.6f}, R²: {basic_r2:.4f}")
    except FileNotFoundError:
        print("\nBasic CNN model not found. Train it first with --task train_basic")
    
    # Evaluate ResNet
    try:
        resnet_model = load_trained_resnet()
        resnet_trainer = ResNetTrainer(resnet_model)
        resnet_loss, resnet_r2 = resnet_trainer.validate(test_loader)
        results['ResNet18'] = {'loss': resnet_loss, 'r2': resnet_r2}
        print(f"ResNet18 - Loss: {resnet_loss:.6f}, R²: {resnet_r2:.4f}")
    except FileNotFoundError:
        print("\nResNet model not found. Train it first with --task train_resnet")
    
    # Detailed predictions for a few samples
    if results:
        print("\n" + "-" * 40)
        print("Sample Predictions:")
        print("-" * 40)
        
        model = resnet_model if 'ResNet18' in results else basic_model
        model.eval()
        
        for i in range(min(10, len(full_dataset))):
            image, trust, model_id = full_dataset[i]
            
            with torch.no_grad():
                pred = model(image.unsqueeze(0).to(config.DEVICE)).item()
            
            actual = denormalize_trustworthiness(trust.item())
            predicted = denormalize_trustworthiness(pred)
            error = abs(actual - predicted)
            
            print(f"  {model_id}: Actual={actual:.2f}, Predicted={predicted:.2f}, Error={error:.2f}")
    
    return results


def plot_training_curves(
    train_losses: list,
    val_losses: list,
    title: str,
    save_path: Path
):
    """Plot training and validation loss curves."""
    plt.figure(figsize=(10, 6))
    
    epochs = range(1, len(train_losses) + 1)
    plt.plot(epochs, train_losses, 'b-', label='Training Loss')
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved training curves to {save_path}")
    plt.close()


def analyze_data():
    """Analyze the CFD dataset."""
    print("\n" + "=" * 60)
    print("DATA ANALYSIS")
    print("=" * 60)
    
    # Load norming data
    df = load_norming_data()
    
    print(f"\nDataset Statistics:")
    print(f"  Total models: {len(df)}")
    print(f"  Trustworthiness range: {df['Trustworthy'].min():.2f} - {df['Trustworthy'].max():.2f}")
    print(f"  Mean trustworthiness: {df['Trustworthy'].mean():.2f}")
    print(f"  Std trustworthiness: {df['Trustworthy'].std():.2f}")
    
    # Distribution by ethnicity
    if 'EthnicitySelf' in df.columns:
        print(f"\nTrustworthiness by Ethnicity:")
        for eth in df['EthnicitySelf'].unique():
            subset = df[df['EthnicitySelf'] == eth]
            print(f"  {eth}: n={len(subset)}, mean={subset['Trustworthy'].mean():.2f}")
    
    # Distribution by gender
    if 'GenderSelf' in df.columns:
        print(f"\nTrustworthiness by Gender:")
        for gender in df['GenderSelf'].unique():
            subset = df[df['GenderSelf'] == gender]
            print(f"  {gender}: n={len(subset)}, mean={subset['Trustworthy'].mean():.2f}")
    
    # Plot distribution
    plt.figure(figsize=(10, 6))
    plt.hist(df['Trustworthy'], bins=30, edgecolor='black', alpha=0.7)
    plt.xlabel('Trustworthiness Rating')
    plt.ylabel('Count')
    plt.title('Distribution of Trustworthiness Ratings in CFD')
    plt.axvline(df['Trustworthy'].mean(), color='red', linestyle='--', label=f'Mean: {df["Trustworthy"].mean():.2f}')
    plt.legend()
    
    config.create_directories()
    plt.savefig(config.OUTPUTS_DIR / 'trustworthiness_distribution.png', dpi=150, bbox_inches='tight')
    print(f"\nSaved distribution plot to {config.OUTPUTS_DIR / 'trustworthiness_distribution.png'}")
    plt.close()


def run_full_pipeline():
    """Run the complete training and evaluation pipeline."""
    print("\n" + "=" * 60)
    print("RUNNING FULL PIPELINE")
    print("=" * 60)
    
    # Analyze data
    analyze_data()
    
    # Train Basic CNN
    train_basic_cnn()
    
    # Train ResNet
    train_resnet()
    
    # Evaluate models
    evaluate_models()
    
    # Generate saliency maps
    generate_saliency('resnet')
    
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"All outputs saved to: {config.OUTPUTS_DIR}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CFD Trustworthiness Prediction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --task train_basic    # Train basic CNN
  python main.py --task train_resnet   # Train ResNet18
  python main.py --task saliency       # Generate saliency maps
  python main.py --task evaluate       # Evaluate models
  python main.py --task analyze        # Analyze dataset
  python main.py --task all            # Run full pipeline
        """
    )
    
    parser.add_argument(
        '--task',
        type=str,
        choices=['train_basic', 'train_resnet', 'saliency', 'evaluate', 'analyze', 'all'],
        default='all',
        help='Task to run'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['basic', 'resnet'],
        default='resnet',
        help='Model type for saliency generation'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=config.RANDOM_SEED,
        help='Random seed'
    )
    
    args = parser.parse_args()
    
    # Setup
    set_seed(args.seed)
    config.create_directories()
    config.print_config()
    
    # Run task
    if args.task == 'train_basic':
        train_basic_cnn()
    elif args.task == 'train_resnet':
        train_resnet()
    elif args.task == 'saliency':
        generate_saliency(args.model)
    elif args.task == 'evaluate':
        evaluate_models()
    elif args.task == 'analyze':
        analyze_data()
    elif args.task == 'all':
        run_full_pipeline()


if __name__ == "__main__":
    main()
