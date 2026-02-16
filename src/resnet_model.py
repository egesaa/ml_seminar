"""
ResNet18 Pre-trained Model for Trustworthiness Prediction

This module uses transfer learning with a pre-trained ResNet18 model.
ResNet18 was trained on ImageNet (1.4M images, 1000 classes) and learned
rich visual features that transfer well to face analysis tasks.

Transfer Learning Strategy:
1. Load ResNet18 with ImageNet pre-trained weights
2. Replace the final classification layer with a regression head
3. Fine-tune all layers (or optionally freeze early layers)
4. Train on CFD trustworthiness data

Why ResNet18?
- Deep enough to capture complex features (18 layers)
- Not so deep that it's slow to train (unlike ResNet50/101)
- Skip connections help with gradient flow
- Widely used and well-documented
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Tuple, Optional
import numpy as np

from . import config


class ResNetTrustworthiness(nn.Module):
    """
    ResNet18-based model for trustworthiness prediction.
    
    Uses transfer learning: the convolutional backbone is pre-trained
    on ImageNet, and we add a custom regression head for trustworthiness.
    
    Architecture:
    - ResNet18 backbone (up to avgpool layer)
    - Custom regression head: FC -> ReLU -> Dropout -> FC -> Sigmoid
    """
    
    def __init__(
        self,
        pretrained: bool = True,
        freeze_features: bool = False,
        fc_hidden: int = 256
    ):
        """
        Initialize the ResNet model.
        
        Args:
            pretrained: Use ImageNet pre-trained weights
            freeze_features: If True, freeze all conv layers (train only head)
            fc_hidden: Hidden units in the regression head
        """
        super(ResNetTrustworthiness, self).__init__()
        
        # Load pre-trained ResNet18
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.backbone = models.resnet18(weights=weights)
            print("Loaded ResNet18 with ImageNet pre-trained weights")
        else:
            self.backbone = models.resnet18(weights=None)
            print("Initialized ResNet18 with random weights")
        
        # Get the number of features from the backbone
        num_features = self.backbone.fc.in_features  # 512 for ResNet18
        
        # Remove the original classification head
        self.backbone.fc = nn.Identity()
        
        # Optionally freeze the backbone
        if freeze_features:
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone layers frozen - only training regression head")
        else:
            print("Fine-tuning all layers")
        
        # Custom regression head
        self.regression_head = nn.Sequential(
            nn.Linear(num_features, fc_hidden),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fc_hidden, 1),
            nn.Sigmoid()  # Output in [0, 1] for normalized trustworthiness
        )
        
        self.num_features = num_features
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Predicted trustworthiness scores of shape (B, 1)
        """
        # Extract features using ResNet backbone
        features = self.backbone(x)
        
        # Regression prediction
        output = self.regression_head(features)
        
        return output
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from the backbone (before regression head).
        Useful for visualization and analysis.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            
        Returns:
            Feature tensor of shape (B, 512)
        """
        return self.backbone(x)
    
    def unfreeze_layers(self, num_layers: int = None):
        """
        Unfreeze layers for fine-tuning.
        
        Args:
            num_layers: Number of layers to unfreeze from the end.
                       If None, unfreeze all layers.
        """
        # Get all backbone parameters in a list
        params = list(self.backbone.parameters())
        
        if num_layers is None:
            # Unfreeze all
            for param in params:
                param.requires_grad = True
        else:
            # Unfreeze last num_layers
            for param in params[-num_layers:]:
                param.requires_grad = True


class ResNetTrainer:
    """
    Trainer class for the ResNet model.
    
    Similar to BasicCNNTrainer but with specific optimizations for
    transfer learning (different learning rates for backbone vs head).
    """
    
    def __init__(
        self,
        model: ResNetTrustworthiness,
        device: torch.device = None,
        learning_rate: float = None,
        weight_decay: float = None,
        differential_lr: bool = True
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The ResNet model to train
            device: Device to train on
            learning_rate: Base learning rate
            weight_decay: L2 regularization
            differential_lr: Use lower LR for backbone, higher for head
        """
        self.device = device or config.DEVICE
        self.model = model.to(self.device)
        
        lr = learning_rate or config.LEARNING_RATE
        wd = weight_decay or config.WEIGHT_DECAY
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer with optional differential learning rates
        if differential_lr:
            # Lower learning rate for pre-trained backbone
            # Higher learning rate for new regression head
            param_groups = [
                {'params': model.backbone.parameters(), 'lr': lr * 0.1},
                {'params': model.regression_head.parameters(), 'lr': lr}
            ]
            self.optimizer = torch.optim.Adam(param_groups, weight_decay=wd)
            print(f"Using differential LR: backbone={lr*0.1:.6f}, head={lr:.6f}")
        else:
            self.optimizer = torch.optim.Adam(
                model.parameters(), lr=lr, weight_decay=wd
            )
        
        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def train_epoch(self, train_loader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for images, targets, _ in train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device).unsqueeze(1)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self, val_loader) -> Tuple[float, float]:
        """Validate the model, return (loss, r_squared)."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets, _ in val_loader:
                images = images.to(self.device)
                targets = targets.to(self.device).unsqueeze(1)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
                num_batches += 1
                
                all_preds.extend(outputs.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())
        
        avg_loss = total_loss / num_batches
        
        # Calculate R-squared
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        ss_res = np.sum((all_targets - all_preds) ** 2)
        ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return avg_loss, r_squared
    
    def train(
        self,
        train_loader,
        val_loader,
        num_epochs: int = None,
        patience: int = None,
        save_path: str = None
    ) -> dict:
        """
        Full training loop with early stopping.
        
        Returns:
            Dictionary with training history
        """
        num_epochs = num_epochs or config.NUM_EPOCHS_RESNET
        patience = patience or config.PATIENCE
        
        if save_path is None:
            config.create_directories()
            save_path = config.MODELS_DIR / "resnet_best.pth"
        
        epochs_without_improvement = 0
        
        print(f"\nTraining ResNet18 for up to {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print("-" * 60)
        
        for epoch in range(num_epochs):
            # Training
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss, r_squared = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Print progress
            print(f"Epoch {epoch+1:3d}/{num_epochs} | "
                  f"Train Loss: {train_loss:.6f} | "
                  f"Val Loss: {val_loss:.6f} | "
                  f"R²: {r_squared:.4f}")
            
            # Check for improvement
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                epochs_without_improvement = 0
                
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'r_squared': r_squared
                }, save_path)
                print(f"  -> Saved best model (R² = {r_squared:.4f})")
            else:
                epochs_without_improvement += 1
            
            # Early stopping
            if epochs_without_improvement >= patience:
                print(f"\nEarly stopping after {epoch+1} epochs")
                break
        
        print("-" * 60)
        print(f"Training complete. Best validation loss: {self.best_val_loss:.6f}")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }


def create_resnet_model(pretrained: bool = True, freeze_features: bool = False) -> ResNetTrustworthiness:
    """
    Create a ResNet model with default configuration.
    
    Args:
        pretrained: Use ImageNet pre-trained weights
        freeze_features: Freeze backbone layers
        
    Returns:
        ResNetTrustworthiness model
    """
    return ResNetTrustworthiness(
        pretrained=pretrained,
        freeze_features=freeze_features,
        fc_hidden=config.RESNET_CONFIG['fc_hidden']
    )


def load_trained_resnet(model_path: str = None) -> ResNetTrustworthiness:
    """
    Load a trained ResNet model.
    
    Args:
        model_path: Path to the saved model checkpoint
        
    Returns:
        Loaded ResNet model
    """
    if model_path is None:
        model_path = config.MODELS_DIR / "resnet_best.pth"
    
    model = create_resnet_model(pretrained=False)  # Don't need ImageNet weights
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(config.DEVICE)
    model.eval()
    
    return model
    

if __name__ == "__main__":
    # Test the model
    print("Testing ResNet model...")
    
    model = create_resnet_model(pretrained=True)
    print(f"\nModel created successfully")
    
    # Test forward pass
    x = torch.randn(4, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    y = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test feature extraction
    features = model.get_features(x)
    print(f"Feature shape: {features.shape}")
