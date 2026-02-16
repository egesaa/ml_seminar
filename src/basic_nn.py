"""
Basic Neural Network for Trustworthiness Prediction

This module implements a simple Convolutional Neural Network (CNN) from scratch
to predict trustworthiness ratings from face images.

Architecture:
- 3 Convolutional blocks (Conv2d -> BatchNorm -> ReLU -> MaxPool)
- Adaptive pooling to handle variable input sizes
- Fully connected layers for regression
- Dropout for regularization

This serves as a baseline to compare against the pretrained ResNet model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from . import config


class ConvBlock(nn.Module):
    """
    A basic convolutional block consisting of:
    - Convolutional layer
    - Batch normalization
    - ReLU activation
    - Max pooling
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super(ConvBlock, self).__init__()
        
        self.conv = nn.Conv2d(
            in_channels, 
            out_channels, 
            kernel_size=kernel_size,
            padding=kernel_size // 2  # Same padding
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x)
        x = self.pool(x)
        return x


class BasicCNN(nn.Module):
    """
    A basic CNN for trustworthiness regression.
    
    The network learns to extract features from face images and map them
    to a continuous trustworthiness score.
    
    Architecture Overview:
    Input: (B, 3, H, W) - RGB images
    -> ConvBlock 1: 3 -> 32 channels, spatial reduction
    -> ConvBlock 2: 32 -> 64 channels, spatial reduction
    -> ConvBlock 3: 64 -> 128 channels, spatial reduction
    -> Adaptive Pooling: Fixed 4x4 output
    -> Flatten: 128 * 4 * 4 = 2048 features
    -> FC1: 2048 -> 256 with dropout
    -> FC2: 256 -> 1 (trustworthiness score)
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        conv_channels: list = None,
        fc_hidden: int = 256,
        dropout: float = 0.5
    ):
        """
        Initialize the Basic CNN.
        
        Args:
            in_channels: Number of input channels (3 for RGB)
            conv_channels: List of channel sizes for conv layers [32, 64, 128]
            fc_hidden: Number of hidden units in FC layer
            dropout: Dropout probability
        """
        super(BasicCNN, self).__init__()
        
        if conv_channels is None:
            conv_channels = config.BASIC_CNN_CONFIG['conv_channels']
        
        # Build convolutional layers
        self.conv_blocks = nn.ModuleList()
        prev_channels = in_channels
        
        for out_channels in conv_channels:
            self.conv_blocks.append(ConvBlock(prev_channels, out_channels))
            prev_channels = out_channels
        
        # Adaptive pooling to get fixed-size output
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # Calculate flattened size
        self.flat_size = conv_channels[-1] * 4 * 4
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flat_size, fc_hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc_hidden, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Predicted trustworthiness scores of shape (B, 1)
        """
        # Convolutional feature extraction
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        # Adaptive pooling for fixed size
        x = self.adaptive_pool(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        # Sigmoid to constrain output to [0, 1] (since trustworthiness is normalized)
        x = torch.sigmoid(x)
        
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classification layer.
        Useful for visualization and analysis.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Feature tensor of shape (B, fc_hidden)
        """
        # Convolutional feature extraction
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        
        return x


class BasicCNNTrainer:
    """
    Trainer class for the Basic CNN model.
    
    Handles:
    - Training loop with validation
    - Early stopping
    - Learning rate scheduling
    - Model saving/loading
    """
    
    def __init__(
        self,
        model: BasicCNN,
        device: torch.device = None,
        learning_rate: float = None,
        weight_decay: float = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: The BasicCNN model to train
            device: Device to train on (defaults to config.DEVICE)
            learning_rate: Learning rate (defaults to config.LEARNING_RATE)
            weight_decay: L2 regularization (defaults to config.WEIGHT_DECAY)
        """
        self.device = device or config.DEVICE
        self.model = model.to(self.device)
        
        lr = learning_rate or config.LEARNING_RATE
        wd = weight_decay or config.WEIGHT_DECAY
        
        # Loss function: MSE for regression
        self.criterion = nn.MSELoss()
        
        # Optimizer: Adam with weight decay
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=wd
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
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader for training data
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for images, targets, _ in train_loader:
            images = images.to(self.device)
            targets = targets.to(self.device).unsqueeze(1)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate(self, val_loader) -> Tuple[float, float]:
        """
        Validate the model.
        
        Args:
            val_loader: DataLoader for validation data
            
        Returns:
            Tuple of (average loss, R-squared score)
        """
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
        import numpy as np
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
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            patience: Early stopping patience
            save_path: Path to save the best model
            
        Returns:
            Dictionary with training history
        """
        num_epochs = num_epochs or config.NUM_EPOCHS_BASIC
        patience = patience or config.PATIENCE
        
        if save_path is None:
            config.create_directories()
            save_path = config.MODELS_DIR / "basic_cnn_best.pth"
        
        epochs_without_improvement = 0
        
        print(f"\nTraining Basic CNN for up to {num_epochs} epochs...")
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
                print(f"\nEarly stopping after {epoch+1} epochs (no improvement for {patience} epochs)")
                break
        
        print("-" * 60)
        print(f"Training complete. Best validation loss: {self.best_val_loss:.6f}")
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }


def create_basic_cnn() -> BasicCNN:
    """Create a BasicCNN model with default configuration."""
    return BasicCNN(
        conv_channels=config.BASIC_CNN_CONFIG['conv_channels'],
        fc_hidden=config.BASIC_CNN_CONFIG['fc_hidden'],
        dropout=config.BASIC_CNN_CONFIG['dropout']
    )


def load_trained_basic_cnn(model_path: str = None) -> BasicCNN:
    """
    Load a trained BasicCNN model.
    
    Args:
        model_path: Path to the saved model checkpoint
        
    Returns:
        Loaded BasicCNN model
    """
    if model_path is None:
        model_path = config.MODELS_DIR / "basic_cnn_best.pth"
    
    model = create_basic_cnn()
    checkpoint = torch.load(model_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(config.DEVICE)
    model.eval()
    
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing BasicCNN model...")
    
    model = create_basic_cnn()
    print(f"\nModel architecture:")
    print(model)
    
    # Test forward pass
    x = torch.randn(4, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    y = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Output range: [{y.min().item():.4f}, {y.max().item():.4f}]")
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {num_params:,}")
    print(f"Trainable parameters: {num_trainable:,}")
