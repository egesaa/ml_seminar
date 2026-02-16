"""
Data Loading Module for Chicago Face Database (CFD)

This module handles:
1. Loading and parsing the norming data (Excel file)
2. Finding and loading face images
3. Creating PyTorch datasets and data loaders
4. Train/validation/test splitting
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from typing import Tuple, Optional, List, Dict

from . import config


class CFDDataset(Dataset):
    """
    PyTorch Dataset for the Chicago Face Database.
    
    Each sample contains:
    - image: A face image tensor (C, H, W)
    - trustworthiness: Normalized trustworthiness score [0, 1]
    - model_id: Identifier for the face (e.g., 'AF-200')
    """
    
    def __init__(
        self,
        data_df: pd.DataFrame,
        images_dir: Path,
        transform: Optional[transforms.Compose] = None,
        include_expressions: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_df: DataFrame with 'Model' and 'Trustworthy' columns
            images_dir: Path to the CFD images directory
            transform: Optional image transforms
            include_expressions: If True, include all expressions; else neutral only
        """
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.include_expressions = include_expressions
        
        # Build the dataset: find all valid image-label pairs
        self.samples = self._build_sample_list(data_df)
        
        print(f"Dataset created with {len(self.samples)} samples")
    
    def _build_sample_list(self, data_df: pd.DataFrame) -> List[Dict]:
        """
        Build a list of (image_path, trustworthiness, model_id) samples.
        
        For each model in the DataFrame, find all available images.
        """
        samples = []
        
        for _, row in data_df.iterrows():
            model_id = row['Model']
            trustworthiness = row['Trustworthy']
            
            # Normalize trustworthiness to [0, 1]
            trust_normalized = (trustworthiness - config.TRUST_MIN) / (config.TRUST_MAX - config.TRUST_MIN)
            trust_normalized = np.clip(trust_normalized, 0, 1)
            
            # Find the model's folder
            model_folder = self.images_dir / model_id
            
            if not model_folder.exists():
                continue
            
            # Find all .jpg files in the folder
            for img_file in model_folder.glob("*.jpg"):
                filename = img_file.name
                
                # Check if we should include this expression
                if not self.include_expressions:
                    # Only include neutral expressions (-N.jpg)
                    if not filename.endswith("-N.jpg"):
                        continue
                
                samples.append({
                    'image_path': img_file,
                    'trustworthiness': trust_normalized,
                    'trustworthiness_raw': trustworthiness,
                    'model_id': model_id,
                    'expression': self._extract_expression(filename)
                })
        
        return samples
    
    def _extract_expression(self, filename: str) -> str:
        """Extract expression code from filename."""
        # Filename format: CFD-AF-200-228-N.jpg
        parts = filename.replace('.jpg', '').split('-')
        if len(parts) >= 5:
            return parts[-1]  # Last part is expression (N, A, F, HC, HO)
        return 'N'  # Default to neutral
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Get a sample from the dataset.
        
        Returns:
            image: Tensor of shape (C, H, W)
            trustworthiness: Scalar tensor with normalized trustworthiness
            model_id: String identifier
        """
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        # Convert trustworthiness to tensor
        trustworthiness = torch.tensor(sample['trustworthiness'], dtype=torch.float32)
        
        return image, trustworthiness, sample['model_id']


def load_norming_data(excel_path: Path = None) -> pd.DataFrame:
    """
    Load the CFD norming data from Excel file.
    
    Returns:
        DataFrame with Model and Trustworthy columns (and other attributes)
    """
    if excel_path is None:
        excel_path = config.NORMING_DATA_PATH
    
    # Load the main CFD U.S. Norming Data sheet
    # Header is at row 7, skip the SD subheader at row 8
    df = pd.read_excel(
        excel_path,
        sheet_name='CFD U.S. Norming Data',
        header=7
    )
    
    # Skip the SD row (row index 0 after header)
    df = df.iloc[1:]
    
    # Keep only rows with valid Model IDs
    df = df.dropna(subset=['Model'])
    
    # Select relevant columns
    columns_to_keep = [
        'Model', 'EthnicitySelf', 'GenderSelf', 'Trustworthy',
        'Attractive', 'Dominant', 'Threatening', 'Warm', 'Competent'
    ]
    # Only keep columns that exist
    columns_to_keep = [c for c in columns_to_keep if c in df.columns]
    df = df[columns_to_keep]
    
    # Convert trustworthiness to float
    df['Trustworthy'] = pd.to_numeric(df['Trustworthy'], errors='coerce')
    
    # Drop any rows with missing trustworthiness
    df = df.dropna(subset=['Trustworthy'])
    
    print(f"Loaded norming data for {len(df)} models")
    print(f"Trustworthiness range: {df['Trustworthy'].min():.2f} - {df['Trustworthy'].max():.2f}")
    
    return df


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    Get image transforms for training or evaluation.
    
    Args:
        train: If True, include data augmentation
        
    Returns:
        Composed transforms
    """
    if train:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD)
        ])


def create_data_loaders(
    include_expressions: bool = True,
    batch_size: int = None,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, CFDDataset]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        include_expressions: Include emotional expressions or neutral only
        batch_size: Batch size (defaults to config.BATCH_SIZE)
        num_workers: Number of workers for data loading (0 for Mac compatibility)
        
    Returns:
        train_loader, val_loader, test_loader, full_dataset
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    
    # Load norming data
    norming_df = load_norming_data()
    
    # Create full dataset with training transforms
    train_transform = get_transforms(train=True)
    test_transform = get_transforms(train=False)
    
    # First, split models into train/test (not images, to prevent data leakage)
    unique_models = norming_df['Model'].unique()
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(unique_models)
    
    test_size = int(len(unique_models) * config.TEST_SPLIT)
    val_size = int(len(unique_models) * config.VAL_SPLIT)
    
    test_models = set(unique_models[:test_size])
    val_models = set(unique_models[test_size:test_size + val_size])
    train_models = set(unique_models[test_size + val_size:])
    
    # Create separate DataFrames
    train_df = norming_df[norming_df['Model'].isin(train_models)]
    val_df = norming_df[norming_df['Model'].isin(val_models)]
    test_df = norming_df[norming_df['Model'].isin(test_models)]
    
    print(f"\nData split:")
    print(f"  Training models: {len(train_models)}")
    print(f"  Validation models: {len(val_models)}")
    print(f"  Test models: {len(test_models)}")
    
    # Create datasets
    train_dataset = CFDDataset(train_df, config.IMAGES_DIR, train_transform, include_expressions)
    val_dataset = CFDDataset(val_df, config.IMAGES_DIR, test_transform, include_expressions)
    test_dataset = CFDDataset(test_df, config.IMAGES_DIR, test_transform, include_expressions)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    # Also create a full dataset for analysis
    full_dataset = CFDDataset(norming_df, config.IMAGES_DIR, test_transform, include_expressions)
    
    return train_loader, val_loader, test_loader, full_dataset


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    """
    Denormalize an image tensor for visualization.
    
    Args:
        image_tensor: Tensor of shape (C, H, W) or (B, C, H, W)
        
    Returns:
        NumPy array suitable for matplotlib display
    """
    mean = torch.tensor(config.NORMALIZE_MEAN).view(-1, 1, 1)
    std = torch.tensor(config.NORMALIZE_STD).view(-1, 1, 1)
    
    if image_tensor.dim() == 4:
        # Batch of images
        mean = mean.unsqueeze(0)
        std = std.unsqueeze(0)
    
    image = image_tensor.cpu() * std + mean
    image = torch.clamp(image, 0, 1)
    
    if image.dim() == 4:
        # Convert (B, C, H, W) -> (B, H, W, C)
        image = image.permute(0, 2, 3, 1).numpy()
    else:
        # Convert (C, H, W) -> (H, W, C)
        image = image.permute(1, 2, 0).numpy()
    
    return image


def denormalize_trustworthiness(normalized_value: float) -> float:
    """Convert normalized [0, 1] trustworthiness back to original scale."""
    return normalized_value * (config.TRUST_MAX - config.TRUST_MIN) + config.TRUST_MIN


if __name__ == "__main__":
    # Test the data loading
    print("Testing data loading...")
    
    # Load norming data
    df = load_norming_data()
    print(f"\nSample data:")
    print(df[['Model', 'Trustworthy']].head(10))
    
    # Create data loaders
    train_loader, val_loader, test_loader, full_dataset = create_data_loaders(
        include_expressions=True
    )
    
    # Test a batch
    images, trusts, model_ids = next(iter(train_loader))
    print(f"\nBatch test:")
    print(f"  Images shape: {images.shape}")
    print(f"  Trustworthiness shape: {trusts.shape}")
    print(f"  Sample model IDs: {model_ids[:5]}")
