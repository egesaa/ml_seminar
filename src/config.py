f"""
Configuration settings for the CFD Trustworthiness Prediction project.
Adjust paths according to your local setup.
"""

import torch
from pathlib import Path

# =============================================================================
# PATH CONFIGURATION
# =============================================================================
# Adjust these paths to match your local directory structure
PROJECT_ROOT = Path(__file__).parent.parent

# Path to your CFD data folder
# Expected structure: CFD_ROOT/CFD Version 3.0/Images/CFD/AF-200/CFD-AF-200-228-N.jpg
CFD_ROOT = PROJECT_ROOT / "cfd" / "CFD Version 3.0"

IMAGES_DIR = CFD_ROOT / "Images" / "CFD"

NORMING_DATA_PATH = CFD_ROOT / "CFD 3.0 Norming Data and Codebook.xlsx"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
SALIENCY_DIR = OUTPUTS_DIR / "saliency_maps"

# =============================================================================
# DEVICE CONFIGURATION
# =============================================================================
def get_device():
    """
    Automatically detect the best available device.
    Priority: MPS (Apple Silicon) > CUDA > CPU
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

DEVICE = get_device()

# =============================================================================
# DATA CONFIGURATION
# =============================================================================
# Image preprocessing
IMAGE_SIZE = 128  # Resize images to 128x128 (balance between detail and speed)
NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet statistics
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Target variable normalization (trustworthiness ranges from ~2.3 to ~4.6)
# We'll normalize to [0, 1] for better training
TRUST_MIN = 2.0  # Slightly below actual min for padding
TRUST_MAX = 5.0  # Slightly above actual max for padding

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================
# General settings
RANDOM_SEED = 42
TEST_SPLIT = 0.2  # 20% for testing
VAL_SPLIT = 0.1   # 10% of training for validation

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS_BASIC = 50   # Basic NN training epochs
NUM_EPOCHS_RESNET = 30  # ResNet training epochs (pretrained needs fewer)
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

# Early stopping
PATIENCE = 10  # Stop if no improvement for 10 epochs

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================
# Basic CNN architecture
BASIC_CNN_CONFIG = {
    'conv_channels': [32, 64, 128],  # Number of filters in each conv layer
    'fc_hidden': 256,                 # Hidden layer size in fully connected part
    'dropout': 0.5                    # Dropout rate
}

# ResNet configuration
RESNET_CONFIG = {
    'pretrained': True,
    'freeze_features': False,  # Fine-tune all layers
    'fc_hidden': 256
}

# =============================================================================
# SALIENCY CONFIGURATION
# =============================================================================
SALIENCY_CONFIG = {
    'num_samples': 10,  # Number of images to generate saliency maps for
    'smooth_factor': 0.15,  # Noise level for SmoothGrad
    'smooth_samples': 25    # Number of samples for SmoothGrad
}

# =============================================================================
# STYLEGAN CONFIGURATION (Optional - requires GPU)
# =============================================================================
STYLEGAN_CONFIG = {
    'latent_dim': 512,
    'num_epochs': 100,
    'sample_interval': 500
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def create_directories():
    """Create necessary output directories."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SALIENCY_DIR.mkdir(parents=True, exist_ok=True)

def print_config():
    """Print current configuration settings."""
    print("=" * 60)
    print("CONFIGURATION SETTINGS")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Basic NN Epochs: {NUM_EPOCHS_BASIC}")
    print(f"ResNet Epochs: {NUM_EPOCHS_RESNET}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Random Seed: {RANDOM_SEED}")
    print("=" * 60)

if __name__ == "__main__":
    print_config()
    print(f"\nExpected paths:")
    print(f"  Images: {IMAGES_DIR}")
    print(f"  Norming data: {NORMING_DATA_PATH}")
