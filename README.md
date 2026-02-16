# CFD Trustworthiness Prediction

A Machine Learning project for predicting trustworthiness ratings from face images using the Chicago Face Database (CFD).

## Project Overview

This project implements several neural network approaches to predict perceived trustworthiness from face images:

1. **Basic CNN**: A simple convolutional neural network built from scratch
2. **ResNet18**: A pre-trained model fine-tuned for trustworthiness prediction
3. **Saliency Maps**: Visualization of which facial features influence predictions
4. **StyleGAN2**: Generation of synthetic face images (optional, GPU required)

## Directory Structure

```
ml_seminar/
├── cfd/                          # CFD dataset (you provide this)
│   └── CFD Version 3.0/
│       ├── Images/CFD/           # Face images
│       └── CFD_3_0_Norming_Data_and_Codebook.xlsx
├── src/
│   ├── __init__.py
│   ├── config.py                 # Configuration settings
│   ├── data_loader.py            # Data loading utilities
│   ├── basic_nn.py               # Basic CNN model
│   ├── resnet_model.py           # ResNet18 model
│   ├── saliency.py               # Saliency map generation
│   └── stylegan.py               # StyleGAN2 implementation
├── outputs/                      # Generated outputs
│   ├── models/                   # Saved model checkpoints
│   └── saliency_maps/            # Generated saliency visualizations
├── paper/                        # Paper/report files
├── main.py                       # Main entry point
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Setup

### 1. Install Dependencies

```bash
# For MacBook (M1/M2/M3)
pip install torch torchvision

# Install other dependencies
pip install -r requirements.txt
```

### 2. Configure Paths

Edit `src/config.py` to match your directory structure:

```python
CFD_ROOT = Path("/path/to/your/cfd/CFD Version 3.0")
```

### 3. Verify Setup

```bash
python -c "from src import config; config.print_config()"
```

## Usage

### Run Full Pipeline

```bash
python main.py --task all
```

### Individual Tasks

```bash
# Analyze the dataset
python main.py --task analyze

# Train basic CNN
python main.py --task train_basic

# Train ResNet18
python main.py --task train_resnet

# Evaluate models
python main.py --task evaluate

# Generate saliency maps
python main.py --task saliency --model resnet
```

## Models

### Basic CNN

A simple 3-layer CNN built from scratch:
- 3 convolutional blocks (32 → 64 → 128 channels)
- Adaptive average pooling
- Fully connected regression head
- Approximately 500K parameters

### ResNet18

Transfer learning with ImageNet pre-trained weights:
- ResNet18 backbone (11M parameters)
- Custom regression head
- Differential learning rates (lower for backbone)
- Fine-tuned on CFD trustworthiness data

## Saliency Maps

Four saliency methods are implemented:

1. **Vanilla Gradient**: Basic gradient of output w.r.t. input
2. **SmoothGrad**: Averaged gradients with noise
3. **Integrated Gradients**: Path integral attribution
4. **Grad-CAM**: Class activation mapping

## Expected Results

- **Basic CNN**: R² ≈ 0.10-0.20 (limited capacity)
- **ResNet18**: R² ≈ 0.25-0.40 (transfer learning advantage)

Note: Trustworthiness prediction is inherently difficult as ratings are subjective and have limited inter-rater reliability.

## StyleGAN2 (Optional)

Full StyleGAN2 training requires GPU. For the assignment:

1. Use the simplified implementation in `stylegan.py` to understand the architecture
2. Use Google Colab with NVIDIA's official implementation for generation
3. See `stylegan.py` for Colab instructions

## Device Support

- **Apple Silicon (M1/M2/M3)**: Uses MPS backend (Metal Performance Shaders)
- **NVIDIA GPU**: Uses CUDA
- **CPU**: Fallback option (slower)

## References

1. Ma, Correll, & Wittenbrink (2015). The Chicago Face Database. Behavior Research Methods.
2. He et al. (2016). Deep Residual Learning for Image Recognition. CVPR.
3. Simonyan et al. (2014). Deep Inside Convolutional Networks.
4. Karras et al. (2020). Analyzing and Improving the Image Quality of StyleGAN. CVPR.

## License

This project is for educational purposes as part of a Machine Learning Seminar.
The CFD dataset has its own terms of use - see https://www.chicagofaces.org/
