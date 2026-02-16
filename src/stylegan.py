"""
StyleGAN2 Implementation for Synthetic Face Generation

StyleGAN2 (Style-based Generative Adversarial Network v2) is a state-of-the-art
GAN architecture for generating high-quality images. It was developed by NVIDIA
and is particularly good at generating realistic face images.

NOTE: Full StyleGAN2 training requires:
- Significant GPU memory (8GB+ recommended)
- Long training times (days to weeks)
- Large datasets (CFD is relatively small)

This module provides:
1. A simplified StyleGAN2 architecture for educational purposes
2. Functions to use pre-trained StyleGAN2 models
3. Options for Google Colab execution

For the assignment, you can:
- Use this simplified implementation to understand the architecture
- Use pre-trained StyleGAN2 models from NVIDIA
- Generate synthetic faces using the pre-trained model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple
from pathlib import Path

from . import config


# =============================================================================
# Building Blocks
# =============================================================================

class MappingNetwork(nn.Module):
    """
    Maps latent code z to intermediate latent code w.
    
    This is a key innovation in StyleGAN - the mapping network helps
    disentangle the latent space, making different aspects of the
    generated image (like age, pose, expression) more independent.
    
    Architecture: 8 fully connected layers
    """
    
    def __init__(
        self,
        latent_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 8
    ):
        super(MappingNetwork, self).__init__()
        
        layers = []
        for i in range(num_layers):
            in_dim = latent_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Map z to w."""
        return self.network(z)


class AdaIN(nn.Module):
    """
    Adaptive Instance Normalization (AdaIN).
    
    This is how style is injected into the generator. The style vector
    is used to compute scaling (gamma) and bias (beta) parameters that
    modulate the normalized feature maps.
    
    This allows different styles to control different aspects of generation.
    """
    
    def __init__(self, channels: int, style_dim: int):
        super(AdaIN, self).__init__()
        
        self.norm = nn.InstanceNorm2d(channels)
        self.style_scale = nn.Linear(style_dim, channels)
        self.style_bias = nn.Linear(style_dim, channels)
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Apply adaptive instance normalization."""
        # Normalize
        x = self.norm(x)
        
        # Get style parameters
        gamma = self.style_scale(w).unsqueeze(-1).unsqueeze(-1)
        beta = self.style_bias(w).unsqueeze(-1).unsqueeze(-1)
        
        # Modulate
        return gamma * x + beta


class ModulatedConv2d(nn.Module):
    """
    Modulated Convolution (StyleGAN2 improvement over AdaIN).
    
    Instead of using AdaIN, StyleGAN2 modulates the convolution weights
    directly using the style vector. This helps avoid artifacts like
    "water droplets" that appeared in StyleGAN1.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        style_dim: int,
        kernel_size: int = 3,
        demodulate: bool = True
    ):
        super(ModulatedConv2d, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.demodulate = demodulate
        self.padding = kernel_size // 2
        
        # Convolution weight
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )
        
        # Style modulation
        self.modulation = nn.Linear(style_dim, in_channels)
        
        # Initialize
        nn.init.normal_(self.weight)
        nn.init.ones_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Apply style-modulated convolution."""
        batch, in_ch, h, width = x.shape
        
        # Get style modulation
        style = self.modulation(w)  # (B, in_channels)
        
        # Modulate weights
        weight = self.weight.unsqueeze(0)  # (1, out, in, k, k)
        weight = weight * style.view(batch, 1, in_ch, 1, 1)
        
        # Demodulate (normalize to remove style magnitude)
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(batch, self.out_channels, 1, 1, 1)
        
        # Reshape for group convolution
        weight = weight.view(
            batch * self.out_channels, in_ch, self.kernel_size, self.kernel_size
        )
        x = x.view(1, batch * in_ch, h, width)
        
        # Convolution
        out = F.conv2d(x, weight, padding=self.padding, groups=batch)
        out = out.view(batch, self.out_channels, h, width)
        
        return out


class ToRGB(nn.Module):
    """Convert feature maps to RGB image."""
    
    def __init__(self, in_channels: int, style_dim: int):
        super(ToRGB, self).__init__()
        
        self.conv = ModulatedConv2d(in_channels, 3, style_dim, kernel_size=1)
        self.bias = nn.Parameter(torch.zeros(1, 3, 1, 1))
    
    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return self.conv(x, w) + self.bias


class SynthesisBlock(nn.Module):
    """
    A synthesis block in the StyleGAN2 generator.
    
    Each block:
    1. Upsamples the feature maps (doubles resolution)
    2. Applies two style-modulated convolutions
    3. Injects noise after each convolution
    4. Optionally outputs to RGB
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        style_dim: int,
        upsample: bool = True
    ):
        super(SynthesisBlock, self).__init__()
        
        self.upsample = upsample
        
        # Convolutions
        self.conv1 = ModulatedConv2d(in_channels, out_channels, style_dim)
        self.conv2 = ModulatedConv2d(out_channels, out_channels, style_dim)
        
        # Noise injection
        self.noise_weight1 = nn.Parameter(torch.zeros(1))
        self.noise_weight2 = nn.Parameter(torch.zeros(1))
        
        # Bias and activation
        self.bias1 = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.bias2 = nn.Parameter(torch.zeros(1, out_channels, 1, 1))
        self.activation = nn.LeakyReLU(0.2)
        
        # To RGB
        self.to_rgb = ToRGB(out_channels, style_dim)
    
    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        noise: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through synthesis block.
        
        Returns:
            Tuple of (feature maps, RGB output)
        """
        # Upsample
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        
        # First convolution
        x = self.conv1(x, w)
        if noise is not None:
            x = x + self.noise_weight1 * noise[0]
        x = self.activation(x + self.bias1)
        
        # Second convolution
        x = self.conv2(x, w)
        if noise is not None:
            x = x + self.noise_weight2 * noise[1]
        x = self.activation(x + self.bias2)
        
        # To RGB
        rgb = self.to_rgb(x, w)
        
        return x, rgb


# =============================================================================
# Full Generator
# =============================================================================

class StyleGAN2Generator(nn.Module):
    """
    Simplified StyleGAN2 Generator.
    
    This is a simplified version for educational purposes. The full
    StyleGAN2 has additional features like path length regularization
    and mixing regularization.
    
    Architecture:
    - Mapping network: z -> w
    - Synthesis network: w -> image
      - Starts from 4x4 learned constant
      - Progressive upsampling to target resolution
      - Style injection at each resolution
    """
    
    def __init__(
        self,
        latent_dim: int = 512,
        style_dim: int = 512,
        target_resolution: int = 128,
        base_channels: int = 512
    ):
        super(StyleGAN2Generator, self).__init__()
        
        self.latent_dim = latent_dim
        self.style_dim = style_dim
        self.target_resolution = target_resolution
        
        # Mapping network
        self.mapping = MappingNetwork(latent_dim, style_dim)
        
        # Starting constant (4x4)
        self.constant = nn.Parameter(torch.randn(1, base_channels, 4, 4))
        
        # Calculate number of blocks needed
        # 4 -> 8 -> 16 -> 32 -> 64 -> 128
        num_blocks = int(np.log2(target_resolution)) - 2
        
        # Channel progression (decrease as resolution increases)
        channels = [base_channels] + [
            max(base_channels // (2 ** i), 32)
            for i in range(num_blocks)
        ]
        
        # Synthesis blocks
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(
                SynthesisBlock(
                    channels[i],
                    channels[i + 1],
                    style_dim,
                    upsample=True
                )
            )
        
        self.num_blocks = num_blocks
    
    def forward(
        self,
        z: torch.Tensor,
        truncation: float = 1.0,
        truncation_mean: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate images from latent codes.
        
        Args:
            z: Latent codes of shape (B, latent_dim)
            truncation: Truncation trick parameter (0-1, lower = more similar to average)
            truncation_mean: Mean style vector for truncation
            
        Returns:
            Generated images of shape (B, 3, H, W)
        """
        # Map z to w
        w = self.mapping(z)
        
        # Truncation trick (improves quality at cost of diversity)
        if truncation < 1.0 and truncation_mean is not None:
            w = truncation_mean + truncation * (w - truncation_mean)
        
        # Start from constant
        batch_size = z.shape[0]
        x = self.constant.repeat(batch_size, 1, 1, 1)
        
        # Progressive synthesis
        rgb = None
        for block in self.blocks:
            x, block_rgb = block(x, w)
            
            # Accumulate RGB
            if rgb is None:
                rgb = block_rgb
            else:
                rgb = F.interpolate(rgb, scale_factor=2, mode='bilinear', align_corners=False)
                rgb = rgb + block_rgb
        
        # Final output (tanh to [-1, 1])
        return torch.tanh(rgb)
    
    def generate_truncation_mean(self, num_samples: int = 10000) -> torch.Tensor:
        """Compute mean style vector for truncation trick."""
        with torch.no_grad():
            z = torch.randn(num_samples, self.latent_dim, device=config.DEVICE)
            w = self.mapping(z)
            return w.mean(dim=0, keepdim=True)


# =============================================================================
# Discriminator
# =============================================================================

class Discriminator(nn.Module):
    """
    StyleGAN2 Discriminator.
    
    A standard discriminator that classifies images as real or fake.
    Uses residual connections and progressive downsampling.
    """
    
    def __init__(self, resolution: int = 128, base_channels: int = 32):
        super(Discriminator, self).__init__()
        
        num_blocks = int(np.log2(resolution)) - 2
        
        channels = [base_channels * (2 ** i) for i in range(num_blocks + 1)]
        channels = [min(c, 512) for c in channels]
        
        # From RGB
        self.from_rgb = nn.Conv2d(3, channels[0], 1)
        
        # Downsampling blocks
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(nn.Sequential(
                nn.Conv2d(channels[i], channels[i], 3, padding=1),
                nn.LeakyReLU(0.2),
                nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1),
                nn.LeakyReLU(0.2)
            ))
        
        # Final layers
        self.final = nn.Sequential(
            nn.Conv2d(channels[-1], channels[-1], 3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(channels[-1] * 4 * 4, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.from_rgb(x)
        
        for block in self.blocks:
            x = block(x)
        
        return self.final(x)


# =============================================================================
# Training (Optional - GPU recommended)
# =============================================================================

class StyleGAN2Trainer:
    """
    Trainer for StyleGAN2.
    
    WARNING: Full training requires significant GPU resources.
    For the assignment, consider using pre-trained models instead.
    """
    
    def __init__(
        self,
        generator: StyleGAN2Generator,
        discriminator: Discriminator,
        device: torch.device = None,
        learning_rate: float = 0.002
    ):
        self.device = device or config.DEVICE
        self.generator = generator.to(self.device)
        self.discriminator = discriminator.to(self.device)
        
        self.g_optimizer = torch.optim.Adam(
            generator.parameters(), lr=learning_rate, betas=(0.0, 0.99)
        )
        self.d_optimizer = torch.optim.Adam(
            discriminator.parameters(), lr=learning_rate, betas=(0.0, 0.99)
        )
    
    def train_step(self, real_images: torch.Tensor) -> dict:
        """Single training step."""
        batch_size = real_images.shape[0]
        real_images = real_images.to(self.device)
        
        # Train Discriminator
        self.d_optimizer.zero_grad()
        
        # Real images
        real_pred = self.discriminator(real_images)
        
        # Fake images
        z = torch.randn(batch_size, self.generator.latent_dim, device=self.device)
        fake_images = self.generator(z)
        fake_pred = self.discriminator(fake_images.detach())
        
        # Discriminator loss (non-saturating GAN loss)
        d_loss = F.softplus(-real_pred).mean() + F.softplus(fake_pred).mean()
        d_loss.backward()
        self.d_optimizer.step()
        
        # Train Generator
        self.g_optimizer.zero_grad()
        
        fake_pred = self.discriminator(fake_images)
        g_loss = F.softplus(-fake_pred).mean()
        g_loss.backward()
        self.g_optimizer.step()
        
        return {'d_loss': d_loss.item(), 'g_loss': g_loss.item()}


# =============================================================================
# Pre-trained Model Loading (Recommended Approach)
# =============================================================================

def load_pretrained_stylegan2(model_url: str = None) -> nn.Module:
    """
    Load a pre-trained StyleGAN2 model.
    
    For the assignment, you can use NVIDIA's pre-trained models
    available at: https://github.com/NVlabs/stylegan2-ada-pytorch
    
    Example pre-trained models:
    - FFHQ 256x256
    - FFHQ 1024x1024
    
    Args:
        model_url: URL or path to pre-trained model
        
    Returns:
        Pre-trained generator
    """
    print("=" * 60)
    print("NOTE: For pre-trained StyleGAN2 models, use NVIDIA's official")
    print("implementation at: https://github.com/NVlabs/stylegan2-ada-pytorch")
    print()
    print("To use in Google Colab:")
    print("1. !git clone https://github.com/NVlabs/stylegan2-ada-pytorch")
    print("2. !pip install click requests tqdm pyspng ninja imageio-ffmpeg==0.4.3")
    print("3. Download pre-trained model (e.g., ffhq256.pkl)")
    print("4. Use generate.py to create images")
    print("=" * 60)
    
    # Return our simplified model for testing
    return StyleGAN2Generator()


def generate_synthetic_faces(
    generator: StyleGAN2Generator,
    num_images: int = 10,
    truncation: float = 0.7,
    save_dir: Path = None
) -> torch.Tensor:
    """
    Generate synthetic face images.
    
    Args:
        generator: StyleGAN2 generator
        num_images: Number of images to generate
        truncation: Truncation parameter (0.5-1.0 recommended)
        save_dir: Directory to save generated images
        
    Returns:
        Generated images tensor
    """
    generator.eval()
    generator.to(config.DEVICE)
    
    # Compute truncation mean
    truncation_mean = generator.generate_truncation_mean()
    
    # Generate images
    with torch.no_grad():
        z = torch.randn(num_images, generator.latent_dim, device=config.DEVICE)
        images = generator(z, truncation=truncation, truncation_mean=truncation_mean)
    
    # Convert to [0, 1] range
    images = (images + 1) / 2
    
    # Save if directory provided
    if save_dir:
        from torchvision.utils import save_image
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(num_images):
            save_image(images[i], save_dir / f"synthetic_face_{i:04d}.png")
        
        print(f"Saved {num_images} synthetic faces to {save_dir}")
    
    return images


# =============================================================================
# Google Colab Instructions
# =============================================================================

COLAB_INSTRUCTIONS = """
# ============================================================
# StyleGAN2 on Google Colab (GPU recommended)
# ============================================================

# 1. Check GPU availability
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# 2. Clone NVIDIA's official repository
!git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git
%cd stylegan2-ada-pytorch

# 3. Install dependencies
!pip install click requests tqdm pyspng ninja imageio-ffmpeg==0.4.3

# 4. Download pre-trained model (FFHQ)
!wget https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl

# 5. Generate random faces
!python generate.py --outdir=out --trunc=0.7 --seeds=0-9 --network=ffhq.pkl

# 6. For trustworthiness-maximizing generation (advanced):
# This requires training a model to predict trustworthiness from latent codes
# and using gradient descent to find latents that maximize trustworthiness.
"""


def print_colab_instructions():
    """Print instructions for running StyleGAN2 on Google Colab."""
    print(COLAB_INSTRUCTIONS)


if __name__ == "__main__":
    print("StyleGAN2 Module")
    print("=" * 60)
    
    # Test generator creation
    print("\nCreating simplified StyleGAN2 generator...")
    generator = StyleGAN2Generator(
        latent_dim=512,
        target_resolution=128
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in generator.parameters())
    print(f"Generator parameters: {num_params:,}")
    
    # Test forward pass (CPU only for testing)
    print("\nTesting forward pass...")
    z = torch.randn(2, 512)
    with torch.no_grad():
        images = generator(z)
    print(f"Input z shape: {z.shape}")
    print(f"Output image shape: {images.shape}")
    print(f"Output range: [{images.min().item():.2f}, {images.max().item():.2f}]")
    
    print("\n" + "=" * 60)
    print_colab_instructions()
