"""
Saliency Map Implementation for Neural Network Interpretability

Saliency maps visualize which parts of an input image are most important
for the model's prediction. This helps understand what facial features
the model associates with trustworthiness.

Implemented Methods:
1. Vanilla Gradient: Basic gradient of output w.r.t. input
2. SmoothGrad: Averaged gradients with noise for cleaner maps
3. Integrated Gradients: Path integral from baseline to input
4. Grad-CAM: Class activation mapping using conv layer gradients

References:
- Simonyan et al. (2014): "Deep Inside Convolutional Networks"
- Smilkov et al. (2017): "SmoothGrad"
- Sundararajan et al. (2017): "Axiomatic Attribution for Deep Networks"
- Selvaraju et al. (2017): "Grad-CAM"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Union
from pathlib import Path

from . import config
from .data_loader import denormalize_image


class VanillaGradient:
    """
    Vanilla Gradient Saliency Map.
    
    Computes the gradient of the output with respect to the input image.
    Pixels with high gradient magnitude are important for the prediction.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize with a trained model.
        
        Args:
            model: Trained PyTorch model
        """
        self.model = model
        self.model.eval()
    
    def generate(self, image: torch.Tensor) -> np.ndarray:
        """
        Generate a saliency map for the given image.
        
        Args:
            image: Input tensor of shape (1, C, H, W) or (C, H, W)
            
        Returns:
            Saliency map as numpy array (H, W)
        """
        # Ensure batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Move to device and enable gradients
        image = image.to(config.DEVICE)
        image.requires_grad_(True)
        
        # Forward pass
        output = self.model(image)
        
        # Backward pass - compute gradient of output w.r.t. input
        output.backward()
        
        # Get gradient and take absolute value
        gradient = image.grad.data.cpu()
        
        # Convert to saliency: take max across channels
        saliency = gradient.abs().squeeze(0).max(dim=0)[0]
        
        return saliency.numpy()


class SmoothGrad:
    """
    SmoothGrad Saliency Map.
    
    Averages gradients computed with noisy versions of the input.
    This reduces noise in the saliency map and highlights more
    consistent features.
    """
    
    def __init__(
        self,
        model: nn.Module,
        noise_level: float = 0.15,
        num_samples: int = 25
    ):
        """
        Initialize SmoothGrad.
        
        Args:
            model: Trained PyTorch model
            noise_level: Standard deviation of Gaussian noise (as fraction of input range)
            num_samples: Number of noisy samples to average
        """
        self.model = model
        self.model.eval()
        self.noise_level = noise_level
        self.num_samples = num_samples
        self.vanilla_grad = VanillaGradient(model)
    
    def generate(self, image: torch.Tensor) -> np.ndarray:
        """
        Generate a smoothed saliency map.
        
        Args:
            image: Input tensor of shape (1, C, H, W) or (C, H, W)
            
        Returns:
            Smoothed saliency map as numpy array (H, W)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Compute the noise standard deviation
        stdev = self.noise_level * (image.max() - image.min())
        
        # Accumulate gradients
        total_saliency = None
        
        for _ in range(self.num_samples):
            # Add Gaussian noise
            noise = torch.randn_like(image) * stdev
            noisy_image = image + noise
            
            # Enable gradients
            noisy_image = noisy_image.to(config.DEVICE)
            noisy_image.requires_grad_(True)
            
            # Forward and backward
            output = self.model(noisy_image)
            output.backward()
            
            # Accumulate gradient
            gradient = noisy_image.grad.data.cpu().abs().squeeze(0).max(dim=0)[0]
            
            if total_saliency is None:
                total_saliency = gradient
            else:
                total_saliency += gradient
        
        # Average
        saliency = total_saliency / self.num_samples
        
        return saliency.numpy()


class IntegratedGradients:
    """
    Integrated Gradients Saliency Map.
    
    Computes attribution by integrating gradients along a path from
    a baseline (e.g., black image) to the input. This method satisfies
    important axioms like sensitivity and implementation invariance.
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_steps: int = 50,
        baseline: str = 'black'
    ):
        """
        Initialize Integrated Gradients.
        
        Args:
            model: Trained PyTorch model
            num_steps: Number of steps for the integral approximation
            baseline: Type of baseline ('black', 'white', 'mean')
        """
        self.model = model
        self.model.eval()
        self.num_steps = num_steps
        self.baseline_type = baseline
    
    def _get_baseline(self, image: torch.Tensor) -> torch.Tensor:
        """Get the baseline image."""
        if self.baseline_type == 'black':
            return torch.zeros_like(image)
        elif self.baseline_type == 'white':
            return torch.ones_like(image)
        elif self.baseline_type == 'mean':
            return torch.ones_like(image) * image.mean()
        else:
            return torch.zeros_like(image)
    
    def generate(self, image: torch.Tensor) -> np.ndarray:
        """
        Generate an Integrated Gradients saliency map.
        
        Args:
            image: Input tensor of shape (1, C, H, W) or (C, H, W)
            
        Returns:
            Attribution map as numpy array (H, W)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        baseline = self._get_baseline(image)
        
        # Generate interpolated inputs
        alphas = torch.linspace(0, 1, self.num_steps + 1)
        
        # Accumulate gradients
        total_gradient = torch.zeros_like(image)
        
        for alpha in alphas[:-1]:  # Exclude the last point for Riemann sum
            # Interpolate between baseline and input
            interpolated = baseline + alpha * (image - baseline)
            interpolated = interpolated.to(config.DEVICE)
            interpolated.requires_grad_(True)
            
            # Forward and backward
            output = self.model(interpolated)
            output.backward()
            
            # Accumulate gradient
            total_gradient += interpolated.grad.data.cpu()
        
        # Average gradient and multiply by (input - baseline)
        avg_gradient = total_gradient / self.num_steps
        integrated_gradient = (image - baseline).cpu() * avg_gradient
        
        # Convert to saliency
        saliency = integrated_gradient.abs().squeeze(0).max(dim=0)[0]
        
        return saliency.numpy()


class GradCAM:
    """
    Grad-CAM (Gradient-weighted Class Activation Mapping).
    
    Uses gradients flowing into the last convolutional layer to
    produce a coarse localization map highlighting important regions.
    
    Note: This is adapted for regression (no class selection needed).
    """
    
    def __init__(self, model: nn.Module, target_layer: str = None):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Trained PyTorch model
            target_layer: Name of the target convolutional layer
                         (defaults to the last conv layer)
        """
        self.model = model
        self.model.eval()
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self._register_hooks(target_layer)
    
    def _register_hooks(self, target_layer: str):
        """Register forward and backward hooks on the target layer."""
        
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # Find the target layer
        if target_layer is None:
            # Find the last conv layer
            target_module = None
            for name, module in self.model.named_modules():
                if isinstance(module, nn.Conv2d):
                    target_module = module
                    target_layer = name
            
            if target_module is None:
                raise ValueError("No Conv2d layer found in model")
        else:
            # Get the specified layer
            target_module = dict(self.model.named_modules())[target_layer]
        
        print(f"Grad-CAM target layer: {target_layer}")
        
        # Register hooks
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)
    
    def generate(self, image: torch.Tensor) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap.
        
        Args:
            image: Input tensor of shape (1, C, H, W) or (C, H, W)
            
        Returns:
            Grad-CAM heatmap as numpy array (H, W), same size as input
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        # Forward pass
        image = image.to(config.DEVICE)
        output = self.model(image)
        
        # Backward pass
        self.model.zero_grad()
        output.backward()
        
        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # ReLU (only positive contributions)
        cam = F.relu(cam)
        
        # Resize to input size
        cam = F.interpolate(
            cam,
            size=image.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def visualize_saliency(
    image: torch.Tensor,
    saliency: np.ndarray,
    title: str = "Saliency Map",
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Visualize a saliency map overlaid on the original image.
    
    Args:
        image: Original image tensor (C, H, W) or (1, C, H, W)
        saliency: Saliency map (H, W)
        title: Plot title
        save_path: Path to save the figure
        show: Whether to display the figure
    """
    # Denormalize image for display
    if image.dim() == 4:
        image = image.squeeze(0)
    img_display = denormalize_image(image)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(img_display)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Saliency map
    axes[1].imshow(saliency, cmap='hot')
    axes[1].set_title("Saliency Map")
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(img_display)
    axes[2].imshow(saliency, cmap='hot', alpha=0.5)
    axes[2].set_title("Overlay")
    axes[2].axis('off')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved saliency visualization to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def generate_saliency_report(
    model: nn.Module,
    dataset,
    num_samples: int = 10,
    output_dir: Path = None,
    method: str = 'smoothgrad'
) -> None:
    """
    Generate saliency maps for multiple samples and save as a report.
    
    Args:
        model: Trained model
        dataset: CFD dataset
        num_samples: Number of samples to visualize
        output_dir: Directory to save visualizations
        method: Saliency method ('vanilla', 'smoothgrad', 'integrated', 'gradcam')
    """
    if output_dir is None:
        output_dir = config.SALIENCY_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Select saliency method
    if method == 'vanilla':
        saliency_method = VanillaGradient(model)
    elif method == 'smoothgrad':
        saliency_method = SmoothGrad(
            model,
            noise_level=config.SALIENCY_CONFIG['smooth_factor'],
            num_samples=config.SALIENCY_CONFIG['smooth_samples']
        )
    elif method == 'integrated':
        saliency_method = IntegratedGradients(model)
    elif method == 'gradcam':
        saliency_method = GradCAM(model)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"\nGenerating {method} saliency maps for {num_samples} samples...")
    
    # Sample indices (spread across dataset for diversity)
    indices = np.linspace(0, len(dataset) - 1, num_samples, dtype=int)
    
    for i, idx in enumerate(indices):
        image, trust, model_id = dataset[idx]
        
        # Generate saliency
        saliency = saliency_method.generate(image)
        
        # Get prediction
        model.eval()
        with torch.no_grad():
            image_batch = image.unsqueeze(0).to(config.DEVICE)
            prediction = model(image_batch).item()
        
        # Create title with prediction info
        from .data_loader import denormalize_trustworthiness
        actual = denormalize_trustworthiness(trust.item())
        predicted = denormalize_trustworthiness(prediction)
        title = f"{model_id} | Actual: {actual:.2f} | Predicted: {predicted:.2f}"
        
        # Save visualization
        save_path = output_dir / f"saliency_{method}_{model_id}.png"
        visualize_saliency(image, saliency, title, save_path, show=False)
    
    print(f"Saved {num_samples} saliency maps to {output_dir}")


def compare_saliency_methods(
    model: nn.Module,
    image: torch.Tensor,
    model_id: str,
    save_path: Optional[Path] = None,
    show: bool = True
) -> None:
    """
    Compare different saliency methods side by side.
    
    Args:
        model: Trained model
        image: Input image tensor
        model_id: Model identifier
        save_path: Path to save the figure
        show: Whether to display
    """
    methods = {
        'Vanilla Gradient': VanillaGradient(model),
        'SmoothGrad': SmoothGrad(model),
        'Integrated Gradients': IntegratedGradients(model),
    }
    
    # Try to add Grad-CAM if possible
    try:
        methods['Grad-CAM'] = GradCAM(model)
    except:
        print("Grad-CAM not available for this model architecture")
    
    # Generate saliency maps
    saliency_maps = {}
    for name, method in methods.items():
        saliency_maps[name] = method.generate(image)
    
    # Visualize
    num_methods = len(saliency_maps) + 1  # +1 for original image
    fig, axes = plt.subplots(1, num_methods, figsize=(5 * num_methods, 5))
    
    # Original image
    img_display = denormalize_image(image)
    axes[0].imshow(img_display)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    # Saliency maps
    for i, (name, saliency) in enumerate(saliency_maps.items(), 1):
        axes[i].imshow(img_display)
        axes[i].imshow(saliency, cmap='hot', alpha=0.5)
        axes[i].set_title(name)
        axes[i].axis('off')
    
    plt.suptitle(f"Saliency Comparison: {model_id}", fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    print("Saliency map module loaded.")
    print("Use generate_saliency_report() with a trained model to create visualizations.")
