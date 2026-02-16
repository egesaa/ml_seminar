"""
CFD Trustworthiness Prediction - Source Package

Modules:
- config: Configuration settings and paths
- data_loader: Data loading and preprocessing
- basic_nn: Basic CNN implementation
- resnet_model: ResNet18 transfer learning
- saliency: Saliency map generation
- stylegan: StyleGAN2 for synthetic faces
"""

from . import config
from . import data_loader
from . import basic_nn
from . import resnet_model
from . import saliency
from . import stylegan

__version__ = "1.0.0"
__author__ = "ML Seminar Project"
