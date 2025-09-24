"""
NeuroSketch: Multimodal Deep Learning for Early Parkinson's Detection

A comprehensive pipeline for Parkinson's disease classification using 
brain MRI and hand-drawn spiral/wave patterns.
"""

__version__ = "0.1.0"
__author__ = "Research Team"
__email__ = "research@example.com"

import os
import sys
from pathlib import Path

# Add src to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Set environment variables for reproducibility
os.environ["PYTHONHASHSEED"] = "42"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
