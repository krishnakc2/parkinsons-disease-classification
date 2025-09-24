"""
Reproducibility utilities for consistent results.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Set random seeds for reproducible results.
    
    Args:
        seed: Random seed value
    """
    # Python
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Environment variables
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # PyTorch Lightning
    try:
        import pytorch_lightning as pl
        pl.seed_everything(seed, workers=True)
    except ImportError:
        pass
    
    print(f"✓ Set all random seeds to {seed}")


def make_deterministic():
    """Enable deterministic operations for reproducibility."""
    # PyTorch deterministic operations
    torch.use_deterministic_algorithms(True)
    
    # Disable non-deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print("✓ Enabled deterministic operations")


def get_reproducibility_info():
    """Get information about reproducibility settings."""
    info = {
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'python_hash_seed': os.environ.get('PYTHONHASHSEED', 'Not set'),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG', 'Not set')
    }
    
    return info


if __name__ == "__main__":
    # Test reproducibility setup
    set_seed(42)
    make_deterministic()
    
    info = get_reproducibility_info()
    print("\nReproducibility Settings:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    # Test that random operations are reproducible
    print("\nTesting reproducibility:")
    
    # Test 1: Python random
    set_seed(42)
    rand1 = [random.random() for _ in range(5)]
    set_seed(42)
    rand2 = [random.random() for _ in range(5)]
    print(f"Python random reproducible: {rand1 == rand2}")
    
    # Test 2: NumPy
    set_seed(42)
    np_rand1 = np.random.random(5)
    set_seed(42)
    np_rand2 = np.random.random(5)
    print(f"NumPy random reproducible: {np.allclose(np_rand1, np_rand2)}")
    
    # Test 3: PyTorch
    set_seed(42)
    torch_rand1 = torch.randn(5)
    set_seed(42)
    torch_rand2 = torch.randn(5)
    print(f"PyTorch random reproducible: {torch.allclose(torch_rand1, torch_rand2)}")
    
    print("✓ Reproducibility setup complete!")