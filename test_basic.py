#!/usr/bin/env python3
"""
Quick test script to verify basic functionality works.
"""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_imports():
    """Test that all core imports work."""
    print("🧪 Testing imports...")
    
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
        
        import pytorch_lightning as pl
        print(f"✅ PyTorch Lightning {pl.__version__}")
        
        import timm
        print(f"✅ TIMM {timm.__version__}")
        
        import albumentations as A
        print(f"✅ Albumentations {A.__version__}")
        
        import cv2
        print(f"✅ OpenCV {cv2.__version__}")
        
        import pandas as pd
        print(f"✅ Pandas {pd.__version__}")
        
        import numpy as np
        print(f"✅ NumPy {np.__version__}")
        
        import matplotlib
        print(f"✅ Matplotlib {matplotlib.__version__}")
        
        import sklearn
        print(f"✅ Scikit-learn {sklearn.__version__}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def test_project_imports():
    """Test project-specific imports."""
    print("\n🧪 Testing project imports...")
    
    try:
        from src.data.drawings_loader import DrawingsDataLoader
        print("✅ DrawingsDataLoader")
        
        from src.models.baseline_models import DrawingsClassifier
        print("✅ DrawingsClassifier")
        
        from src.utils.reproducibility import set_seed
        print("✅ Reproducibility utils")
        
        from src.training.lightning_module import ParkinsonsLightningModule
        print("✅ Lightning module")
        
        return True
        
    except ImportError as e:
        print(f"❌ Project import error: {e}")
        return False

def test_data_structure():
    """Test that data structure exists."""
    print("\n🧪 Testing data structure...")
    
    expected_paths = [
        "drawings/spiral/training/healthy",
        "drawings/spiral/training/parkinson",
        "drawings/spiral/testing/healthy", 
        "drawings/spiral/testing/parkinson",
        "drawings/wave/training/healthy",
        "drawings/wave/training/parkinson",
        "drawings/wave/testing/healthy",
        "drawings/wave/testing/parkinson"
    ]
    
    all_exist = True
    for path_str in expected_paths:
        path = Path(path_str)
        if path.exists():
            count = len(list(path.glob("*.png")))
            print(f"✅ {path_str} ({count} files)")
        else:
            print(f"❌ Missing: {path_str}")
            all_exist = False
    
    return all_exist

def test_basic_model_creation():
    """Test basic model creation."""
    print("\n🧪 Testing model creation...")
    
    try:
        from src.models.baseline_models import DrawingsClassifier
        
        # Create a simple model
        model = DrawingsClassifier(
            model_name='efficientnet_b0',  # Use smaller model for testing
            num_classes=1,
            dropout=0.3
        )
        
        print(f"✅ Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Test forward pass
        import torch
        dummy_input = torch.randn(2, 3, 224, 224)  # Batch of 2 images
        output = model(dummy_input)
        print(f"✅ Forward pass successful: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation error: {e}")
        return False

def test_data_loading():
    """Test basic data loading."""
    print("\n🧪 Testing data loading...")
    
    try:
        from src.data.drawings_loader import DrawingsDataLoader
        
        # Test if we can create data loader
        data_loader = DrawingsDataLoader(
            data_root=Path("drawings"),
            seed=42
        )
        
        print("✅ Data loader created")
        
        # Test creating dataframe
        df = data_loader.create_dataframe()
        print(f"✅ DataFrame created with {len(df)} samples")
        
        if len(df) > 0:
            print(f"✅ Sample data: {df.head()}")
            return True
        else:
            print("⚠️ No data found - check data paths")
            return False
            
    except Exception as e:
        print(f"❌ Data loading error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("🚀 Running Basic Functionality Tests")
    print("=" * 50)
    
    tests = [
        ("Core Imports", test_imports),
        ("Project Imports", test_project_imports), 
        ("Data Structure", test_data_structure),
        ("Model Creation", test_basic_model_creation),
        ("Data Loading", test_data_loading)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print(f"\n{'='*50}")
    print("📊 TEST SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("🎉 All basic functionality tests PASSED!")
        print("   The pipeline is ready for training.")
    else:
        print("⚠️  Some tests failed. Check the errors above.")
        print("   Common fixes:")
        print("   - Ensure data is in the correct directory structure")
        print("   - Install missing dependencies")
        print("   - Check file permissions")
    
    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)