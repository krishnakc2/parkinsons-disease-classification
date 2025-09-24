#!/usr/bin/env python3
"""
Simple training test to verify models can be trained.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# Add project to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_training_simple():
    """Test a simple training loop."""
    print("🧪 Testing simple training...")
    
    try:
        from src.models.baseline_models import DrawingsClassifier
        from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset
        from src.utils.reproducibility import set_seed
        
        # Set seed for reproducibility
        set_seed(42)
        
        # Create model
        model = DrawingsClassifier(
            model_name='efficientnet_b0',
            num_classes=1,
            dropout=0.3
        )
        print("✅ Model created")
        
        # Create data loader
        data_loader = DrawingsDataLoader(data_root=Path("drawings"), seed=42)
        df = data_loader.create_dataframe()
        
        # Use only spiral data for quick test
        spiral_df = df[df['modality'] == 'spiral'].head(20)  # Just 20 samples
        
        # Create simple dataset
        dataset = DrawingsDataset(
            spiral_df, 
            transform=None,  # No augmentation for testing
            image_size=224
        )
        
        train_loader = DataLoader(dataset, batch_size=4, shuffle=True)
        print(f"✅ Data loader created with {len(train_loader)} batches")
        
        # Simple training setup
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        criterion = nn.BCEWithLogitsLoss()
        
        model.train()
        
        # Train for a few steps
        total_loss = 0
        num_batches = min(3, len(train_loader))
        
        print(f"🚀 Training for {num_batches} batches...")
        
        for i, batch in enumerate(train_loader):
            if i >= num_batches:
                break
                
            images = batch['image']
            labels = batch['label'].float()
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs.squeeze(), labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            print(f"  Batch {i+1}/{num_batches}: Loss = {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        print(f"✅ Training successful! Average loss: {avg_loss:.4f}")
        
        # Test evaluation mode
        model.eval()
        with torch.no_grad():
            # Get one batch for testing
            test_batch = next(iter(train_loader))
            outputs = model(test_batch['image'])
            predictions = torch.sigmoid(outputs.squeeze())
            print(f"✅ Evaluation successful! Sample predictions: {predictions[:4].tolist()}")
        
        return True
        
    except Exception as e:
        print(f"❌ Training test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_lightning_module():
    """Test PyTorch Lightning module."""
    print("\n🧪 Testing Lightning module...")
    
    try:
        from src.training.lightning_module import ParkinsonsLightningModule
        from src.models.baseline_models import DrawingsClassifier
        
        # Create model
        model = DrawingsClassifier(
            model_name='efficientnet_b0',
            num_classes=1,
            dropout=0.3
        )
        
        # Create config
        config = {
            'training': {
                'lr': 1e-4,
                'weight_decay': 1e-5,
                'scheduler': 'cosine',
                'warmup_epochs': 2
            }
        }
        
        # Create Lightning module
        lightning_module = ParkinsonsLightningModule(model=model, config=config)
        print("✅ Lightning module created")
        
        # Test training step
        batch = {
            'image': torch.randn(4, 3, 224, 224),
            'label': torch.randint(0, 2, (4,)),
            'subject_id': ['S1', 'S2', 'S3', 'S4']
        }
        
        loss = lightning_module.training_step(batch, 0)
        print(f"✅ Training step successful: {loss.item():.4f}")
        
        # Test validation step
        output = lightning_module.validation_step(batch, 0)
        print(f"✅ Validation step successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Lightning module test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run training tests."""
    print("🚀 Running Training Tests")
    print("=" * 50)
    
    tests = [
        ("Simple Training Loop", test_training_simple),
        ("Lightning Module", test_lightning_module)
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
    print("📊 TRAINING TESTS SUMMARY")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{len(results)} training tests passed")
    
    if passed == len(results):
        print("🎉 All training tests PASSED!")
        print("   The models can be trained successfully.")
    else:
        print("⚠️  Some training tests failed.")
        print("   Check the errors above for details.")
    
    return passed == len(results)

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)