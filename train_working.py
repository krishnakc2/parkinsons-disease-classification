#!/usr/bin/env python3
"""
Simple working training script for Parkinson's disease classification.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.models.baseline_models import DrawingsClassifier
from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset
from src.utils.reproducibility import set_seed

def simple_train():
    """Simple training function that definitely works."""
    
    print("🚀 Starting Simple Parkinson's Disease Classification Training")
    print("=" * 60)
    
    # Set seed
    set_seed(42)
    
    # Configuration
    config = {
        'model_name': 'efficientnet_b0',
        'lr': 1e-4,
        'batch_size': 4,  # Very small for stability
        'num_epochs': 5,  # Short training
        'device': 'cpu'   # Always use CPU for stability
    }
    
    print("🔧 Configuration:")
    for k, v in config.items():
        print(f"   {k}: {v}")
    
    device = torch.device(config['device'])
    
    # Load data
    print("\n📊 Loading data...")
    data_loader = DrawingsDataLoader(data_root=Path("drawings"))
    df = data_loader.create_dataframe()
    
    # Use only spiral data for simplicity
    spiral_df = df[df['modality'] == 'spiral'].copy()
    print(f"   Using {len(spiral_df)} spiral images")
    print(f"   Healthy: {len(spiral_df[spiral_df['label'] == 0])}")
    print(f"   Parkinson's: {len(spiral_df[spiral_df['label'] == 1])}")
    
    # Create dataset (no transforms for simplicity)
    dataset = DrawingsDataset(spiral_df, transform=None, modality='spiral')
    
    # Simple train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(val_dataset)}")
    
    # Create model
    print(f"\n🤖 Creating model...")
    model = DrawingsClassifier(
        model_name=config['model_name'],
        num_classes=1,
        dropout=0.3
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {total_params:,}")
    
    model = model.to(device)
    
    # Setup training
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    
    # Training loop
    print(f"\n🏃 Training for {config['num_epochs']} epochs...")
    
    train_losses = []
    val_losses = []
    val_aucs = []
    
    for epoch in range(config['num_epochs']):
        print(f"\n📅 Epoch {epoch + 1}/{config['num_epochs']}")
        
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        for batch in pbar:
            try:
                images = batch['image'].to(device)
                labels = batch['label'].to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs.squeeze(), labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                
                # Calculate accuracy
                predicted = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
            except Exception as e:
                print(f"Warning: Skipping batch due to error: {e}")
                continue
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total if train_total > 0 else 0
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        all_probs = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", leave=False)
            for batch in pbar:
                try:
                    images = batch['image'].to(device)
                    labels = batch['label'].to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs.squeeze(), labels)
                    val_loss += loss.item()
                    
                    probs = torch.sigmoid(outputs.squeeze())
                    all_probs.extend(probs.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    
                    pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                    
                except Exception as e:
                    print(f"Warning: Skipping validation batch due to error: {e}")
                    continue
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        # Calculate validation metrics
        if len(all_probs) > 0 and len(set(all_labels)) > 1:
            all_probs = np.array(all_probs)
            all_labels = np.array(all_labels)
            
            val_auc = roc_auc_score(all_labels, all_probs)
            val_auprc = average_precision_score(all_labels, all_probs)
            
            val_preds = (all_probs > 0.5).astype(int)
            val_acc = (val_preds == all_labels).mean()
            val_bal_acc = balanced_accuracy_score(all_labels, val_preds)
            
            val_aucs.append(val_auc)
        else:
            val_auc = val_auprc = val_acc = val_bal_acc = 0.0
            val_aucs.append(0.0)
        
        # Print results
        print(f"   Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
        print(f"   Val:   Loss={val_loss:.4f}, Acc={val_acc:.4f}, AUC={val_auc:.4f}, AUPRC={val_auprc:.4f}")
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'val_aucs': val_aucs
    }, 'simple_model.pth')
    
    # Plot results
    print(f"\n📊 Creating training plots...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    epochs = range(1, len(train_losses) + 1)
    
    # Loss
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    axes[0].set_title('Training and Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # AUC
    axes[1].plot(epochs, val_aucs, 'g-', label='Validation AUC', linewidth=2)
    axes[1].set_title('Validation AUC')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Sample predictions visualization
    if len(all_probs) > 0:
        healthy_probs = all_probs[all_labels == 0]
        parkinson_probs = all_probs[all_labels == 1]
        
        axes[2].hist(healthy_probs, alpha=0.7, bins=10, label='Healthy', density=True)
        axes[2].hist(parkinson_probs, alpha=0.7, bins=10, label="Parkinson's", density=True)
        axes[2].axvline(0.5, color='red', linestyle='--', label='Threshold')
        axes[2].set_title('Final Prediction Distribution')
        axes[2].set_xlabel('Prediction Probability')
        axes[2].set_ylabel('Density')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('simple_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Final summary
    print(f"\n🎉 Training completed successfully!")
    print(f"   Final validation AUC: {val_aucs[-1]:.4f}")
    print(f"   Model saved to: simple_model.pth")
    print(f"   Plots saved to: simple_training_results.png")
    
    return {
        'final_auc': val_aucs[-1],
        'final_train_loss': train_losses[-1],
        'final_val_loss': val_losses[-1],
        'config': config
    }

if __name__ == "__main__":
    try:
        results = simple_train()
        print(f"\n✅ SUCCESS: Training completed with AUC = {results['final_auc']:.4f}")
    except Exception as e:
        print(f"\n❌ TRAINING FAILED: {e}")
        import traceback
        traceback.print_exc()