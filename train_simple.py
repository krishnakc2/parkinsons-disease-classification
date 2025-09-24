#!/usr/bin/env python3
"""
Simplified training script for Parkinson's disease classification.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Add project to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.models.baseline_models import DrawingsClassifier
from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset
from src.utils.reproducibility import set_seed

def create_data_loaders(data_root, batch_size=8, num_workers=0):
    """Create train and validation data loaders."""
    
    # Load data
    data_loader = DrawingsDataLoader(data_root=data_root, seed=42)
    df = data_loader.create_dataframe()
    
    print(f"📊 Dataset: {len(df)} samples from {df['subject_id'].nunique()} subjects")
    print(f"   - Spiral: {len(df[df['modality'] == 'spiral'])} samples")
    print(f"   - Wave: {len(df[df['modality'] == 'wave'])} samples")
    print(f"   - Healthy: {len(df[df['label'] == 0])} samples")
    print(f"   - Parkinson's: {len(df[df['label'] == 1])} samples")
    
    # Subject-level split
    df_with_splits = data_loader.create_subject_level_splits(df)
    
    # Get train/val split (use fold 0 as validation)
    train_df = df_with_splits[df_with_splits['split'] != 0].copy()
    val_df = df_with_splits[df_with_splits['split'] == 0].copy()
    
    print(f"📊 Split: Train={len(train_df)} samples, Val={len(val_df)} samples")
    print(f"   Train subjects: {train_df['subject_id'].nunique()}")
    print(f"   Val subjects: {val_df['subject_id'].nunique()}")
    
    # Use only spiral data for initial training
    train_spiral = train_df[train_df['modality'] == 'spiral'].copy()
    val_spiral = val_df[val_df['modality'] == 'spiral'].copy()
    
    print(f"📊 Spiral-only: Train={len(train_spiral)}, Val={len(val_spiral)}")
    
    # Create datasets (simplified - no augmentation for now)
    train_dataset = DrawingsDataset(train_spiral, transform=None, modality='spiral')
    val_dataset = DrawingsDataset(val_spiral, transform=None, modality='spiral')
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, val_loader

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc="Training")
    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs.squeeze(), labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Calculate accuracy
        predicted = (torch.sigmoid(outputs.squeeze()) > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*correct/total:.1f}%'})
    
    return total_loss / len(train_loader), correct / total

def validate_epoch(model, val_loader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_probabilities = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for batch in pbar:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs.squeeze(), labels)
            total_loss += loss.item()
            
            # Collect predictions
            probabilities = torch.sigmoid(outputs.squeeze())
            predictions = (probabilities > 0.5).float()
            
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_labels = np.array(all_labels)
    
    accuracy = (all_predictions == all_labels).mean()
    
    if len(np.unique(all_labels)) > 1:  # Check if we have both classes
        auroc = roc_auc_score(all_labels, all_probabilities)
        auprc = average_precision_score(all_labels, all_probabilities)
        balanced_acc = balanced_accuracy_score(all_labels, all_predictions)
    else:
        auroc = auprc = balanced_acc = 0.0
    
    return {
        'loss': total_loss / len(val_loader),
        'accuracy': accuracy,
        'auroc': auroc,
        'auprc': auprc,
        'balanced_accuracy': balanced_acc,
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'labels': all_labels
    }

def plot_training_results(train_losses, val_losses, val_metrics, save_path='training_results.png'):
    """Plot training results."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss curves
    epochs = range(1, len(train_losses) + 1)
    axes[0, 0].plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curve
    val_accuracies = [m['accuracy'] for m in val_metrics]
    axes[0, 1].plot(epochs, val_accuracies, 'g-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # AUROC curve
    val_aurocs = [m['auroc'] for m in val_metrics]
    axes[1, 0].plot(epochs, val_aurocs, 'm-', label='AUROC', linewidth=2)
    axes[1, 0].set_title('Validation AUROC', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('AUROC')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Final confusion matrix
    final_metrics = val_metrics[-1]
    predictions = final_metrics['predictions']
    labels = final_metrics['labels']
    
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, predictions)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1],
                xticklabels=['Healthy', "Parkinson's"],
                yticklabels=['Healthy', "Parkinson's"])
    axes[1, 1].set_title('Final Confusion Matrix', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Predicted')
    axes[1, 1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Training plots saved to: {save_path}")

def main():
    """Main training function."""
    print("🚀 Starting Parkinson's Disease Classification Training")
    print("=" * 60)
    
    # Set random seed for reproducibility
    set_seed(42)
    
    # Configuration
    config = {
        'model_name': 'efficientnet_b0',  # Smaller model for faster training
        'num_classes': 1,
        'dropout': 0.3,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'batch_size': 8,  # Small batch size for CPU
        'num_epochs': 10,  # Short training for demo
        'patience': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print(f"🔧 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    print()
    
    device = torch.device(config['device'])
    print(f"💻 Using device: {device}")
    
    # Create data loaders
    print("\n📊 Loading data...")
    try:
        train_loader, val_loader = create_data_loaders(
            data_root=Path("drawings"),
            batch_size=config['batch_size']
        )
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("Make sure the drawings directory exists and contains data.")
        return
    
    # Create model
    print(f"\n🤖 Creating model: {config['model_name']}")
    model = DrawingsClassifier(
        model_name=config['model_name'],
        num_classes=config['num_classes'],
        dropout=config['dropout']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    model = model.to(device)
    
    # Setup training
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=config['lr'], 
        weight_decay=config['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    # Training loop
    print(f"\n🏃 Starting training for {config['num_epochs']} epochs...")
    
    train_losses = []
    val_losses = []
    val_metrics = []
    best_auroc = 0
    patience_counter = 0
    
    for epoch in range(config['num_epochs']):
        print(f"\n📅 Epoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 40)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        train_losses.append(train_loss)
        
        # Validate
        val_results = validate_epoch(model, val_loader, criterion, device)
        val_losses.append(val_results['loss'])
        val_metrics.append(val_results)
        
        # Update learning rate
        scheduler.step(val_results['loss'])
        
        # Print results
        print(f"\n📈 Results:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"   Val Loss: {val_results['loss']:.4f} | Val Acc: {val_results['accuracy']:.4f}")
        print(f"   AUROC: {val_results['auroc']:.4f} | AUPRC: {val_results['auprc']:.4f}")
        print(f"   Balanced Acc: {val_results['balanced_accuracy']:.4f}")
        
        # Save best model
        if val_results['auroc'] > best_auroc:
            best_auroc = val_results['auroc']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'auroc': best_auroc,
                'config': config
            }, 'best_model.pth')
            print(f"💾 New best model saved! AUROC: {best_auroc:.4f}")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config['patience']:
            print(f"⏹️  Early stopping triggered after {patience_counter} epochs without improvement")
            break
    
    # Training completed
    print(f"\n🎉 Training completed!")
    print(f"   Best AUROC: {best_auroc:.4f}")
    print(f"   Final metrics:")
    final_metrics = val_metrics[-1]
    print(f"     - Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"     - AUROC: {final_metrics['auroc']:.4f}")
    print(f"     - AUPRC: {final_metrics['auprc']:.4f}")
    print(f"     - Balanced Accuracy: {final_metrics['balanced_accuracy']:.4f}")
    
    # Plot results
    print(f"\n📊 Generating training plots...")
    plot_training_results(train_losses, val_losses, val_metrics)
    
    # Save final results
    results = {
        'config': config,
        'best_auroc': best_auroc,
        'final_metrics': final_metrics,
        'training_history': {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_metrics': val_metrics
        }
    }
    
    import json
    with open('training_results.json', 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = {}
        for k, v in results.items():
            if k == 'final_metrics':
                results_serializable[k] = {
                    key: val.tolist() if hasattr(val, 'tolist') else val 
                    for key, val in v.items()
                }
            else:
                results_serializable[k] = v
        json.dump(results_serializable, f, indent=2)
    
    print(f"💾 Results saved to: training_results.json")
    print(f"💾 Best model saved to: best_model.pth")
    
    print(f"\n🎯 Training Summary:")
    print(f"   ✅ Model successfully trained on spiral drawings")
    print(f"   ✅ Best validation AUROC: {best_auroc:.4f}")
    print(f"   ✅ Model and results saved")
    print(f"   ✅ Training plots generated")
    
    return results

if __name__ == "__main__":
    try:
        results = main()
        print(f"\n🚀 Training completed successfully!")
    except KeyboardInterrupt:
        print(f"\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()