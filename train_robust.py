#!/usr/bin/env python3
"""
Robust training script for Parkinson's disease classification.
Trains models with cross-validation and comprehensive evaluation.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, roc_curve, precision_recall_curve, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings
import json
from datetime import datetime
warnings.filterwarnings('ignore')

# Add project to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.models.baseline_models import DrawingsClassifier
from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset
from src.utils.reproducibility import set_seed

def train_model_robust():
    """Robust model training with comprehensive evaluation."""
    
    print("🚀 PARKINSON'S DISEASE CLASSIFICATION - ROBUST TRAINING")
    print("=" * 70)
    
    # Configuration
    config = {
        'seed': 42,
        'device': 'cpu',
        'model_name': 'efficientnet_b0',
        'num_epochs': 15,
        'batch_size': 4,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'dropout': 0.3,
        'patience': 7,
        'cv_folds': 3
    }
    
    print("🔧 Configuration:")
    for k, v in config.items():
        print(f"   {k}: {v}")
    print()
    
    # Set seed
    set_seed(config['seed'])
    device = torch.device(config['device'])
    
    # Create output directory
    output_dir = Path("outputs/robust_training")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"📁 Output directory: {output_dir}")
    
    # Load data
    print("\n📊 Loading data...")
    data_loader = DrawingsDataLoader(data_root=Path("drawings"), seed=config['seed'])
    df = data_loader.create_dataframe()
    
    print(f"✅ Loaded {len(df)} samples from {df['subject_id'].nunique()} subjects")
    print(f"✅ Label distribution: {df['label'].value_counts().to_dict()}")
    print(f"✅ Modality distribution: {df['modality'].value_counts().to_dict()}")
    
    # Create cross-validation splits
    print(f"\n🔄 Creating {config['cv_folds']}-fold cross-validation...")
    
    # Prepare for stratified group split
    subjects = df['subject_id'].unique()
    subjects = np.array(subjects)  # Convert to numpy array for indexing
    subject_labels = []
    
    for subject in subjects:
        subject_data = df[df['subject_id'] == subject]
        majority_label = subject_data['label'].mode()[0]
        subject_labels.append(majority_label)
    
    subject_labels = np.array(subject_labels)  # Convert to numpy array
    
    # Create CV splits
    sgkf = StratifiedGroupKFold(n_splits=config['cv_folds'], shuffle=True, random_state=config['seed'])
    
    cv_results = []
    all_predictions = []
    all_targets = []
    
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(subjects, subject_labels, subjects)):
        print(f"\n📋 FOLD {fold + 1}/{config['cv_folds']}")
        print("-" * 40)
        
        # Get train and validation subjects
        train_subjects = subjects[train_idx]
        val_subjects = subjects[val_idx]
        
        train_df = df[df['subject_id'].isin(train_subjects)].reset_index(drop=True)
        val_df = df[df['subject_id'].isin(val_subjects)].reset_index(drop=True)
        
        print(f"Train: {len(train_df)} samples ({len(train_subjects)} subjects)")
        print(f"Val: {len(val_df)} samples ({len(val_subjects)} subjects)")
        
        # Create datasets and loaders
        train_dataset = DrawingsDataset(train_df, transform=None, modality="both")
        val_dataset = DrawingsDataset(val_df, transform=None, modality="both")
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)
        
        # Create model
        model = DrawingsClassifier(
            model_name=config['model_name'],
            num_classes=1,
            dropout=config['dropout']
        ).to(device)
        
        print(f"✅ Model created: {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Training setup
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        criterion = nn.BCEWithLogitsLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_auroc': [],
            'val_auprc': []
        }
        
        best_auroc = 0
        patience_counter = 0
        
        print("🏃 Starting training...")
        
        for epoch in range(config['num_epochs']):
            # Training phase
            model.train()
            train_loss = 0
            train_preds = []
            train_targets = []
            
            for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                images = batch['image'].to(device)
                labels = batch['label'].float().to(device)
                
                optimizer.zero_grad()
                outputs = model(images).squeeze()
                # Ensure consistent shape
                if outputs.dim() == 0:
                    outputs = outputs.unsqueeze(0)
                if labels.dim() == 0:
                    labels = labels.unsqueeze(0)
                
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_preds.extend(torch.sigmoid(outputs).cpu().detach().numpy())
                train_targets.extend(labels.cpu().numpy())
            
            # Validation phase
            model.eval()
            val_loss = 0
            val_preds = []
            val_targets = []
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(device)
                    labels = batch['label'].float().to(device)
                    
                    outputs = model(images).squeeze()
                    # Ensure consistent shape
                    if outputs.dim() == 0:
                        outputs = outputs.unsqueeze(0)
                    if labels.dim() == 0:
                        labels = labels.unsqueeze(0)
                    
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    val_preds.extend(torch.sigmoid(outputs).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())
            
            # Calculate metrics
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            if len(set(val_targets)) > 1:
                val_auroc = roc_auc_score(val_targets, val_preds)
                val_auprc = average_precision_score(val_targets, val_preds)
            else:
                val_auroc = 0.5
                val_auprc = 0.5
            
            # Update history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_auroc'].append(val_auroc)
            history['val_auprc'].append(val_auprc)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1:2d}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                  f"Val AUROC={val_auroc:.4f}, Val AUPRC={val_auprc:.4f}")
            
            # Early stopping
            if val_auroc > best_auroc:
                best_auroc = val_auroc
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), output_dir / f"best_model_fold_{fold+1}.pth")
            else:
                patience_counter += 1
                if patience_counter >= config['patience']:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Final evaluation
        model.load_state_dict(torch.load(output_dir / f"best_model_fold_{fold+1}.pth"))
        model.eval()
        
        final_preds = []
        final_targets = []
        final_subjects = []
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                labels = batch['label'].float().to(device)
                subjects = batch['subject_id']
                
                outputs = model(images).squeeze()
                # Ensure consistent shape
                if outputs.dim() == 0:
                    outputs = outputs.unsqueeze(0)
                
                preds = torch.sigmoid(outputs).cpu().numpy()
                
                final_preds.extend(preds)
                final_targets.extend(labels.cpu().numpy())
                final_subjects.extend(subjects)
        
        # Calculate final metrics
        if len(set(final_targets)) > 1:
            final_auroc = roc_auc_score(final_targets, final_preds)
            final_auprc = average_precision_score(final_targets, final_preds)
            
            # Find best threshold
            fpr, tpr, thresholds = roc_curve(final_targets, final_preds)
            j_scores = tpr - fpr
            best_threshold = thresholds[np.argmax(j_scores)]
            
            binary_preds = (np.array(final_preds) > best_threshold).astype(int)
            balanced_acc = balanced_accuracy_score(final_targets, binary_preds)
        else:
            final_auroc = final_auprc = balanced_acc = 0.5
            best_threshold = 0.5
        
        fold_result = {
            'fold': fold + 1,
            'auroc': final_auroc,
            'auprc': final_auprc,
            'balanced_accuracy': balanced_acc,
            'best_threshold': best_threshold,
            'predictions': final_preds,
            'targets': final_targets,
            'subjects': final_subjects,
            'history': history
        }
        
        cv_results.append(fold_result)
        all_predictions.extend(final_preds)
        all_targets.extend(final_targets)
        
        print(f"✅ Fold {fold+1} Results:")
        print(f"   AUROC: {final_auroc:.4f}")
        print(f"   AUPRC: {final_auprc:.4f}")
        print(f"   Balanced Accuracy: {balanced_acc:.4f}")
        print(f"   Best Threshold: {best_threshold:.4f}")
    
    # Calculate cross-validation statistics
    aurocs = [r['auroc'] for r in cv_results]
    auprcs = [r['auprc'] for r in cv_results]
    balanced_accs = [r['balanced_accuracy'] for r in cv_results]
    
    print(f"\n📈 CROSS-VALIDATION SUMMARY")
    print("=" * 50)
    print(f"AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    print(f"AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}")
    print(f"Balanced Accuracy: {np.mean(balanced_accs):.4f} ± {np.std(balanced_accs):.4f}")
    
    # Create comprehensive plots
    print("\n📊 Creating evaluation plots...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Cross-validation metrics
    metrics = ['AUROC', 'AUPRC', 'Balanced Accuracy']
    values = [aurocs, auprcs, balanced_accs]
    
    for i, (metric, vals) in enumerate(zip(metrics, values)):
        axes[0, i].bar(range(1, len(vals)+1), vals, alpha=0.8)
        axes[0, i].axhline(np.mean(vals), color='red', linestyle='--', 
                          label=f'Mean: {np.mean(vals):.3f}')
        axes[0, i].set_title(f'{metric} by Fold')
        axes[0, i].set_xlabel('Fold')
        axes[0, i].set_ylabel(metric)
        axes[0, i].legend()
        axes[0, i].grid(True, alpha=0.3)
    
    # Training curves (first fold as example)
    first_fold_history = cv_results[0]['history']
    epochs = range(1, len(first_fold_history['train_loss']) + 1)
    
    axes[1, 0].plot(epochs, first_fold_history['train_loss'], label='Train Loss')
    axes[1, 0].plot(epochs, first_fold_history['val_loss'], label='Val Loss')
    axes[1, 0].set_title('Training Curves (Fold 1)')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # ROC curve (overall)
    if len(set(all_targets)) > 1:
        fpr, tpr, _ = roc_curve(all_targets, all_predictions)
        overall_auroc = roc_auc_score(all_targets, all_predictions)
        
        axes[1, 1].plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {overall_auroc:.3f})')
        axes[1, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1, 1].set_xlabel('False Positive Rate')
        axes[1, 1].set_ylabel('True Positive Rate')
        axes[1, 1].set_title('Overall ROC Curve')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(all_targets, all_predictions)
        overall_auprc = average_precision_score(all_targets, all_predictions)
        
        axes[1, 2].plot(recall, precision, linewidth=2, label=f'PR (AUC = {overall_auprc:.3f})')
        axes[1, 2].set_xlabel('Recall')
        axes[1, 2].set_ylabel('Precision')
        axes[1, 2].set_title('Overall Precision-Recall Curve')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comprehensive_training_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save detailed results
    print("\n💾 Saving results...")
    
    # Prepare results for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
            return float(obj)
        elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
            return int(obj)
        return obj
    
    results_summary = {
        'config': config,
        'cv_summary': {
            'auroc_mean': float(np.mean(aurocs)),
            'auroc_std': float(np.std(aurocs)),
            'auprc_mean': float(np.mean(auprcs)),
            'auprc_std': float(np.std(auprcs)),
            'balanced_acc_mean': float(np.mean(balanced_accs)),
            'balanced_acc_std': float(np.std(balanced_accs))
        },
        'fold_results': json.loads(json.dumps(cv_results, default=convert_numpy)),
        'overall_auroc': float(roc_auc_score(all_targets, all_predictions)) if len(set(all_targets)) > 1 else 0.5,
        'overall_auprc': float(average_precision_score(all_targets, all_predictions)) if len(set(all_targets)) > 1 else 0.5,
        'training_date': datetime.now().isoformat()
    }
    
    # Save to JSON
    with open(output_dir / 'training_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    # Create text summary
    with open(output_dir / 'summary_report.txt', 'w') as f:
        f.write("🎯 PARKINSON'S DISEASE CLASSIFICATION - TRAINING REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: {config['model_name']}\n")
        f.write(f"Total Samples: {len(df)}\n")
        f.write(f"Subjects: {df['subject_id'].nunique()}\n")
        f.write(f"Cross-Validation Folds: {config['cv_folds']}\n\n")
        
        f.write("📊 CROSS-VALIDATION RESULTS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}\n")
        f.write(f"AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}\n")
        f.write(f"Balanced Accuracy: {np.mean(balanced_accs):.4f} ± {np.std(balanced_accs):.4f}\n\n")
        
        f.write("📋 FOLD-BY-FOLD RESULTS:\n")
        f.write("-" * 40 + "\n")
        for result in cv_results:
            f.write(f"Fold {result['fold']}: AUROC={result['auroc']:.4f}, "
                   f"AUPRC={result['auprc']:.4f}, Bal_Acc={result['balanced_accuracy']:.4f}\n")
        
        f.write(f"\n🎯 OVERALL PERFORMANCE:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Overall AUROC: {results_summary['overall_auroc']:.4f}\n")
        f.write(f"Overall AUPRC: {results_summary['overall_auprc']:.4f}\n")
        
        # Clinical interpretation
        f.write(f"\n🏥 CLINICAL INTERPRETATION:\n")
        f.write("-" * 40 + "\n")
        mean_auroc = np.mean(aurocs)
        if mean_auroc >= 0.9:
            interpretation = "Excellent discriminative ability"
        elif mean_auroc >= 0.8:
            interpretation = "Good discriminative ability"
        elif mean_auroc >= 0.7:
            interpretation = "Fair discriminative ability"
        else:
            interpretation = "Poor discriminative ability"
        
        f.write(f"Model Performance: {interpretation}\n")
        f.write(f"Recommendation: {'Ready for clinical validation' if mean_auroc >= 0.8 else 'Needs improvement before clinical use'}\n")
    
    print(f"✅ Results saved to {output_dir}")
    print(f"✅ JSON results: {output_dir / 'training_results.json'}")
    print(f"✅ Summary report: {output_dir / 'summary_report.txt'}")
    print(f"✅ Plots: {output_dir / 'comprehensive_training_results.png'}")
    
    print(f"\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"🏆 Final Results:")
    print(f"   AUROC: {np.mean(aurocs):.4f} ± {np.std(aurocs):.4f}")
    print(f"   AUPRC: {np.mean(auprcs):.4f} ± {np.std(auprcs):.4f}")
    print(f"   Balanced Accuracy: {np.mean(balanced_accs):.4f} ± {np.std(balanced_accs):.4f}")
    
    # Clinical significance
    mean_auroc = np.mean(aurocs)
    if mean_auroc >= 0.8:
        print("✅ CLINICALLY SIGNIFICANT: Ready for validation studies!")
    elif mean_auroc >= 0.7:
        print("⚠️  FAIR PERFORMANCE: Consider model improvements")
    else:
        print("❌ POOR PERFORMANCE: Needs significant improvements")
    
    return results_summary


if __name__ == "__main__":
    train_model_robust()