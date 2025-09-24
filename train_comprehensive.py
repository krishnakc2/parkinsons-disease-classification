#!/usr/bin/env python3
"""
Comprehensive training script for Parkinson's disease classification.
Trains multiple models with cross-validation and generates detailed reports.
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, roc_curve, precision_recall_curve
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

class ComprehensiveTrainer:
    """Comprehensive trainer with cross-validation and detailed evaluation."""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['device'])
        self.results = {}
        
        # Create output directory
        self.output_dir = Path("outputs/comprehensive_training")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"🎯 Comprehensive Training Initialized")
        print(f"📁 Output directory: {self.output_dir}")
        print(f"🔧 Device: {self.device}")
    
    def load_data(self):
        """Load and prepare data with subject-level splitting."""
        print("\n📊 Loading and preparing data...")
        
        # Load data
        data_loader = DrawingsDataLoader(data_root=Path("drawings"), seed=self.config['seed'])
        df = data_loader.create_dataframe()
        
        # Print data statistics
        print(f"✅ Total samples: {len(df)}")
        print(f"✅ Subjects: {df['subject_id'].nunique()}")
        print(f"✅ Label distribution: {df['label'].value_counts().to_dict()}")
        print(f"✅ Modality distribution: {df['modality'].value_counts().to_dict()}")
        
        return df
    
    def create_cv_splits(self, df, n_splits=3):
        """Create cross-validation splits ensuring no subject leakage."""
        print(f"\n🔄 Creating {n_splits}-fold cross-validation splits...")
        
        # Prepare data for stratified group split
        subjects = df['subject_id'].unique()
        subject_labels = []
        
        for subject in subjects:
            # Get majority label for this subject
            subject_data = df[df['subject_id'] == subject]
            majority_label = subject_data['label'].mode()[0]
            subject_labels.append(majority_label)
        
        # Create CV splits
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.config['seed'])
        
        splits = []
        for fold, (train_idx, val_idx) in enumerate(sgkf.split(subjects, subject_labels, subjects)):
            train_subjects = subjects[train_idx]
            val_subjects = subjects[val_idx]
            
            train_df = df[df['subject_id'].isin(train_subjects)].reset_index(drop=True)
            val_df = df[df['subject_id'].isin(val_subjects)].reset_index(drop=True)
            
            print(f"  Fold {fold+1}: Train={len(train_df)} ({len(train_subjects)} subjects), "
                  f"Val={len(val_df)} ({len(val_subjects)} subjects)")
            
            splits.append({
                'fold': fold + 1,
                'train_df': train_df,
                'val_df': val_df,
                'train_subjects': train_subjects.tolist(),
                'val_subjects': val_subjects.tolist()
            })
        
        return splits
    
    def create_dataloaders(self, train_df, val_df):
        """Create train and validation dataloaders."""
        
        # Create datasets
        train_dataset = DrawingsDataset(train_df, transform=None, modality="both")
        val_dataset = DrawingsDataset(val_df, transform=None, modality="both")
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0,  # No multiprocessing for stability
            pin_memory=False
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=False
        )
        
        return train_loader, val_loader
    
    def train_fold(self, model, train_loader, val_loader, fold):
        """Train model for one fold."""
        print(f"\n🏃 Training Fold {fold}...")
        
        # Setup training
        optimizer = torch.optim.Adam(
            model.parameters(), 
            lr=self.config['lr'],
            weight_decay=self.config['weight_decay']
        )
        criterion = nn.BCEWithLogitsLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=3, factor=0.5, verbose=True
        )
        
        # Training history
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_auroc': [],
            'val_auprc': []
        }
        
        best_auroc = 0
        patience_counter = 0
        
        for epoch in range(self.config['num_epochs']):
            # Training phase
            model.train()
            train_loss = 0
            train_preds = []
            train_targets = []
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config['num_epochs']}")
            for batch in pbar:
                images = batch['image'].to(self.device)
                labels = batch['label'].float().to(self.device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs.squeeze(), labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_preds.extend(torch.sigmoid(outputs.squeeze()).cpu().detach().numpy())
                train_targets.extend(labels.cpu().numpy())
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Validation phase
            model.eval()
            val_loss = 0
            val_preds = []
            val_targets = []
            
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(self.device)
                    labels = batch['label'].float().to(self.device)
                    
                    outputs = model(images)
                    loss = criterion(outputs.squeeze(), labels)
                    
                    val_loss += loss.item()
                    val_preds.extend(torch.sigmoid(outputs.squeeze()).cpu().numpy())
                    val_targets.extend(labels.cpu().numpy())
            
            # Calculate metrics
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            if len(set(val_targets)) > 1:  # Only if we have both classes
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
            
            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, "
                  f"Val Loss={val_loss:.4f}, Val AUROC={val_auroc:.4f}, Val AUPRC={val_auprc:.4f}")
            
            # Early stopping
            if val_auroc > best_auroc:
                best_auroc = val_auroc
                patience_counter = 0
                # Save best model
                torch.save(model.state_dict(), self.output_dir / f"best_model_fold_{fold}.pth")
            else:
                patience_counter += 1
                if patience_counter >= self.config['patience']:
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        return history, best_auroc
    
    def evaluate_model(self, model, test_loader):
        """Evaluate model and return detailed metrics."""
        model.eval()
        all_preds = []
        all_targets = []
        all_subjects = []
        
        with torch.no_grad():
            for batch in test_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].float().to(self.device)
                subjects = batch['subject_id']
                
                outputs = model(images)
                preds = torch.sigmoid(outputs.squeeze()).cpu().numpy()
                
                all_preds.extend(preds)
                all_targets.extend(labels.cpu().numpy())
                all_subjects.extend(subjects)
        
        # Calculate metrics
        if len(set(all_targets)) > 1:
            auroc = roc_auc_score(all_targets, all_preds)
            auprc = average_precision_score(all_targets, all_preds)
            
            # Find best threshold
            fpr, tpr, thresholds = roc_curve(all_targets, all_preds)
            j_scores = tpr - fpr
            best_threshold = thresholds[np.argmax(j_scores)]
            
            # Calculate balanced accuracy at best threshold
            binary_preds = (np.array(all_preds) > best_threshold).astype(int)
            balanced_acc = balanced_accuracy_score(all_targets, binary_preds)
        else:
            auroc = auprc = balanced_acc = 0.5
            best_threshold = 0.5
        
        return {
            'auroc': auroc,
            'auprc': auprc,
            'balanced_accuracy': balanced_acc,
            'best_threshold': best_threshold,
            'predictions': all_preds,
            'targets': all_targets,
            'subjects': all_subjects
        }
    
    def train_all_models(self):
        """Train all model configurations with cross-validation."""
        print("\n🚀 Starting Comprehensive Training Pipeline")
        print("=" * 80)
        
        # Load data
        df = self.load_data()
        
        # Create CV splits
        cv_splits = self.create_cv_splits(df, n_splits=self.config['cv_folds'])
        
        # Model configurations to train
        model_configs = [
            {'name': 'EfficientNet-B0', 'model_name': 'efficientnet_b0'},
            {'name': 'EfficientNet-B1', 'model_name': 'efficientnet_b1'},
            {'name': 'ResNet18', 'model_name': 'resnet18'},
        ]
        
        all_results = {}
        
        for model_config in model_configs:
            print(f"\n🤖 Training {model_config['name']}...")
            model_results = []
            
            for split in cv_splits:
                fold = split['fold']
                print(f"\n📊 Fold {fold}/{len(cv_splits)}")
                
                # Create model
                model = DrawingsClassifier(
                    model_name=model_config['model_name'],
                    num_classes=1,
                    dropout=self.config['dropout']
                ).to(self.device)
                
                # Create dataloaders
                train_loader, val_loader = self.create_dataloaders(
                    split['train_df'], split['val_df']
                )
                
                # Train fold
                history, best_auroc = self.train_fold(model, train_loader, val_loader, fold)
                
                # Load best model and evaluate
                model.load_state_dict(torch.load(self.output_dir / f"best_model_fold_{fold}.pth"))
                fold_results = self.evaluate_model(model, val_loader)
                fold_results['fold'] = fold
                fold_results['history'] = history
                
                model_results.append(fold_results)
                
                print(f"Fold {fold} Results: AUROC={fold_results['auroc']:.4f}, "
                      f"AUPRC={fold_results['auprc']:.4f}, "
                      f"Balanced Acc={fold_results['balanced_accuracy']:.4f}")
            
            # Calculate cross-validation statistics
            aurocs = [r['auroc'] for r in model_results]
            auprcs = [r['auprc'] for r in model_results]
            balanced_accs = [r['balanced_accuracy'] for r in model_results]
            
            cv_stats = {
                'auroc_mean': np.mean(aurocs),
                'auroc_std': np.std(aurocs),
                'auprc_mean': np.mean(auprcs),
                'auprc_std': np.std(auprcs),
                'balanced_acc_mean': np.mean(balanced_accs),
                'balanced_acc_std': np.std(balanced_accs),
                'fold_results': model_results
            }
            
            all_results[model_config['name']] = cv_stats
            
            print(f"\n📈 {model_config['name']} Cross-Validation Results:")
            print(f"   AUROC: {cv_stats['auroc_mean']:.4f} ± {cv_stats['auroc_std']:.4f}")
            print(f"   AUPRC: {cv_stats['auprc_mean']:.4f} ± {cv_stats['auprc_std']:.4f}")
            print(f"   Balanced Acc: {cv_stats['balanced_acc_mean']:.4f} ± {cv_stats['balanced_acc_std']:.4f}")
        
        return all_results
    
    def create_evaluation_plots(self, results):
        """Create comprehensive evaluation plots."""
        print("\n📊 Creating evaluation plots...")
        
        # Model comparison plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract metrics for plotting
        models = list(results.keys())
        auroc_means = [results[model]['auroc_mean'] for model in models]
        auroc_stds = [results[model]['auroc_std'] for model in models]
        auprc_means = [results[model]['auprc_mean'] for model in models]
        auprc_stds = [results[model]['auprc_std'] for model in models]
        bacc_means = [results[model]['balanced_acc_mean'] for model in models]
        bacc_stds = [results[model]['balanced_acc_std'] for model in models]
        
        # AUROC comparison
        axes[0, 0].bar(models, auroc_means, yerr=auroc_stds, capsize=5, alpha=0.8)
        axes[0, 0].set_title('AUROC Comparison')
        axes[0, 0].set_ylabel('AUROC')
        axes[0, 0].set_ylim(0, 1)
        axes[0, 0].grid(True, alpha=0.3)
        
        # AUPRC comparison
        axes[0, 1].bar(models, auprc_means, yerr=auprc_stds, capsize=5, alpha=0.8, color='orange')
        axes[0, 1].set_title('AUPRC Comparison')
        axes[0, 1].set_ylabel('AUPRC')
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].grid(True, alpha=0.3)
        
        # Balanced Accuracy comparison
        axes[1, 0].bar(models, bacc_means, yerr=bacc_stds, capsize=5, alpha=0.8, color='green')
        axes[1, 0].set_title('Balanced Accuracy Comparison')
        axes[1, 0].set_ylabel('Balanced Accuracy')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Training curves for best model
        best_model = max(models, key=lambda x: results[x]['auroc_mean'])
        best_history = results[best_model]['fold_results'][0]['history']  # First fold as example
        
        epochs = range(1, len(best_history['train_loss']) + 1)
        axes[1, 1].plot(epochs, best_history['train_loss'], label='Train Loss', alpha=0.8)
        axes[1, 1].plot(epochs, best_history['val_loss'], label='Val Loss', alpha=0.8)
        axes[1, 1].set_title(f'Training Curves - {best_model} (Fold 1)')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Evaluation plots saved to {self.output_dir / 'comprehensive_evaluation.png'}")
    
    def save_results(self, results):
        """Save detailed results to files."""
        print("\n💾 Saving results...")
        
        # Save detailed results as JSON
        results_file = self.output_dir / 'training_results.json'
        
        # Convert numpy types to Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.float32) or isinstance(obj, np.float64):
                return float(obj)
            elif isinstance(obj, np.int32) or isinstance(obj, np.int64):
                return int(obj)
            return obj
        
        # Deep convert all numpy types
        json_results = json.loads(json.dumps(results, default=convert_numpy))
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        # Create summary report
        summary_file = self.output_dir / 'training_summary.txt'
        with open(summary_file, 'w') as f:
            f.write("🎯 PARKINSON'S DISEASE CLASSIFICATION - TRAINING SUMMARY\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Configuration: {self.config}\n\n")
            
            f.write("📊 CROSS-VALIDATION RESULTS:\n")
            f.write("-" * 40 + "\n")
            
            for model_name, model_results in results.items():
                f.write(f"\n{model_name}:\n")
                f.write(f"  AUROC: {model_results['auroc_mean']:.4f} ± {model_results['auroc_std']:.4f}\n")
                f.write(f"  AUPRC: {model_results['auprc_mean']:.4f} ± {model_results['auprc_std']:.4f}\n")
                f.write(f"  Balanced Accuracy: {model_results['balanced_acc_mean']:.4f} ± {model_results['balanced_acc_std']:.4f}\n")
            
            # Best model
            best_model = max(results.keys(), key=lambda x: results[x]['auroc_mean'])
            f.write(f"\n🏆 BEST MODEL: {best_model}\n")
            f.write(f"   AUROC: {results[best_model]['auroc_mean']:.4f} ± {results[best_model]['auroc_std']:.4f}\n")
        
        print(f"✅ Results saved to {results_file}")
        print(f"✅ Summary saved to {summary_file}")


def main():
    """Main training function."""
    
    # Configuration
    config = {
        'seed': 42,
        'device': 'cpu',  # Use CPU for stability
        'cv_folds': 3,
        'num_epochs': 10,
        'batch_size': 4,
        'lr': 1e-4,
        'weight_decay': 1e-5,
        'dropout': 0.3,
        'patience': 5
    }
    
    print("🚀 COMPREHENSIVE PARKINSON'S DISEASE CLASSIFICATION TRAINING")
    print("=" * 80)
    print("This will train multiple models with cross-validation")
    print("and generate detailed evaluation reports.")
    print("=" * 80)
    
    # Set seed
    set_seed(config['seed'])
    
    # Create trainer
    trainer = ComprehensiveTrainer(config)
    
    # Train all models
    results = trainer.train_all_models()
    
    # Create evaluation plots
    trainer.create_evaluation_plots(results)
    
    # Save results
    trainer.save_results(results)
    
    # Print final summary
    print("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    
    best_model = max(results.keys(), key=lambda x: results[x]['auroc_mean'])
    best_auroc = results[best_model]['auroc_mean']
    best_std = results[best_model]['auroc_std']
    
    print(f"🏆 Best Model: {best_model}")
    print(f"📈 Best AUROC: {best_auroc:.4f} ± {best_std:.4f}")
    print(f"📁 Results saved in: outputs/comprehensive_training/")
    print("\n✅ Ready for clinical validation and deployment!")


if __name__ == "__main__":
    main()