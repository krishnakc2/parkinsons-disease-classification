"""
Evaluation script for trained models.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List

import torch
import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from sklearn.metrics import (
    roc_curve, precision_recall_curve, confusion_matrix,
    balanced_accuracy_score, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset, get_default_transforms
from src.models.baseline_models import create_model
from src.models.fusion_models import create_fusion_model
from src.training.lightning_module import ParkinsonsLightningModule
from src.utils.reproducibility import set_seed


def load_model_from_checkpoint(checkpoint_path: str, config: Dict[str, Any]) -> pl.LightningModule:
    """Load trained model from checkpoint."""
    # Create model
    if config['model']['name'] in ['late_fusion', 'multimodal']:
        model = create_fusion_model(config['model'])
    else:
        model = create_model(config['model'])
    
    # Load from checkpoint
    lightning_module = ParkinsonsLightningModule.load_from_checkpoint(
        checkpoint_path,
        model=model,
        config=config,
        strict=False
    )
    
    lightning_module.eval()
    return lightning_module


def evaluate_model(
    model: pl.LightningModule,
    test_loader: DataLoader,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """Evaluate model on test set."""
    
    model = model.to(device)
    model.eval()
    
    all_probs = []
    all_targets = []
    all_subject_ids = []
    
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, dict):
                if 'image' in batch:
                    inputs = batch['image'].to(device)
                    output = model(inputs)
                else:
                    # Multi-modal input
                    inputs = {k: v.to(device) for k, v in batch.items() 
                             if k not in ['label', 'subject_id', 'path', 'modality']}
                    output = model(inputs)
                
                targets = batch['label']
                subject_ids = batch.get('subject_id', [])
            else:
                inputs, targets = batch
                inputs = inputs.to(device)
                output = model(inputs)
                subject_ids = []
            
            # Handle model outputs
            if isinstance(output, dict):
                logits = output['logits']
            else:
                logits = output
            
            if logits.dim() > 1:
                logits = logits.squeeze(-1)
            
            probs = torch.sigmoid(logits).cpu().numpy()
            targets = targets.numpy()
            
            all_probs.extend(probs)
            all_targets.extend(targets)
            all_subject_ids.extend(subject_ids)
    
    # Convert to arrays
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    
    # Subject-level aggregation if subject IDs available
    if all_subject_ids and len(set(all_subject_ids)) < len(all_subject_ids):
        subject_results = {}
        for prob, target, subject_id in zip(all_probs, all_targets, all_subject_ids):
            if subject_id not in subject_results:
                subject_results[subject_id] = {'probs': [], 'targets': []}
            subject_results[subject_id]['probs'].append(prob)
            subject_results[subject_id]['targets'].append(target)
        
        # Average predictions per subject
        subject_probs = []
        subject_targets = []
        subject_ids_list = []
        for subject_id, data in subject_results.items():
            subject_probs.append(np.mean(data['probs']))
            subject_targets.append(int(np.round(np.mean(data['targets']))))
            subject_ids_list.append(subject_id)
        
        eval_probs = np.array(subject_probs)
        eval_targets = np.array(subject_targets)
        eval_subject_ids = subject_ids_list
        aggregation_type = "subject-level"
    else:
        eval_probs = all_probs
        eval_targets = all_targets
        eval_subject_ids = all_subject_ids
        aggregation_type = "image-level"
    
    # Calculate metrics
    eval_preds = (eval_probs > 0.5).astype(int)
    
    # ROC curve
    fpr, tpr, roc_thresholds = roc_curve(eval_targets, eval_probs)
    auroc = np.trapz(tpr, fpr)
    
    # Precision-Recall curve
    precision, recall, pr_thresholds = precision_recall_curve(eval_targets, eval_probs)
    auprc = np.trapz(precision, recall)
    
    # Other metrics
    balanced_acc = balanced_accuracy_score(eval_targets, eval_preds)
    
    # Sensitivity at 90% specificity
    specificity = 1 - fpr
    spec_90_idx = np.argmin(np.abs(specificity - 0.9))
    sensitivity_at_90_spec = tpr[spec_90_idx]
    
    # Confusion matrix
    cm = confusion_matrix(eval_targets, eval_preds)
    
    # Classification report
    class_report = classification_report(eval_targets, eval_preds, output_dict=True)
    
    results = {
        'aggregation_type': aggregation_type,
        'n_samples': len(eval_targets),
        'metrics': {
            'auroc': float(auroc),
            'auprc': float(auprc),
            'balanced_accuracy': float(balanced_acc),
            'f1_score': float(class_report['1']['f1-score']),
            'precision': float(class_report['1']['precision']),
            'recall': float(class_report['1']['recall']),
            'sensitivity_at_90_specificity': float(sensitivity_at_90_spec),
            'accuracy': float(class_report['accuracy'])
        },
        'confusion_matrix': cm.tolist(),
        'roc_curve': {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': roc_thresholds.tolist()
        },
        'pr_curve': {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': pr_thresholds.tolist()
        },
        'predictions': {
            'probabilities': eval_probs.tolist(),
            'targets': eval_targets.tolist(),
            'predictions': eval_preds.tolist(),
            'subject_ids': eval_subject_ids
        },
        'classification_report': class_report
    }
    
    return results


def create_evaluation_plots(results: Dict[str, Any], output_dir: Path):
    """Create evaluation plots."""
    
    plt.style.use('seaborn-v0_8')
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Evaluation Results', fontsize=16, fontweight='bold')
    
    # ROC Curve
    ax = axes[0, 0]
    roc_data = results['roc_curve']
    ax.plot(roc_data['fpr'], roc_data['tpr'], linewidth=2, 
            label=f"AUROC = {results['metrics']['auroc']:.3f}")
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Precision-Recall Curve
    ax = axes[0, 1]
    pr_data = results['pr_curve']
    ax.plot(pr_data['recall'], pr_data['precision'], linewidth=2,
            label=f"AUPRC = {results['metrics']['auprc']:.3f}")
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Confusion Matrix
    ax = axes[1, 0]
    cm = np.array(results['confusion_matrix'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Healthy', "Parkinson's"],
                yticklabels=['Healthy', "Parkinson's"])
    ax.set_title('Confusion Matrix')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    
    # Prediction Distribution
    ax = axes[1, 1]
    probs = np.array(results['predictions']['probabilities'])
    targets = np.array(results['predictions']['targets'])
    
    healthy_probs = probs[targets == 0]
    parkinson_probs = probs[targets == 1]
    
    ax.hist(healthy_probs, bins=30, alpha=0.7, label='Healthy', density=True)
    ax.hist(parkinson_probs, bins=30, alpha=0.7, label="Parkinson's", density=True)
    ax.axvline(0.5, color='red', linestyle='--', label='Threshold')
    ax.set_xlabel('Prediction Probability')
    ax.set_ylabel('Density')
    ax.set_title('Prediction Distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'evaluation_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Metrics summary plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    metrics_to_plot = ['auroc', 'auprc', 'balanced_accuracy', 'f1_score', 'sensitivity_at_90_specificity']
    metric_values = [results['metrics'][m] for m in metrics_to_plot]
    metric_labels = ['AUROC', 'AUPRC', 'Balanced Acc', 'F1-Score', 'Sens@90%Spec']
    
    bars = ax.bar(metric_labels, metric_values, alpha=0.8, color='steelblue')
    ax.set_ylim(0, 1)
    ax.set_ylabel('Score')
    ax.set_title('Performance Metrics Summary')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / 'metrics_summary.png', dpi=300, bbox_inches='tight')
    plt.close()


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--config', required=True, help='Path to training configuration')
    parser.add_argument('--split', default='test', help='Data split to evaluate on')
    parser.add_argument('--output_dir', default='outputs/evaluation', help='Output directory')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set seed
    set_seed(config['seed'])
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    drawings_path = Path(config['data']['drawings_path'])
    drawings_loader = DrawingsDataLoader(drawings_path, seed=config['seed'])
    df = drawings_loader.create_dataframe()
    
    # Load splits
    splits_file = config['data']['splits_file']
    if Path(splits_file).exists():
        df = drawings_loader.load_splits(df, splits_file)
    else:
        raise FileNotFoundError(f"Splits file not found: {splits_file}")
    
    # Filter by split
    if args.split == 'test':
        test_df = df[df['split'] == 'test'].copy()
    else:
        # Use specific fold for validation
        fold = int(args.split.split('_')[-1]) if 'fold' in args.split else 0
        test_df = df[df['split'] == f'val_fold_{fold}'].copy()
    
    print(f"Evaluating on {len(test_df)} images from {test_df['subject_id'].nunique()} subjects")
    
    # Create test dataset and loader
    transforms = get_default_transforms()
    test_dataset = DrawingsDataset(test_df, transform=transforms['test'])
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Load model
    print(f"Loading model from {args.checkpoint}")
    model = load_model_from_checkpoint(args.checkpoint, config)
    
    # Evaluate
    print("Running evaluation...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = evaluate_model(model, test_loader, device)
    
    # Print results
    print(f"\n{'='*50}")
    print(f"Evaluation Results ({results['aggregation_type']})")
    print(f"{'='*50}")
    print(f"Samples: {results['n_samples']}")
    for metric, value in results['metrics'].items():
        print(f"{metric}: {value:.4f}")
    
    # Save results
    with open(output_dir / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create plots
    print("Creating evaluation plots...")
    create_evaluation_plots(results, output_dir)
    
    print(f"\n✓ Evaluation complete! Results saved to {output_dir}")


if __name__ == "__main__":
    main()