"""
Model evaluation and comprehensive reporting.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
from dataclasses import dataclass
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    roc_auc_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.model_selection import StratifiedGroupKFold

from src.training.lightning_module import ParkinsonsLightningModule
from src.data.drawings_loader import DrawingsDataLoader
from src.utils.interpretability import create_interpretation_report
from src.utils.reproducibility import set_seed


@dataclass
class EvaluationResults:
    """Container for evaluation results."""
    auroc: float
    auprc: float
    balanced_accuracy: float
    sensitivity_at_90_specificity: float
    specificity_at_90_sensitivity: float
    best_threshold: float
    confusion_matrix: np.ndarray
    classification_report: Dict
    fold_results: List[Dict]
    predictions: np.ndarray
    probabilities: np.ndarray
    targets: np.ndarray


class ModelEvaluator:
    """Comprehensive model evaluation."""
    
    def __init__(self, device: str = 'auto'):
        """
        Initialize evaluator.
        
        Args:
            device: Device for evaluation ('auto', 'cpu', 'cuda')
        """
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
    
    def evaluate_single_model(
        self,
        model: torch.nn.Module,
        test_loader,
        subject_ids: Optional[List[str]] = None
    ) -> EvaluationResults:
        """
        Evaluate a single model.
        
        Args:
            model: Trained model
            test_loader: Test data loader
            subject_ids: Subject IDs for subject-level evaluation
            
        Returns:
            Evaluation results
        """
        model.eval()
        model.to(self.device)
        
        all_probs = []
        all_targets = []
        all_subjects = []
        
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if isinstance(batch, dict):
                    inputs = batch['image'].to(self.device)
                    targets = batch['label']
                    batch_subjects = batch.get('subject_id', [f'subj_{i}_{j}' for j in range(len(targets))])
                else:
                    inputs, targets = batch
                    inputs = inputs.to(self.device)
                    batch_subjects = [f'subj_{i}_{j}' for j in range(len(targets))]
                
                outputs = model(inputs)
                if isinstance(outputs, dict):
                    logits = outputs['logits']
                else:
                    logits = outputs
                
                probs = torch.sigmoid(logits).cpu().numpy()
                targets = targets.numpy()
                
                all_probs.extend(probs.flatten())
                all_targets.extend(targets.flatten())
                all_subjects.extend(batch_subjects)
        
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)
        
        # Subject-level aggregation if subject IDs provided
        if subject_ids is not None and len(set(all_subjects)) < len(all_subjects):
            # Group by subject and take mean probability
            df = pd.DataFrame({
                'subject_id': all_subjects,
                'probability': all_probs,
                'target': all_targets
            })
            
            # Subject-level aggregation
            subject_df = df.groupby('subject_id').agg({
                'probability': 'mean',
                'target': 'first'  # Target should be same for all samples from same subject
            }).reset_index()
            
            all_probs = subject_df['probability'].values
            all_targets = subject_df['target'].values
        
        # Calculate metrics
        return self._calculate_metrics(all_probs, all_targets)
    
    def evaluate_cross_validation(
        self,
        config_path: Path,
        data_dir: Path,
        output_dir: Path,
        n_folds: int = 5
    ) -> EvaluationResults:
        """
        Evaluate model using cross-validation.
        
        Args:
            config_path: Path to model configuration
            data_dir: Data directory
            output_dir: Output directory for results
            n_folds: Number of CV folds
            
        Returns:
            Aggregated evaluation results
        """
        import yaml
        
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        # Setup data loader
        data_loader = DrawingsDataLoader(
            data_dir=data_dir,
            config=config['data'],
            device=self.device
        )
        
        # Get all data for cross-validation
        full_dataset = data_loader.get_dataset(split='all')
        
        # Subject-level cross-validation
        subjects = list(set([data_loader._extract_subject_id(f) for f in full_dataset.image_paths]))
        subject_labels = []
        
        for subject in subjects:
            # Get label for this subject (assuming all samples from same subject have same label)
            subject_samples = [i for i, path in enumerate(full_dataset.image_paths) 
                             if data_loader._extract_subject_id(path) == subject]
            subject_labels.append(full_dataset.labels[subject_samples[0]])
        
        # Stratified group k-fold
        skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        fold_results = []
        all_fold_probs = []
        all_fold_targets = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(subjects, subject_labels, subjects)):
            print(f"Evaluating fold {fold + 1}/{n_folds}")
            
            # Get validation subjects
            val_subjects = [subjects[i] for i in val_idx]
            
            # Create validation dataset
            val_indices = [i for i, path in enumerate(full_dataset.image_paths)
                          if data_loader._extract_subject_id(path) in val_subjects]
            
            val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config['training']['batch_size'],
                shuffle=False,
                num_workers=config['training'].get('num_workers', 4)
            )
            
            # Load model checkpoint for this fold
            checkpoint_path = output_dir / f"fold_{fold}" / "best_model.ckpt"
            
            if not checkpoint_path.exists():
                print(f"Warning: Checkpoint not found for fold {fold}: {checkpoint_path}")
                continue
            
            # Load model
            model = ParkinsonsLightningModule.load_from_checkpoint(
                checkpoint_path,
                map_location=self.device
            )
            
            # Evaluate fold
            fold_result = self.evaluate_single_model(model.model, val_loader, val_subjects)
            fold_results.append({
                'fold': fold,
                'auroc': fold_result.auroc,
                'auprc': fold_result.auprc,
                'balanced_accuracy': fold_result.balanced_accuracy,
                'sensitivity_at_90_specificity': fold_result.sensitivity_at_90_specificity,
                'specificity_at_90_sensitivity': fold_result.specificity_at_90_sensitivity
            })
            
            all_fold_probs.extend(fold_result.probabilities)
            all_fold_targets.extend(fold_result.targets)
        
        # Aggregate results across folds
        all_fold_probs = np.array(all_fold_probs)
        all_fold_targets = np.array(all_fold_targets)
        
        overall_results = self._calculate_metrics(all_fold_probs, all_fold_targets)
        overall_results.fold_results = fold_results
        
        return overall_results
    
    def _calculate_metrics(
        self,
        probabilities: np.ndarray,
        targets: np.ndarray
    ) -> EvaluationResults:
        """Calculate all evaluation metrics."""
        
        # Basic metrics
        auroc = roc_auc_score(targets, probabilities)
        auprc = average_precision_score(targets, probabilities)
        
        # Find best threshold (Youden's J statistic)
        fpr, tpr, thresholds = roc_curve(targets, probabilities)
        j_scores = tpr - fpr
        best_threshold_idx = np.argmax(j_scores)
        best_threshold = thresholds[best_threshold_idx]
        
        # Predictions at best threshold
        predictions = (probabilities > best_threshold).astype(int)
        balanced_acc = balanced_accuracy_score(targets, predictions)
        
        # Sensitivity at 90% specificity
        specificity = 1 - fpr
        target_specificity = 0.9
        specific_idx = np.where(specificity >= target_specificity)[0]
        if len(specific_idx) > 0:
            sensitivity_at_90_specificity = tpr[specific_idx[-1]]
        else:
            sensitivity_at_90_specificity = 0.0
        
        # Specificity at 90% sensitivity
        target_sensitivity = 0.9
        sensitive_idx = np.where(tpr >= target_sensitivity)[0]
        if len(sensitive_idx) > 0:
            specificity_at_90_sensitivity = specificity[sensitive_idx[0]]
        else:
            specificity_at_90_sensitivity = 0.0
        
        # Confusion matrix and classification report
        cm = confusion_matrix(targets, predictions)
        class_report = classification_report(targets, predictions, output_dict=True)
        
        return EvaluationResults(
            auroc=auroc,
            auprc=auprc,
            balanced_accuracy=balanced_acc,
            sensitivity_at_90_specificity=sensitivity_at_90_specificity,
            specificity_at_90_sensitivity=specificity_at_90_sensitivity,
            best_threshold=best_threshold,
            confusion_matrix=cm,
            classification_report=class_report,
            fold_results=[],
            predictions=predictions,
            probabilities=probabilities,
            targets=targets
        )


class ReportGenerator:
    """Generate comprehensive evaluation reports."""
    
    def __init__(self, output_dir: Path):
        """
        Initialize report generator.
        
        Args:
            output_dir: Output directory for reports
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_model_card(
        self,
        model_name: str,
        results: EvaluationResults,
        config: Dict,
        additional_info: Dict = None
    ) -> Path:
        """
        Generate a comprehensive model card.
        
        Args:
            model_name: Name of the model
            results: Evaluation results
            config: Model configuration
            additional_info: Additional information to include
            
        Returns:
            Path to generated model card
        """
        
        card_path = self.output_dir / f"{model_name}_model_card.md"
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        card_content = f"""# Model Card: {model_name}

*Generated on: {timestamp}*

## Model Overview

**Model Type**: {config.get('model', {}).get('type', 'Unknown')}
**Task**: Parkinson's Disease Classification
**Input**: {'Medical Images' if 'mri' in model_name.lower() else 'Hand Drawings'}
**Output**: Binary classification (Healthy vs. Parkinson's Disease)

## Performance Metrics

### Overall Performance
- **AUROC**: {results.auroc:.4f}
- **AUPRC**: {results.auprc:.4f}
- **Balanced Accuracy**: {results.balanced_accuracy:.4f}
- **Best Threshold**: {results.best_threshold:.4f}

### Clinical Metrics
- **Sensitivity @ 90% Specificity**: {results.sensitivity_at_90_specificity:.4f}
- **Specificity @ 90% Sensitivity**: {results.specificity_at_90_sensitivity:.4f}

### Confusion Matrix
```
                 Predicted
Actual     Healthy    PD
Healthy    {results.confusion_matrix[0, 0]:6d}   {results.confusion_matrix[0, 1]:6d}
PD         {results.confusion_matrix[1, 0]:6d}   {results.confusion_matrix[1, 1]:6d}
```

"""
        
        # Add fold results if available
        if results.fold_results:
            card_content += "### Cross-Validation Results\n\n"
            fold_df = pd.DataFrame(results.fold_results)
            
            for metric in ['auroc', 'auprc', 'balanced_accuracy']:
                mean_val = fold_df[metric].mean()
                std_val = fold_df[metric].std()
                card_content += f"- **{metric.upper()}**: {mean_val:.4f} ± {std_val:.4f}\n"
            
            card_content += "\n#### Fold-wise Results\n\n"
            card_content += fold_df.to_markdown(index=False) + "\n\n"
        
        # Model configuration
        card_content += f"""## Model Configuration

```yaml
{yaml.dump(config, default_flow_style=False)}
```

## Training Details

- **Optimizer**: {config.get('training', {}).get('optimizer', 'Unknown')}
- **Learning Rate**: {config.get('training', {}).get('lr', 'Unknown')}
- **Batch Size**: {config.get('training', {}).get('batch_size', 'Unknown')}
- **Max Epochs**: {config.get('training', {}).get('max_epochs', 'Unknown')}

## Data Information

- **Training Set Size**: {config.get('data', {}).get('train_size', 'Unknown')}
- **Validation Strategy**: Subject-level cross-validation
- **Image Augmentations**: {config.get('data', {}).get('augmentations', 'Standard')}

## Clinical Interpretation

### Strengths
- Subject-level validation prevents data leakage
- Comprehensive evaluation metrics
- Interpretability features available

### Limitations
- Limited to specific drawing tasks
- Requires validation on larger cohorts
- Performance may vary across populations

## Ethical Considerations

- **Intended Use**: Research and screening tool only
- **Not for Clinical Diagnosis**: Requires physician oversight
- **Bias Considerations**: Evaluated on specific demographic
- **Privacy**: No personal information stored in model

## Contact

For questions about this model, please contact the research team.

---
*This model card was automatically generated.*
"""
        
        # Add additional information
        if additional_info:
            card_content += f"\n## Additional Information\n\n"
            for key, value in additional_info.items():
                card_content += f"- **{key}**: {value}\n"
        
        with open(card_path, 'w') as f:
            f.write(card_content)
        
        return card_path
    
    def generate_evaluation_plots(
        self,
        results: EvaluationResults,
        model_name: str
    ) -> List[Path]:
        """
        Generate evaluation plots.
        
        Args:
            results: Evaluation results
            model_name: Model name for plot titles
            
        Returns:
            List of generated plot paths
        """
        plot_paths = []
        
        # ROC Curve
        plt.figure(figsize=(10, 8))
        
        fpr, tpr, _ = roc_curve(results.targets, results.probabilities)
        plt.subplot(2, 2, 1)
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {results.auroc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name}: ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(results.targets, results.probabilities)
        plt.subplot(2, 2, 2)
        plt.plot(recall, precision, linewidth=2, label=f'PR (AUC = {results.auprc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{model_name}: Precision-Recall Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Prediction Distribution
        plt.subplot(2, 2, 3)
        healthy_probs = results.probabilities[results.targets == 0]
        pd_probs = results.probabilities[results.targets == 1]
        
        plt.hist(healthy_probs, alpha=0.7, bins=30, label='Healthy', density=True)
        plt.hist(pd_probs, alpha=0.7, bins=30, label="Parkinson's", density=True)
        plt.axvline(results.best_threshold, color='red', linestyle='--', 
                   label=f'Threshold = {results.best_threshold:.3f}')
        plt.xlabel('Prediction Probability')
        plt.ylabel('Density')
        plt.title(f'{model_name}: Prediction Distribution')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Confusion Matrix
        plt.subplot(2, 2, 4)
        sns.heatmap(results.confusion_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Healthy', "Parkinson's"],
                   yticklabels=['Healthy', "Parkinson's"])
        plt.title(f'{model_name}: Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.tight_layout()
        
        plot_path = self.output_dir / f"{model_name}_evaluation_plots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths.append(plot_path)
        
        # Cross-validation results if available
        if results.fold_results:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            fold_df = pd.DataFrame(results.fold_results)
            
            metrics = ['auroc', 'auprc', 'balanced_accuracy', 'sensitivity_at_90_specificity']
            titles = ['AUROC', 'AUPRC', 'Balanced Accuracy', 'Sensitivity @ 90% Spec']
            
            for i, (metric, title) in enumerate(zip(metrics, titles)):
                ax = axes[i // 2, i % 2]
                
                ax.bar(range(len(fold_df)), fold_df[metric], alpha=0.7)
                ax.axhline(fold_df[metric].mean(), color='red', linestyle='--', 
                          label=f'Mean: {fold_df[metric].mean():.3f}')
                ax.set_xlabel('Fold')
                ax.set_ylabel(title)
                ax.set_title(f'{model_name}: {title} by Fold')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            cv_plot_path = self.output_dir / f"{model_name}_cv_results.png"
            plt.savefig(cv_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths.append(cv_plot_path)
        
        return plot_paths
    
    def generate_comparison_report(
        self,
        model_results: Dict[str, EvaluationResults],
        save_path: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Generate comparison report across models.
        
        Args:
            model_results: Dictionary mapping model names to results
            save_path: Path to save comparison table
            
        Returns:
            Comparison DataFrame
        """
        
        comparison_data = []
        
        for model_name, results in model_results.items():
            row = {
                'Model': model_name,
                'AUROC': f"{results.auroc:.4f}",
                'AUPRC': f"{results.auprc:.4f}",
                'Balanced Accuracy': f"{results.balanced_accuracy:.4f}",
                'Sens @ 90% Spec': f"{results.sensitivity_at_90_specificity:.4f}",
                'Spec @ 90% Sens': f"{results.specificity_at_90_sensitivity:.4f}",
                'Best Threshold': f"{results.best_threshold:.4f}"
            }
            
            # Add CV statistics if available
            if results.fold_results:
                fold_df = pd.DataFrame(results.fold_results)
                row['AUROC'] += f" ± {fold_df['auroc'].std():.4f}"
                row['AUPRC'] += f" ± {fold_df['auprc'].std():.4f}"
                row['Balanced Accuracy'] += f" ± {fold_df['balanced_accuracy'].std():.4f}"
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        if save_path:
            comparison_df.to_csv(save_path, index=False)
            
            # Also create a formatted table
            markdown_path = save_path.with_suffix('.md')
            with open(markdown_path, 'w') as f:
                f.write("# Model Comparison\n\n")
                f.write(comparison_df.to_markdown(index=False))
                f.write("\n\n---\n")
                f.write(f"*Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n")
        
        return comparison_df


def run_comprehensive_evaluation(
    config_dir: Path,
    data_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path
):
    """
    Run comprehensive evaluation of all models.
    
    Args:
        config_dir: Directory containing model configs
        data_dir: Data directory
        checkpoint_dir: Directory with model checkpoints
        output_dir: Output directory for results
    """
    
    set_seed(42)
    output_dir.mkdir(exist_ok=True)
    
    evaluator = ModelEvaluator()
    report_generator = ReportGenerator(output_dir)
    
    # Find all config files
    config_files = list(config_dir.glob("*.yaml"))
    
    all_results = {}
    
    for config_file in config_files:
        model_name = config_file.stem
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print(f"{'='*50}")
        
        try:
            # Load config
            import yaml
            with open(config_file) as f:
                config = yaml.safe_load(f)
            
            # Run evaluation
            results = evaluator.evaluate_cross_validation(
                config_path=config_file,
                data_dir=data_dir,
                output_dir=checkpoint_dir / model_name,
                n_folds=5
            )
            
            all_results[model_name] = results
            
            # Generate model card
            card_path = report_generator.generate_model_card(
                model_name=model_name,
                results=results,
                config=config
            )
            print(f"Model card saved: {card_path}")
            
            # Generate plots
            plot_paths = report_generator.generate_evaluation_plots(
                results=results,
                model_name=model_name
            )
            print(f"Plots saved: {plot_paths}")
            
            # Generate interpretation report
            if any(keyword in model_name.lower() for keyword in ['drawing', 'baseline']):
                model_type = 'drawings'
            elif 'mil' in model_name.lower():
                model_type = 'mri_mil'
            else:
                model_type = 'fusion'
            
            try:
                # Load best model for interpretation
                best_checkpoint = checkpoint_dir / model_name / "fold_0" / "best_model.ckpt"
                if best_checkpoint.exists():
                    model = ParkinsonsLightningModule.load_from_checkpoint(best_checkpoint)
                    
                    # Create test loader (using fold 0 test set as example)
                    data_loader = DrawingsDataLoader(
                        data_dir=data_dir,
                        config=config['data']
                    )
                    test_loader = data_loader.get_dataloader('test')
                    
                    interpretation_results = create_interpretation_report(
                        model=model.model,
                        test_loader=test_loader,
                        output_dir=output_dir / f"{model_name}_interpretation",
                        model_type=model_type
                    )
                    print(f"Interpretation report saved for {model_name}")
            
            except Exception as e:
                print(f"Warning: Could not generate interpretation report for {model_name}: {e}")
        
        except Exception as e:
            print(f"Error evaluating {model_name}: {e}")
            continue
    
    # Generate comparison report
    if all_results:
        comparison_df = report_generator.generate_comparison_report(
            model_results=all_results,
            save_path=output_dir / "model_comparison.csv"
        )
        
        print(f"\n{'='*50}")
        print("Model Comparison")
        print(f"{'='*50}")
        print(comparison_df.to_string(index=False))
        
        # Save comprehensive results
        results_summary = {
            'evaluation_date': datetime.now().isoformat(),
            'models_evaluated': list(all_results.keys()),
            'best_model': max(all_results.items(), key=lambda x: x[1].auroc)[0],
            'comparison_table': comparison_df.to_dict('records')
        }
        
        with open(output_dir / "evaluation_summary.json", 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
    
    print(f"\nComprehensive evaluation complete! Results saved to: {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Comprehensive model evaluation")
    parser.add_argument("--config_dir", type=Path, required=True,
                       help="Directory containing model configs")
    parser.add_argument("--data_dir", type=Path, required=True,
                       help="Data directory")
    parser.add_argument("--checkpoint_dir", type=Path, required=True,
                       help="Directory with model checkpoints")
    parser.add_argument("--output_dir", type=Path, required=True,
                       help="Output directory for results")
    
    args = parser.parse_args()
    
    run_comprehensive_evaluation(
        config_dir=args.config_dir,
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir
    )