"""
PyTorch Lightning module for training Parkinson's disease classifiers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
from torchmetrics import AUROC, AveragePrecision, Accuracy, F1Score
import numpy as np
from typing import Dict, List, Optional, Any
from sklearn.metrics import balanced_accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class ParkinsonsLightningModule(pl.LightningModule):
    """Lightning module for Parkinson's disease classification."""
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        class_weights: Optional[torch.Tensor] = None
    ):
        """
        Initialize Lightning module.
        
        Args:
            model: PyTorch model
            config: Training configuration
            class_weights: Class weights for loss balancing
        """
        super().__init__()
        
        self.model = model
        self.config = config
        self.save_hyperparameters(ignore=['model'])
        
        # Loss function
        if class_weights is not None:
            self.class_weights = class_weights
        else:
            self.class_weights = None
        
        self.loss_fn = self._get_loss_function()
        
        # Metrics
        self.train_auroc = AUROC(task='binary')
        self.val_auroc = AUROC(task='binary')
        self.test_auroc = AUROC(task='binary')
        
        self.train_auprc = AveragePrecision(task='binary')
        self.val_auprc = AveragePrecision(task='binary')
        self.test_auprc = AveragePrecision(task='binary')
        
        self.train_f1 = F1Score(task='binary')
        self.val_f1 = F1Score(task='binary')
        self.test_f1 = F1Score(task='binary')
        
        # For balanced accuracy calculation
        self.validation_step_outputs = []
        self.test_step_outputs = []
        
        # Track best metrics
        self.best_val_auroc = 0.0
        self.best_val_balanced_acc = 0.0
        
        # For interpretability
        self.attention_weights = []
        
    def _get_loss_function(self):
        """Get loss function based on config."""
        loss_config = self.config.get('loss', {})
        loss_name = loss_config.get('name', 'bce_with_logits')
        
        if loss_name == 'bce_with_logits':
            return nn.BCEWithLogitsLoss(
                pos_weight=self.class_weights if self.class_weights is not None else None
            )
        elif loss_name == 'focal':
            return self._focal_loss
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
    
    def _focal_loss(self, logits: torch.Tensor, targets: torch.Tensor, alpha: float = 1.0, gamma: float = 2.0):
        """Focal loss for handling class imbalance."""
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = alpha * (1 - pt) ** gamma * ce_loss
        return focal_loss.mean()
    
    def forward(self, x):
        """Forward pass."""
        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        """Training step."""
        if isinstance(batch, dict):
            # Handle multi-modal input
            if 'image' in batch:
                # Single modality
                logits = self.model(batch['image'])
            else:
                # Multi-modal
                inputs = {k: v for k, v in batch.items() if k not in ['label', 'subject_id', 'path', 'modality']}
                output = self.model(inputs)
                logits = output['logits'] if isinstance(output, dict) else output
            
            targets = batch['label']
        else:
            # Standard input
            inputs, targets = batch
            logits = self.model(inputs)
        
        # Handle model outputs
        if isinstance(logits, dict):
            logits = logits['logits']
        
        # Ensure correct shapes
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        targets = targets.float()
        
        # Loss calculation
        loss = self.loss_fn(logits, targets)
        
        # Metrics
        probs = torch.sigmoid(logits)
        self.train_auroc(probs, targets.int())
        self.train_auprc(probs, targets.int())
        self.train_f1(probs, targets.int())
        
        # Logging
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log('train/auroc', self.train_auroc, on_epoch=True)
        self.log('train/auprc', self.train_auprc, on_epoch=True)
        self.log('train/f1', self.train_f1, on_epoch=True)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        """Validation step."""
        if isinstance(batch, dict):
            if 'image' in batch:
                output = self.model(batch['image'])
            else:
                inputs = {k: v for k, v in batch.items() if k not in ['label', 'subject_id', 'path', 'modality']}
                output = self.model(inputs)
            
            targets = batch['label']
            subject_ids = batch.get('subject_id', [f'subj_{batch_idx}_{i}' for i in range(len(targets))])
        else:
            inputs, targets = batch
            output = self.model(inputs)
            subject_ids = [f'subj_{batch_idx}_{i}' for i in range(len(targets))]
        
        # Handle model outputs
        if isinstance(output, dict):
            logits = output['logits']
            # Store attention weights if available
            if 'attention_weights' in output:
                self.attention_weights.extend(output['attention_weights'].cpu().numpy())
        else:
            logits = output
        
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        targets = targets.float()
        
        # Loss and probabilities
        loss = self.loss_fn(logits, targets)
        probs = torch.sigmoid(logits)
        
        # Store for epoch-end calculations
        self.validation_step_outputs.append({
            'loss': loss,
            'probs': probs.cpu(),
            'targets': targets.cpu(),
            'subject_ids': subject_ids
        })
        
        # Metrics
        self.val_auroc(probs, targets.int())
        self.val_auprc(probs, targets.int())
        self.val_f1(probs, targets.int())
        
        return loss
    
    def on_validation_epoch_end(self):
        """End of validation epoch."""
        if not self.validation_step_outputs:
            return
        
        # Aggregate results
        all_probs = torch.cat([x['probs'] for x in self.validation_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.validation_step_outputs])
        all_subject_ids = [sid for x in self.validation_step_outputs for sid in x['subject_ids']]
        
        # Subject-level aggregation (average predictions per subject)
        subject_results = {}
        for prob, target, subject_id in zip(all_probs, all_targets, all_subject_ids):
            if subject_id not in subject_results:
                subject_results[subject_id] = {'probs': [], 'targets': []}
            subject_results[subject_id]['probs'].append(prob.item())
            subject_results[subject_id]['targets'].append(target.item())
        
        # Average predictions per subject
        subject_probs = []
        subject_targets = []
        for subject_id, data in subject_results.items():
            subject_probs.append(np.mean(data['probs']))
            subject_targets.append(int(np.round(np.mean(data['targets']))))  # Should be consistent
        
        subject_probs = np.array(subject_probs)
        subject_targets = np.array(subject_targets)
        
        # Subject-level balanced accuracy
        subject_preds = (subject_probs > 0.5).astype(int)
        balanced_acc = balanced_accuracy_score(subject_targets, subject_preds)
        
        # Sensitivity at 90% specificity
        sensitivity_at_90_spec = self._calculate_sensitivity_at_specificity(
            subject_targets, subject_probs, target_specificity=0.9
        )
        
        # Logging
        avg_loss = torch.stack([x['loss'] for x in self.validation_step_outputs]).mean()
        self.log('val/loss', avg_loss, prog_bar=True)
        self.log('val/auroc', self.val_auroc, prog_bar=True)
        self.log('val/auprc', self.val_auprc)
        self.log('val/f1', self.val_f1)
        self.log('val/balanced_accuracy', balanced_acc, prog_bar=True)
        self.log('val/sensitivity_at_90_specificity', sensitivity_at_90_spec)
        self.log('val/num_subjects', len(subject_results))
        
        # Track best metrics
        current_auroc = self.val_auroc.compute().item()
        if current_auroc > self.best_val_auroc:
            self.best_val_auroc = current_auroc
            self.log('val/best_auroc', self.best_val_auroc)
        
        if balanced_acc > self.best_val_balanced_acc:
            self.best_val_balanced_acc = balanced_acc
            self.log('val/best_balanced_accuracy', self.best_val_balanced_acc)
        
        # Clear for next epoch
        self.validation_step_outputs.clear()
    
    def test_step(self, batch, batch_idx):
        """Test step."""
        if isinstance(batch, dict):
            if 'image' in batch:
                output = self.model(batch['image'])
            else:
                inputs = {k: v for k, v in batch.items() if k not in ['label', 'subject_id', 'path', 'modality']}
                output = self.model(inputs)
            
            targets = batch['label']
            subject_ids = batch.get('subject_id', [f'subj_{batch_idx}_{i}' for i in range(len(targets))])
        else:
            inputs, targets = batch
            output = self.model(inputs)
            subject_ids = [f'subj_{batch_idx}_{i}' for i in range(len(targets))]
        
        if isinstance(output, dict):
            logits = output['logits']
        else:
            logits = output
        
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        targets = targets.float()
        
        loss = self.loss_fn(logits, targets)
        probs = torch.sigmoid(logits)
        
        # Store for epoch-end calculations
        self.test_step_outputs.append({
            'loss': loss,
            'probs': probs.cpu(),
            'targets': targets.cpu(),
            'subject_ids': subject_ids
        })
        
        # Metrics
        self.test_auroc(probs, targets.int())
        self.test_auprc(probs, targets.int())
        self.test_f1(probs, targets.int())
        
        return loss
    
    def on_test_epoch_end(self):
        """End of test epoch."""
        if not self.test_step_outputs:
            return
        
        # Same logic as validation
        all_probs = torch.cat([x['probs'] for x in self.test_step_outputs])
        all_targets = torch.cat([x['targets'] for x in self.test_step_outputs])
        all_subject_ids = [sid for x in self.test_step_outputs for sid in x['subject_ids']]
        
        # Subject-level aggregation
        subject_results = {}
        for prob, target, subject_id in zip(all_probs, all_targets, all_subject_ids):
            if subject_id not in subject_results:
                subject_results[subject_id] = {'probs': [], 'targets': []}
            subject_results[subject_id]['probs'].append(prob.item())
            subject_results[subject_id]['targets'].append(target.item())
        
        subject_probs = []
        subject_targets = []
        for subject_id, data in subject_results.items():
            subject_probs.append(np.mean(data['probs']))
            subject_targets.append(int(np.round(np.mean(data['targets']))))
        
        subject_probs = np.array(subject_probs)
        subject_targets = np.array(subject_targets)
        
        # Metrics
        subject_preds = (subject_probs > 0.5).astype(int)
        balanced_acc = balanced_accuracy_score(subject_targets, subject_preds)
        sensitivity_at_90_spec = self._calculate_sensitivity_at_specificity(
            subject_targets, subject_probs, target_specificity=0.9
        )
        
        # Logging
        avg_loss = torch.stack([x['loss'] for x in self.test_step_outputs]).mean()
        self.log('test/loss', avg_loss)
        self.log('test/auroc', self.test_auroc)
        self.log('test/auprc', self.test_auprc)
        self.log('test/f1', self.test_f1)
        self.log('test/balanced_accuracy', balanced_acc)
        self.log('test/sensitivity_at_90_specificity', sensitivity_at_90_spec)
        self.log('test/num_subjects', len(subject_results))
        
        # Save detailed results
        results = {
            'subject_ids': list(subject_results.keys()),
            'subject_probs': subject_probs.tolist(),
            'subject_targets': subject_targets.tolist(),
            'subject_preds': subject_preds.tolist(),
            'metrics': {
                'auroc': self.test_auroc.compute().item(),
                'auprc': self.test_auprc.compute().item(),
                'f1': self.test_f1.compute().item(),
                'balanced_accuracy': balanced_acc,
                'sensitivity_at_90_specificity': sensitivity_at_90_spec
            }
        }
        
        # Save to file
        import json
        output_dir = Path(self.config.get('paths', {}).get('output_dir', 'outputs'))
        output_dir.mkdir(exist_ok=True)
        
        with open(output_dir / 'test_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        self.test_step_outputs.clear()
    
    def _calculate_sensitivity_at_specificity(self, targets, probs, target_specificity=0.9):
        """Calculate sensitivity at specified specificity."""
        from sklearn.metrics import roc_curve
        
        fpr, tpr, thresholds = roc_curve(targets, probs)
        specificity = 1 - fpr
        
        # Find threshold closest to target specificity
        spec_diff = np.abs(specificity - target_specificity)
        best_idx = np.argmin(spec_diff)
        
        return tpr[best_idx]
    
    def configure_optimizers(self):
        """Configure optimizers and schedulers."""
        # Optimizer
        optimizer_config = self.config.get('training', {})
        optimizer = AdamW(
            self.parameters(),
            lr=optimizer_config.get('learning_rate', 0.001),
            weight_decay=optimizer_config.get('weight_decay', 0.0001)
        )
        
        # Scheduler
        scheduler_name = optimizer_config.get('scheduler', 'onecycle')
        
        if scheduler_name == 'onecycle':
            scheduler = OneCycleLR(
                optimizer,
                max_lr=optimizer_config.get('learning_rate', 0.001),
                total_steps=self.trainer.estimated_stepping_batches,
                pct_start=0.1,
                anneal_strategy='cos'
            )
            return {
                'optimizer': optimizer,
                'lr_scheduler': {
                    'scheduler': scheduler,
                    'interval': 'step'
                }
            }
        elif scheduler_name == 'cosine':
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=optimizer_config.get('epochs', 50),
                eta_min=optimizer_config.get('learning_rate', 0.001) * 0.01
            )
            return [optimizer], [scheduler]
        else:
            return optimizer
    
    def on_train_epoch_start(self):
        """Start of training epoch."""
        # Handle backbone freezing/unfreezing
        freeze_epochs = self.config.get('model', {}).get('freeze_backbone_epochs', 0)
        if self.current_epoch == freeze_epochs and hasattr(self.model, 'unfreeze_backbone'):
            self.model.unfreeze_backbone()
            print(f"Unfroze backbone at epoch {self.current_epoch}")


if __name__ == "__main__":
    print("Lightning module created successfully!")