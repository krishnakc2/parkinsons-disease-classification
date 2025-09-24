"""
Main training script for Parkinson's disease classification.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any

import torch
import numpy as np
import pandas as pd
import yaml
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from sklearn.utils.class_weight import compute_class_weight

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.drawings_loader import DrawingsDataLoader, DrawingsDataset, get_default_transforms
from src.data.mri_loader import MRIDataLoader, MRIDataset, get_mri_transforms
from src.models.baseline_models import create_model
from src.models.fusion_models import create_fusion_model
from src.training.lightning_module import ParkinsonsLightningModule
from src.utils.reproducibility import set_seed


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_data(config: Dict[str, Any]) -> tuple:
    """Setup data loaders for training."""
    # Load drawings data
    drawings_path = Path(config['data']['drawings_path'])
    drawings_loader = DrawingsDataLoader(drawings_path, seed=config['seed'])
    
    # Create or load splits
    splits_file = config['data']['splits_file']
    if Path(splits_file).exists():
        print(f"Loading existing splits from {splits_file}")
        df = drawings_loader.create_dataframe()
        df = drawings_loader.load_splits(df, splits_file)
    else:
        print(f"Creating new splits and saving to {splits_file}")
        df = drawings_loader.create_dataframe()
        df = drawings_loader.create_subject_level_splits(df, n_folds=config['cv']['n_folds'])
        drawings_loader.save_splits(df, splits_file)
    
    return df, drawings_loader


def create_data_loaders(
    df: pd.DataFrame, 
    config: Dict[str, Any], 
    fold: int = 0
) -> tuple:
    """Create train/val data loaders for a specific fold."""
    
    # Get transforms
    transforms = get_default_transforms()
    
    # Filter by fold
    train_df = df[df['split'] == f'train_fold_{fold}'].copy()
    val_df = df[df['split'] == f'val_fold_{fold}'].copy()
    
    print(f"Fold {fold}: Train={len(train_df)} images, Val={len(val_df)} images")
    print(f"Train subjects: {train_df['subject_id'].nunique()}, Val subjects: {val_df['subject_id'].nunique()}")
    
    # Create datasets
    train_dataset = DrawingsDataset(
        train_df, 
        transform=transforms['train'],
        modality=config.get('modality', 'both')
    )
    
    val_dataset = DrawingsDataset(
        val_df, 
        transform=transforms['val'],
        modality=config.get('modality', 'both')
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    return train_loader, val_loader, train_dataset, val_dataset


def compute_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """Compute class weights for balanced training."""
    # Subject-level labels
    subject_labels = df.groupby('subject_id')['label'].first().values
    
    # Compute weights
    weights = compute_class_weight(
        'balanced',
        classes=np.unique(subject_labels),
        y=subject_labels
    )
    
    # Convert to tensor (only need positive class weight for BCEWithLogitsLoss)
    if len(weights) == 2:
        pos_weight = torch.tensor(weights[1] / weights[0], dtype=torch.float32)
        return pos_weight
    else:
        return None


def setup_logging(config: Dict[str, Any], fold: int) -> list:
    """Setup logging for training."""
    loggers = []
    
    # TensorBoard logger
    tb_logger = TensorBoardLogger(
        save_dir=config['paths']['log_dir'],
        name=f"{config['experiment_name']}_fold_{fold}",
        version=None
    )
    loggers.append(tb_logger)
    
    # Wandb logger (if enabled)
    if config.get('wandb', {}).get('enabled', False):
        wandb_logger = WandbLogger(
            project=config['wandb']['project'],
            name=f"{config['experiment_name']}_fold_{fold}",
            tags=config['wandb'].get('tags', []) + [f'fold_{fold}']
        )
        loggers.append(wandb_logger)
    
    return loggers


def setup_callbacks(config: Dict[str, Any], fold: int) -> list:
    """Setup training callbacks."""
    callbacks = []
    
    # Model checkpoint
    checkpoint_callback = ModelCheckpoint(
        dirpath=Path(config['paths']['checkpoint_dir']) / f"fold_{fold}",
        filename='{epoch:02d}-{val_auroc:.3f}',
        monitor=config['logging']['monitor'],
        mode=config['logging']['mode'],
        save_top_k=config['logging']['save_top_k'],
        save_last=True,
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # Early stopping
    early_stopping = EarlyStopping(
        monitor=config['training']['early_stopping_metric'],
        mode=config['training']['early_stopping_mode'],
        patience=config['training']['early_stopping_patience'],
        verbose=True
    )
    callbacks.append(early_stopping)
    
    # Learning rate monitor
    lr_monitor = LearningRateMonitor(logging_interval='step')
    callbacks.append(lr_monitor)
    
    return callbacks


def train_single_fold(
    config: Dict[str, Any], 
    df: pd.DataFrame, 
    fold: int
) -> Dict[str, float]:
    """Train model for a single fold."""
    
    print(f"\n{'='*50}")
    print(f"Training Fold {fold}")
    print(f"{'='*50}")
    
    # Set seed for this fold
    set_seed(config['seed'] + fold)
    
    # Create data loaders
    train_loader, val_loader, train_dataset, val_dataset = create_data_loaders(df, config, fold)
    
    # Compute class weights
    class_weights = compute_class_weights(df[df['split'].str.contains(f'fold_{fold}')])
    
    # Create model
    if config['model']['name'] in ['late_fusion', 'multimodal']:
        model = create_fusion_model(config['model'])
    else:
        model = create_model(config['model'])
    
    # Create Lightning module
    lightning_module = ParkinsonsLightningModule(
        model=model,
        config=config,
        class_weights=class_weights
    )
    
    # Setup logging and callbacks
    loggers = setup_logging(config, fold)
    callbacks = setup_callbacks(config, fold)
    
    # Create trainer
    trainer = pl.Trainer(
        max_epochs=config['training']['epochs'],
        accelerator=config['hardware']['accelerator'],
        devices=config['hardware']['devices'],
        precision=config['hardware']['precision'],
        logger=loggers,
        callbacks=callbacks,
        log_every_n_steps=config['logging']['log_every_n_steps'],
        val_check_interval=config['logging']['val_check_interval'],
        deterministic=True,
        enable_progress_bar=True
    )
    
    # Train
    trainer.fit(lightning_module, train_loader, val_loader)
    
    # Get best metrics
    best_metrics = {
        'val_auroc': lightning_module.best_val_auroc,
        'val_balanced_accuracy': lightning_module.best_val_balanced_acc,
        'best_checkpoint': trainer.checkpoint_callback.best_model_path
    }
    
    return best_metrics


def train_cross_validation(config: Dict[str, Any], df: pd.DataFrame) -> Dict[str, Any]:
    """Run full cross-validation training."""
    
    n_folds = config['cv']['n_folds']
    fold_results = {}
    
    for fold in range(n_folds):
        fold_metrics = train_single_fold(config, df, fold)
        fold_results[f'fold_{fold}'] = fold_metrics
        
        print(f"\nFold {fold} Results:")
        for metric, value in fold_metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
    
    # Aggregate results
    auroc_scores = [fold_results[f'fold_{i}']['val_auroc'] for i in range(n_folds)]
    balanced_acc_scores = [fold_results[f'fold_{i}']['val_balanced_accuracy'] for i in range(n_folds)]
    
    cv_results = {
        'fold_results': fold_results,
        'cv_auroc_mean': np.mean(auroc_scores),
        'cv_auroc_std': np.std(auroc_scores),
        'cv_balanced_acc_mean': np.mean(balanced_acc_scores),
        'cv_balanced_acc_std': np.std(balanced_acc_scores),
        'individual_auroc': auroc_scores,
        'individual_balanced_acc': balanced_acc_scores
    }
    
    # Save results
    output_dir = Path(config['paths']['output_dir'])
    output_dir.mkdir(exist_ok=True)
    
    with open(output_dir / f"cv_results_{config['experiment_name']}.json", 'w') as f:
        json.dump(cv_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Cross-Validation Results ({n_folds} folds)")
    print(f"{'='*60}")
    print(f"AUROC: {cv_results['cv_auroc_mean']:.4f} ± {cv_results['cv_auroc_std']:.4f}")
    print(f"Balanced Accuracy: {cv_results['cv_balanced_acc_mean']:.4f} ± {cv_results['cv_balanced_acc_std']:.4f}")
    
    return cv_results


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train Parkinson\'s disease classifier')
    parser.add_argument('--config', required=True, help='Path to configuration file')
    parser.add_argument('--fold', type=int, default=None, help='Train specific fold only')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set global seed
    set_seed(config['seed'])
    
    # Setup data
    df, drawings_loader = setup_data(config)
    
    # Create output directories
    for path_key in ['output_dir', 'log_dir', 'checkpoint_dir']:
        Path(config['paths'][path_key]).mkdir(parents=True, exist_ok=True)
    
    # Train
    if args.fold is not None:
        # Train single fold
        fold_metrics = train_single_fold(config, df, args.fold)
        print(f"Fold {args.fold} completed: {fold_metrics}")
    else:
        # Train all folds
        cv_results = train_cross_validation(config, df)
        print("Cross-validation training completed!")
        
        # Save final model configuration
        with open(Path(config['paths']['output_dir']) / 'final_config.yaml', 'w') as f:
            yaml.dump(config, f, indent=2)


if __name__ == "__main__":
    main()