"""
Interpretability utilities for model analysis.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import cv2
from PIL import Image

try:
    from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False
    print("Warning: pytorch_grad_cam not available. Install with: pip install grad-cam")


class GradCAMVisualizer:
    """Grad-CAM visualization for CNN models."""
    
    def __init__(self, model: nn.Module, target_layers: List[str] = None):
        """
        Initialize Grad-CAM visualizer.
        
        Args:
            model: Trained model
            target_layers: List of layer names to visualize
        """
        self.model = model
        self.model.eval()
        
        if not GRADCAM_AVAILABLE:
            raise ImportError("pytorch_grad_cam not available")
        
        # Auto-detect target layers if not provided
        if target_layers is None:
            target_layers = self._auto_detect_target_layers()
        
        self.target_layers = [self._get_layer_by_name(name) for name in target_layers]
        
        # Initialize Grad-CAM
        self.grad_cam = GradCAM(
            model=model,
            target_layers=self.target_layers,
            use_cuda=torch.cuda.is_available()
        )
    
    def _auto_detect_target_layers(self) -> List[str]:
        """Auto-detect suitable layers for visualization."""
        target_layers = []
        
        # Look for common layer patterns
        for name, module in self.model.named_modules():
            if any(pattern in name.lower() for pattern in ['conv', 'block', 'layer']):
                if isinstance(module, (nn.Conv2d, nn.BatchNorm2d)):
                    target_layers.append(name)
        
        # Take the last few convolutional layers
        return target_layers[-3:] if len(target_layers) >= 3 else target_layers
    
    def _get_layer_by_name(self, layer_name: str) -> nn.Module:
        """Get layer by name from model."""
        parts = layer_name.split('.')
        layer = self.model
        for part in parts:
            layer = getattr(layer, part)
        return layer
    
    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: int = None,
        save_path: Optional[Path] = None
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor [C, H, W]
            target_class: Target class for visualization
            save_path: Path to save visualization
            
        Returns:
            Heatmap as numpy array
        """
        # Prepare input
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension
        
        # Target for Grad-CAM
        targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
        
        # Generate heatmap
        heatmap = self.grad_cam(input_tensor=input_tensor, targets=targets)
        heatmap = heatmap[0]  # Remove batch dimension
        
        return heatmap
    
    def visualize_batch(
        self,
        batch: Dict[str, torch.Tensor],
        num_samples: int = 4,
        save_dir: Optional[Path] = None
    ) -> List[np.ndarray]:
        """
        Visualize Grad-CAM for a batch of images.
        
        Args:
            batch: Batch containing images and labels
            num_samples: Number of samples to visualize
            save_dir: Directory to save visualizations
            
        Returns:
            List of visualization arrays
        """
        images = batch['image'][:num_samples]
        labels = batch['label'][:num_samples]
        
        visualizations = []
        
        for i, (img, label) in enumerate(zip(images, labels)):
            # Generate heatmap
            heatmap = self.generate_heatmap(img, target_class=int(label))
            
            # Convert image to numpy for visualization
            img_np = img.permute(1, 2, 0).cpu().numpy()
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())  # Normalize
            
            # Overlay heatmap on image
            if img_np.shape[-1] == 1:  # Grayscale
                img_np = np.repeat(img_np, 3, axis=-1)
            
            cam_image = show_cam_on_image(img_np, heatmap, use_rgb=True)
            visualizations.append(cam_image)
            
            # Save if directory provided
            if save_dir is not None:
                save_dir.mkdir(exist_ok=True)
                plt.figure(figsize=(12, 4))
                
                plt.subplot(1, 3, 1)
                plt.imshow(img_np)
                plt.title(f'Original (Label: {int(label)})')
                plt.axis('off')
                
                plt.subplot(1, 3, 2)
                plt.imshow(heatmap, cmap='jet')
                plt.title('Grad-CAM Heatmap')
                plt.axis('off')
                
                plt.subplot(1, 3, 3)
                plt.imshow(cam_image)
                plt.title('Overlay')
                plt.axis('off')
                
                plt.tight_layout()
                plt.savefig(save_dir / f'gradcam_sample_{i}.png', dpi=300, bbox_inches='tight')
                plt.close()
        
        return visualizations


class AttentionVisualizer:
    """Visualizer for attention-based models (MIL)."""
    
    def __init__(self, model: nn.Module):
        """
        Initialize attention visualizer.
        
        Args:
            model: Attention-based model (e.g., MIL model)
        """
        self.model = model
        self.model.eval()
    
    def visualize_attention_weights(
        self,
        input_tensor: torch.Tensor,
        slice_indices: Optional[List[int]] = None,
        save_path: Optional[Path] = None
    ) -> Dict[str, Any]:
        """
        Visualize attention weights for MIL model.
        
        Args:
            input_tensor: Input tensor [batch_size, num_slices, C, H, W]
            slice_indices: Indices of slices to visualize
            save_path: Path to save visualization
            
        Returns:
            Dict with attention weights and visualizations
        """
        with torch.no_grad():
            output = self.model(input_tensor)
            
            if isinstance(output, dict) and 'attention_weights' in output:
                attention_weights = output['attention_weights'][0].cpu().numpy()  # First sample
                logits = output['logits'][0].cpu().numpy()
                prediction = torch.sigmoid(output['logits'][0]).cpu().numpy()
            else:
                raise ValueError("Model does not output attention weights")
        
        num_slices = len(attention_weights)
        
        # Get top attended slices
        top_indices = np.argsort(attention_weights)[-5:][::-1]  # Top 5
        
        # Prepare visualization
        if slice_indices is None:
            slice_indices = top_indices
        
        # Create visualization
        if save_path is not None:
            fig, axes = plt.subplots(2, len(slice_indices), figsize=(4*len(slice_indices), 8))
            if len(slice_indices) == 1:
                axes = axes[:, np.newaxis]
            
            for i, slice_idx in enumerate(slice_indices):
                # Original slice
                slice_img = input_tensor[0, slice_idx].permute(1, 2, 0).cpu().numpy()
                if slice_img.shape[-1] == 1:
                    slice_img = slice_img.squeeze(-1)
                
                axes[0, i].imshow(slice_img, cmap='gray' if len(slice_img.shape) == 2 else None)
                axes[0, i].set_title(f'Slice {slice_idx}\nWeight: {attention_weights[slice_idx]:.3f}')
                axes[0, i].axis('off')
                
                # Attention weight bar
                axes[1, i].bar(['Attention'], [attention_weights[slice_idx]], 
                              color='red' if slice_idx in top_indices else 'blue', alpha=0.7)
                axes[1, i].set_ylim(0, max(attention_weights) * 1.1)
                axes[1, i].set_ylabel('Weight')
            
            plt.suptitle(f'MIL Attention Visualization\nPrediction: {prediction:.3f}')
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        
        # Attention summary plot
        if save_path is not None:
            fig, ax = plt.subplots(1, 1, figsize=(12, 6))
            
            slice_numbers = range(num_slices)
            bars = ax.bar(slice_numbers, attention_weights, alpha=0.7)
            
            # Highlight top slices
            for idx in top_indices:
                bars[idx].set_color('red')
            
            ax.set_xlabel('Slice Index')
            ax.set_ylabel('Attention Weight')
            ax.set_title(f'Attention Weights Distribution\nPrediction: {prediction:.3f}')
            ax.grid(True, alpha=0.3)
            
            # Add threshold line
            threshold = np.mean(attention_weights) + np.std(attention_weights)
            ax.axhline(threshold, color='orange', linestyle='--', 
                      label=f'Mean + Std: {threshold:.3f}')
            ax.legend()
            
            plt.tight_layout()
            save_dir = save_path.parent if hasattr(save_path, 'parent') else Path('.')
            plt.savefig(save_dir / 'attention_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        return {
            'attention_weights': attention_weights,
            'top_slice_indices': top_indices,
            'prediction': prediction,
            'logits': logits
        }


class FeatureVisualizer:
    """Visualizer for feature analysis and model interpretation."""
    
    @staticmethod
    def plot_feature_importance(
        feature_names: List[str],
        importance_scores: np.ndarray,
        title: str = "Feature Importance",
        save_path: Optional[Path] = None
    ):
        """Plot feature importance scores."""
        
        # Sort by importance
        sorted_indices = np.argsort(importance_scores)[::-1]
        sorted_names = [feature_names[i] for i in sorted_indices]
        sorted_scores = importance_scores[sorted_indices]
        
        plt.figure(figsize=(10, max(6, len(feature_names) * 0.3)))
        
        bars = plt.barh(range(len(sorted_names)), sorted_scores, alpha=0.8)
        plt.yticks(range(len(sorted_names)), sorted_names)
        plt.xlabel('Importance Score')
        plt.title(title)
        plt.grid(True, alpha=0.3, axis='x')
        
        # Color bars by importance
        max_score = max(sorted_scores)
        for bar, score in zip(bars, sorted_scores):
            bar.set_color(plt.cm.viridis(score / max_score))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix_detailed(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: List[str] = None,
        save_path: Optional[Path] = None
    ):
        """Plot detailed confusion matrix with metrics."""
        
        from sklearn.metrics import confusion_matrix, classification_report
        
        if class_names is None:
            class_names = ['Healthy', "Parkinson's"]
        
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Confusion matrix
        ax = axes[0]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=class_names, yticklabels=class_names)
        ax.set_title('Confusion Matrix')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        # Add percentages
        total = cm.sum()
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                percentage = cm[i, j] / total * 100
                ax.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                       ha='center', va='center', fontsize=10)
        
        # Metrics table
        ax = axes[1]
        ax.axis('off')
        
        metrics_data = []
        for class_name in class_names:
            class_key = '0' if class_name == 'Healthy' else '1'
            if class_key in report:
                metrics_data.append([
                    class_name,
                    f"{report[class_key]['precision']:.3f}",
                    f"{report[class_key]['recall']:.3f}",
                    f"{report[class_key]['f1-score']:.3f}",
                    str(report[class_key]['support'])
                ])
        
        # Add overall metrics
        metrics_data.append([
            'Overall',
            f"{report['macro avg']['precision']:.3f}",
            f"{report['macro avg']['recall']:.3f}",
            f"{report['macro avg']['f1-score']:.3f}",
            str(report['macro avg']['support'])
        ])
        
        table = ax.table(cellText=metrics_data,
                        colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
                        cellLoc='center',
                        loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1.2, 1.5)
        ax.set_title('Classification Metrics', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def create_interpretation_report(
    model: nn.Module,
    test_loader,
    output_dir: Path,
    model_type: str = "drawings"
) -> Dict[str, Any]:
    """
    Create comprehensive interpretation report.
    
    Args:
        model: Trained model
        test_loader: Test data loader
        output_dir: Output directory for reports
        model_type: Type of model ("drawings", "mri_mil", "fusion")
        
    Returns:
        Interpretation results
    """
    output_dir.mkdir(exist_ok=True)
    
    results = {}
    
    # Get a few test samples
    sample_batch = next(iter(test_loader))
    
    if model_type == "drawings" and GRADCAM_AVAILABLE:
        # Grad-CAM for drawings model
        print("Generating Grad-CAM visualizations...")
        gradcam_viz = GradCAMVisualizer(model)
        gradcam_results = gradcam_viz.visualize_batch(
            sample_batch,
            num_samples=4,
            save_dir=output_dir / "gradcam"
        )
        results['gradcam'] = gradcam_results
    
    elif model_type == "mri_mil":
        # Attention visualization for MIL
        print("Generating attention visualizations...")
        attention_viz = AttentionVisualizer(model)
        
        for i in range(min(3, len(sample_batch['image']))):
            attention_results = attention_viz.visualize_attention_weights(
                sample_batch['image'][i:i+1],
                save_path=output_dir / f"attention_sample_{i}.png"
            )
        
        results['attention'] = attention_results
    
    # Prediction analysis
    print("Analyzing predictions...")
    model.eval()
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, dict):
                inputs = batch['image']
                targets = batch['label']
            else:
                inputs, targets = batch
            
            outputs = model(inputs)
            if isinstance(outputs, dict):
                logits = outputs['logits']
            else:
                logits = outputs
            
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.flatten())
            all_targets.extend(targets.numpy().flatten())
    
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs > 0.5).astype(int)
    
    # Create detailed confusion matrix
    FeatureVisualizer.plot_confusion_matrix_detailed(
        all_targets, all_preds,
        save_path=output_dir / "detailed_confusion_matrix.png"
    )
    
    results['predictions'] = {
        'probabilities': all_probs.tolist(),
        'targets': all_targets.tolist(),
        'predictions': all_preds.tolist()
    }
    
    # Save results
    with open(output_dir / "interpretation_results.json", 'w') as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"Interpretation report saved to {output_dir}")
    return results


if __name__ == "__main__":
    print("Interpretability utilities ready!")
    print(f"Grad-CAM available: {GRADCAM_AVAILABLE}")
    
    if not GRADCAM_AVAILABLE:
        print("To enable Grad-CAM visualization, install: pip install grad-cam")