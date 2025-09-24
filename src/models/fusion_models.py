"""
Late fusion model combining MRI and drawings modalities.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from .baseline_models import DrawingsClassifier, AttentionMIL


class LateFusionClassifier(nn.Module):
    """Late fusion classifier combining multiple modalities."""
    
    def __init__(
        self,
        modality_configs: Dict,
        fusion_dim: int = 256,
        num_classes: int = 1,
        dropout: float = 0.4,
        fusion_strategy: str = "concat"  # "concat", "weighted_sum", "attention"
    ):
        """
        Initialize late fusion classifier.
        
        Args:
            modality_configs: Dict with modality-specific configurations
            fusion_dim: Dimension for fusion layer
            num_classes: Number of output classes
            dropout: Dropout rate
            fusion_strategy: Strategy for combining modalities
        """
        super().__init__()
        
        self.modality_configs = modality_configs
        self.fusion_strategy = fusion_strategy
        self.modalities = list(modality_configs.keys())
        
        # Create modality-specific feature extractors
        self.modality_extractors = nn.ModuleDict()
        feature_dims = {}
        
        for modality, config in modality_configs.items():
            if modality == "drawings":
                extractor = DrawingsClassifier(
                    model_name=config.get('backbone', 'efficientnet_b3'),
                    num_classes=0,  # No classifier, just features
                    pretrained=True,
                    dropout=config.get('dropout', 0.2)
                )
                # Replace classifier with feature projection
                with torch.no_grad():
                    dummy_input = torch.randn(1, 3, 224, 224)
                    features = extractor.get_features(dummy_input)
                    feature_dims[modality] = features.shape[1]
                
                # Add feature projection
                extractor.feature_projection = nn.Sequential(
                    nn.Linear(feature_dims[modality], config.get('feature_dim', 512)),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
                
            elif modality == "mri":
                extractor = AttentionMIL(
                    backbone=config.get('backbone', 'resnet50'),
                    feature_dim=config.get('feature_dim', 512),
                    attention_dim=config.get('attention_dim', 128),
                    num_classes=0,  # No classifier, just features
                    dropout=config.get('dropout', 0.3)
                )
                feature_dims[modality] = config.get('feature_dim', 512)
                
            else:
                raise ValueError(f"Unknown modality: {modality}")
            
            self.modality_extractors[modality] = extractor
        
        # Fusion layer
        if fusion_strategy == "concat":
            total_feature_dim = sum(feature_dims.values())
            self.fusion_layer = nn.Sequential(
                nn.Linear(total_feature_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            final_dim = fusion_dim // 2
            
        elif fusion_strategy == "weighted_sum":
            # All features must have same dimension
            assert len(set(feature_dims.values())) == 1, "All modalities must have same feature dim for weighted sum"
            common_dim = list(feature_dims.values())[0]
            
            self.fusion_weights = nn.Parameter(torch.ones(len(self.modalities)))
            self.fusion_layer = nn.Sequential(
                nn.Linear(common_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            final_dim = fusion_dim
            
        elif fusion_strategy == "attention":
            # Cross-modal attention
            common_dim = max(feature_dims.values())
            
            # Project all features to common dimension
            self.feature_projections = nn.ModuleDict()
            for modality, dim in feature_dims.items():
                if dim != common_dim:
                    self.feature_projections[modality] = nn.Linear(dim, common_dim)
            
            # Attention mechanism
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=common_dim,
                num_heads=8,
                dropout=dropout,
                batch_first=True
            )
            
            self.fusion_layer = nn.Sequential(
                nn.Linear(common_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            final_dim = fusion_dim
            
        else:
            raise ValueError(f"Unknown fusion strategy: {fusion_strategy}")
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(final_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        
        # Temperature scaling for calibration
        self.temperature = nn.Parameter(torch.ones(1))
    
    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            inputs: Dict with modality names as keys and tensors as values
            
        Returns:
            Dict with logits and intermediate outputs
        """
        modality_features = {}
        modality_outputs = {}
        
        # Extract features from each modality
        for modality in self.modalities:
            if modality not in inputs:
                raise ValueError(f"Missing input for modality: {modality}")
            
            x = inputs[modality]
            
            if modality == "drawings":
                features = self.modality_extractors[modality].get_features(x)
                if hasattr(self.modality_extractors[modality], 'feature_projection'):
                    features = self.modality_extractors[modality].feature_projection(features)
                modality_features[modality] = features
                
            elif modality == "mri":
                output = self.modality_extractors[modality](x)
                if isinstance(output, dict):
                    # MIL model returns dict
                    features = output['slice_features'].mean(dim=1)  # Average over slices
                    modality_outputs[modality] = output
                else:
                    features = output
                modality_features[modality] = features
        
        # Fuse modalities
        if self.fusion_strategy == "concat":
            fused_features = torch.cat(list(modality_features.values()), dim=1)
            
        elif self.fusion_strategy == "weighted_sum":
            # Normalize weights
            weights = torch.softmax(self.fusion_weights, dim=0)
            
            # Weighted sum
            weighted_features = []
            for i, modality in enumerate(self.modalities):
                weighted_features.append(weights[i] * modality_features[modality])
            fused_features = torch.stack(weighted_features, dim=0).sum(dim=0)
            
        elif self.fusion_strategy == "attention":
            # Project features to common dimension
            projected_features = []
            for modality in self.modalities:
                features = modality_features[modality]
                if modality in self.feature_projections:
                    features = self.feature_projections[modality](features)
                projected_features.append(features.unsqueeze(1))  # Add sequence dimension
            
            # Stack for attention: [batch, num_modalities, feature_dim]
            stacked_features = torch.cat(projected_features, dim=1)
            
            # Self-attention across modalities
            attended_features, attention_weights = self.cross_attention(
                stacked_features, stacked_features, stacked_features
            )
            
            # Average across modalities
            fused_features = attended_features.mean(dim=1)
        
        # Apply fusion layer
        fused_features = self.fusion_layer(fused_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        # Temperature scaling
        scaled_logits = logits / self.temperature
        
        result = {
            'logits': scaled_logits,
            'raw_logits': logits,
            'modality_features': modality_features,
            'fused_features': fused_features,
            'temperature': self.temperature
        }
        
        # Add modality-specific outputs
        result.update(modality_outputs)
        
        return result
    
    def freeze_modality_extractors(self):
        """Freeze parameters of modality extractors."""
        for extractor in self.modality_extractors.values():
            for param in extractor.parameters():
                param.requires_grad = False
    
    def unfreeze_modality_extractors(self):
        """Unfreeze parameters of modality extractors."""
        for extractor in self.modality_extractors.values():
            for param in extractor.parameters():
                param.requires_grad = True
    
    def load_pretrained_extractors(self, checkpoints: Dict[str, str]):
        """Load pretrained weights for modality extractors."""
        for modality, checkpoint_path in checkpoints.items():
            if modality in self.modality_extractors:
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                # Handle different checkpoint formats
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # Remove 'model.' prefix if present
                cleaned_state_dict = {}
                for key, value in state_dict.items():
                    if key.startswith('model.'):
                        cleaned_state_dict[key[6:]] = value
                    else:
                        cleaned_state_dict[key] = value
                
                # Load with strict=False to handle missing keys
                self.modality_extractors[modality].load_state_dict(
                    cleaned_state_dict, strict=False
                )
                print(f"Loaded pretrained weights for {modality} from {checkpoint_path}")


class EnsembleClassifier(nn.Module):
    """Ensemble of multiple models for robust predictions."""
    
    def __init__(self, models: List[nn.Module], ensemble_strategy: str = "average"):
        """
        Initialize ensemble classifier.
        
        Args:
            models: List of trained models
            ensemble_strategy: Strategy for combining predictions ("average", "weighted", "stacking")
        """
        super().__init__()
        
        self.models = nn.ModuleList(models)
        self.ensemble_strategy = ensemble_strategy
        self.num_models = len(models)
        
        if ensemble_strategy == "weighted":
            self.weights = nn.Parameter(torch.ones(self.num_models))
        elif ensemble_strategy == "stacking":
            # Meta-learner for stacking
            self.meta_learner = nn.Sequential(
                nn.Linear(self.num_models, 64),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(64, 1)
            )
    
    def forward(self, *args, **kwargs) -> torch.Tensor:
        """Forward pass through ensemble."""
        predictions = []
        
        # Get predictions from all models
        for model in self.models:
            with torch.no_grad():
                pred = model(*args, **kwargs)
                if isinstance(pred, dict):
                    pred = pred['logits']
                predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=1)  # [batch, num_models, 1]
        
        # Combine predictions
        if self.ensemble_strategy == "average":
            output = predictions.mean(dim=1)
            
        elif self.ensemble_strategy == "weighted":
            weights = torch.softmax(self.weights, dim=0)
            output = (predictions * weights.view(1, -1, 1)).sum(dim=1)
            
        elif self.ensemble_strategy == "stacking":
            # Use meta-learner
            flat_predictions = predictions.squeeze(-1)  # [batch, num_models]
            output = self.meta_learner(flat_predictions)
            
        return output


def create_fusion_model(config: Dict) -> LateFusionClassifier:
    """Factory function to create fusion models."""
    return LateFusionClassifier(
        modality_configs=config['modality_configs'],
        fusion_dim=config.get('fusion_dim', 256),
        num_classes=config.get('num_classes', 1),
        dropout=config.get('dropout', 0.4),
        fusion_strategy=config.get('fusion_strategy', 'concat')
    )


if __name__ == "__main__":
    # Test fusion model creation
    print("Testing fusion model creation...")
    
    config = {
        'modality_configs': {
            'drawings': {'backbone': 'efficientnet_b3', 'feature_dim': 512},
            'mri': {'backbone': 'resnet50', 'feature_dim': 512}
        },
        'fusion_dim': 256,
        'num_classes': 1,
        'fusion_strategy': 'concat'
    }
    
    try:
        model = create_fusion_model(config)
        print(f"✓ Fusion model created: {model.__class__.__name__}")
        print(f"  Modalities: {model.modalities}")
        print(f"  Fusion strategy: {model.fusion_strategy}")
    except Exception as e:
        print(f"Error creating fusion model: {e}")
    
    print("Fusion model test complete!")