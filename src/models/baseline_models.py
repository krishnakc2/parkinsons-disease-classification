"""
Baseline model for drawings classification using pre-trained CNN.
"""

import torch
import torch.nn as nn
import timm
from typing import Dict, Optional


class DrawingsClassifier(nn.Module):
    """2D CNN classifier for spiral/wave drawings."""
    
    def __init__(
        self,
        model_name: str = "efficientnet_b3",
        num_classes: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2,
        freeze_backbone: bool = False
    ):
        """
        Initialize drawings classifier.
        
        Args:
            model_name: Backbone model name (from timm)
            num_classes: Number of output classes
            pretrained: Use pretrained weights
            dropout: Dropout rate
            freeze_backbone: Whether to freeze backbone initially
        """
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Create backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier head
            global_pool=""  # Remove global pooling
        )
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if features.dim() > 2:
                features = nn.AdaptiveAvgPool2d(1)(features).flatten(1)
            feature_dim = features.shape[1]
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
        
        # Freeze backbone if requested
        if freeze_backbone:
            self.freeze_backbone()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        features = self.backbone(x)
        
        # Ensure proper shape for classifier
        if features.dim() > 2:
            features = nn.AdaptiveAvgPool2d(1)(features)
        
        features = features.flatten(1)
        logits = self.classifier(features)
        
        return logits
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features (for fusion or analysis)."""
        features = self.backbone(x)
        if features.dim() > 2:
            features = nn.AdaptiveAvgPool2d(1)(features)
        return features.flatten(1)


class AttentionMIL(nn.Module):
    """Attention-based Multiple Instance Learning for MRI slices."""
    
    def __init__(
        self,
        backbone: str = "resnet50",
        feature_dim: int = 2048,
        attention_dim: int = 128,
        num_classes: int = 1,
        dropout: float = 0.3
    ):
        """
        Initialize MIL model.
        
        Args:
            backbone: CNN backbone for slice encoding
            feature_dim: Dimension of backbone features
            attention_dim: Dimension of attention mechanism
            num_classes: Number of output classes
            dropout: Dropout rate
        """
        super().__init__()
        
        # Slice-level feature extractor
        self.backbone = timm.create_model(
            backbone,
            pretrained=True,
            num_classes=0,
            global_pool=""
        )
        
        # Get actual feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            if features.dim() > 2:
                features = nn.AdaptiveAvgPool2d(1)(features).flatten(1)
            self.feature_dim = features.shape[1]
        
        # Feature projection
        self.feature_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor [batch_size, num_slices, channels, height, width]
            
        Returns:
            Dict with logits and attention weights
        """
        batch_size, num_slices = x.shape[:2]
        
        # Reshape for backbone: [batch_size * num_slices, C, H, W]
        x_flat = x.view(-1, *x.shape[2:])
        
        # Extract features for each slice
        slice_features = self.backbone(x_flat)  # [batch_size * num_slices, feature_dim, h, w]
        slice_features = self.feature_projection(slice_features)  # [batch_size * num_slices, feature_dim]
        
        # Reshape back: [batch_size, num_slices, feature_dim]
        slice_features = slice_features.view(batch_size, num_slices, -1)
        
        # Compute attention weights
        attention_scores = self.attention(slice_features)  # [batch_size, num_slices, 1]
        attention_weights = torch.softmax(attention_scores, dim=1)  # [batch_size, num_slices, 1]
        
        # Weighted aggregation
        weighted_features = torch.sum(slice_features * attention_weights, dim=1)  # [batch_size, feature_dim]
        
        # Classification
        logits = self.classifier(weighted_features)
        
        return {
            'logits': logits,
            'attention_weights': attention_weights.squeeze(-1),  # [batch_size, num_slices]
            'slice_features': slice_features
        }
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Get attention weights for visualization."""
        with torch.no_grad():
            output = self.forward(x)
            return output['attention_weights']


class MRI3DClassifier(nn.Module):
    """3D CNN classifier for volumetric MRI data."""
    
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        base_channels: int = 32,
        dropout: float = 0.3
    ):
        """
        Initialize 3D MRI classifier.
        
        Args:
            in_channels: Number of input channels
            num_classes: Number of output classes
            base_channels: Base number of channels
            dropout: Dropout rate
        """
        super().__init__()
        
        # 3D Convolutional blocks
        self.conv_blocks = nn.ModuleList([
            self._make_conv_block(in_channels, base_channels),
            self._make_conv_block(base_channels, base_channels * 2),
            self._make_conv_block(base_channels * 2, base_channels * 4),
            self._make_conv_block(base_channels * 4, base_channels * 8),
        ])
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(base_channels * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def _make_conv_block(self, in_channels: int, out_channels: int) -> nn.Module:
        """Create 3D convolutional block."""
        return nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=2, stride=2)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        x = self.global_pool(x)
        logits = self.classifier(x)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before classification."""
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        
        features = self.global_pool(x).flatten(1)
        return features


def create_model(config: Dict) -> nn.Module:
    """Factory function to create models based on config."""
    model_name = config.get('name', 'efficientnet_b3')
    
    if model_name in ['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2', 
                      'efficientnet_b3', 'efficientnet_b4', 'resnet50', 'convnext_tiny']:
        # Drawings classifier
        return DrawingsClassifier(
            model_name=model_name,
            num_classes=config.get('num_classes', 1),
            pretrained=config.get('pretrained', True),
            dropout=config.get('dropout', 0.2),
            freeze_backbone=False
        )
    
    elif model_name == 'mri_2d_mil':
        # MRI 2D MIL classifier
        return AttentionMIL(
            backbone=config.get('backbone', 'resnet50'),
            attention_dim=config.get('attention_dim', 128),
            num_classes=config.get('num_classes', 1),
            dropout=config.get('dropout', 0.3)
        )
    
    elif model_name == 'resnet3d':
        # MRI 3D classifier
        return MRI3DClassifier(
            in_channels=config.get('in_channels', 1),
            num_classes=config.get('num_classes', 1),
            base_channels=config.get('base_channels', 32),
            dropout=config.get('dropout', 0.3)
        )
    
    else:
        raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    # Test drawings classifier
    config = {'name': 'efficientnet_b3', 'num_classes': 1}
    model = create_model(config)
    print(f"✓ Drawings classifier: {model.__class__.__name__}")
    
    # Test MRI 2D MIL
    config = {'name': 'mri_2d_mil', 'num_classes': 1}
    model = create_model(config)
    print(f"✓ MRI 2D MIL: {model.__class__.__name__}")
    
    # Test MRI 3D
    config = {'name': 'resnet3d', 'num_classes': 1}
    model = create_model(config)
    print(f"✓ MRI 3D: {model.__class__.__name__}")
    
    print("All models created successfully!")