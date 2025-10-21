"""
Occupancy flow head for SelfOcc.
Predicts 3D voxel flow for motion estimation and self-supervised learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, Any


class OccFlowHead(nn.Module):
    """
    Occupancy flow head that predicts 3D voxel flow (vx, vy, vz).
    """
    
    def __init__(self, in_channels: int, hidden_channels: int = 128,
                 num_flow_components: int = 3, dropout: float = 0.1):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_flow_components = num_flow_components
        
        # Flow prediction network
        self.flow_conv1 = nn.Conv3d(in_channels, hidden_channels, 3, padding=1)
        self.flow_conv2 = nn.Conv3d(hidden_channels, hidden_channels, 3, padding=1)
        self.flow_conv3 = nn.Conv3d(hidden_channels, hidden_channels // 2, 3, padding=1)
        self.flow_conv4 = nn.Conv3d(hidden_channels // 2, num_flow_components, 1)
        
        # Batch normalization and dropout
        self.bn1 = nn.BatchNorm3d(hidden_channels)
        self.bn2 = nn.BatchNorm3d(hidden_channels)
        self.bn3 = nn.BatchNorm3d(hidden_channels // 2)
        self.dropout = nn.Dropout3d(dropout)
        
        # Activation
        self.relu = nn.ReLU(inplace=True)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, occupancy_features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to predict 3D flow.
        
        Args:
            occupancy_features: Occupancy features [B, C, D, H, W]
            
        Returns:
            flow_prediction: 3D flow prediction [B, 3, D, H, W]
        """
        # Flow prediction
        x = self.relu(self.bn1(self.flow_conv1(occupancy_features)))
        x = self.dropout(x)
        
        x = self.relu(self.bn2(self.flow_conv2(x)))
        x = self.dropout(x)
        
        x = self.relu(self.bn3(self.flow_conv3(x)))
        x = self.dropout(x)
        
        flow_prediction = self.flow_conv4(x)
        
        return flow_prediction


class FlowConsistencyLoss(nn.Module):
    """
    Self-supervised flow consistency loss.
    """
    
    def __init__(self, flow_weight: float = 1.0, consistency_weight: float = 0.5):
        super().__init__()
        self.flow_weight = flow_weight
        self.consistency_weight = consistency_weight
        self.l1_loss = nn.L1Loss()
        self.smooth_l1_loss = nn.SmoothL1Loss()
    
    def forward(self, flow_pred: torch.Tensor, flow_gt: Optional[torch.Tensor] = None,
                occupancy_t: torch.Tensor, occupancy_tprime: torch.Tensor,
                motion_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute flow consistency loss.
        
        Args:
            flow_pred: Predicted flow [B, 3, D, H, W]
            flow_gt: Ground truth flow (optional) [B, 3, D, H, W]
            occupancy_t: Occupancy at time t [B, D, H, W]
            occupancy_tprime: Occupancy at time t' [B, D, H, W]
            motion_mask: Motion mask (optional) [B, 1, D, H, W]
            
        Returns:
            Dictionary of loss components
        """
        losses = {}
        
        # Warp occupancy using predicted flow
        warped_occupancy = self._warp_occupancy(occupancy_t, flow_pred)
        
        # Photometric consistency loss
        photometric_loss = self.l1_loss(warped_occupancy, occupancy_tprime)
        losses['photometric_consistency'] = photometric_loss
        
        # Flow smoothness loss
        smoothness_loss = self._compute_smoothness_loss(flow_pred)
        losses['flow_smoothness'] = smoothness_loss
        
        # Total loss
        total_loss = (self.flow_weight * photometric_loss + 
                     self.consistency_weight * smoothness_loss)
        
        # Add ground truth supervision if available
        if flow_gt is not None:
            gt_loss = self.smooth_l1_loss(flow_pred, flow_gt)
            losses['flow_gt'] = gt_loss
            total_loss += gt_loss
        
        # Apply motion mask if provided
        if motion_mask is not None:
            # Expand motion mask to 3D
            motion_mask_3d = motion_mask.expand(-1, -1, flow_pred.shape[2], -1, -1)
            total_loss = total_loss * motion_mask_3d.mean()
        
        losses['total'] = total_loss
        
        return losses
    
    def _warp_occupancy(self, occupancy: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        Warp occupancy using 3D flow.
        
        Args:
            occupancy: Occupancy volume [B, D, H, W]
            flow: 3D flow [B, 3, D, H, W]
            
        Returns:
            Warped occupancy [B, D, H, W]
        """
        B, D, H, W = occupancy.shape
        
        # Create coordinate grid
        grid_z, grid_y, grid_x = torch.meshgrid(
            torch.arange(D, device=occupancy.device),
            torch.arange(H, device=occupancy.device),
            torch.arange(W, device=occupancy.device),
            indexing='ij'
        )
        
        # Stack coordinates
        coords = torch.stack([grid_x, grid_y, grid_z], dim=0).float()  # [3, D, H, W]
        coords = coords.unsqueeze(0).expand(B, -1, -1, -1, -1)  # [B, 3, D, H, W]
        
        # Add flow to coordinates
        warped_coords = coords + flow
        
        # Normalize coordinates for grid_sample
        warped_coords[:, 0] = 2.0 * warped_coords[:, 0] / (W - 1) - 1.0  # x
        warped_coords[:, 1] = 2.0 * warped_coords[:, 1] / (H - 1) - 1.0  # y
        warped_coords[:, 2] = 2.0 * warped_coords[:, 2] / (D - 1) - 1.0  # z
        
        # Permute for grid_sample
        warped_coords = warped_coords.permute(0, 2, 3, 4, 1)  # [B, D, H, W, 3]
        
        # Sample warped occupancy
        warped_occupancy = F.grid_sample(
            occupancy.unsqueeze(1),  # [B, 1, D, H, W]
            warped_coords,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )
        
        return warped_occupancy.squeeze(1)  # [B, D, H, W]
    
    def _compute_smoothness_loss(self, flow: torch.Tensor) -> torch.Tensor:
        """
        Compute flow smoothness loss.
        
        Args:
            flow: 3D flow [B, 3, D, H, W]
            
        Returns:
            Smoothness loss
        """
        # Compute gradients
        grad_x = torch.abs(flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1])
        grad_y = torch.abs(flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :])
        grad_z = torch.abs(flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :])
        
        # Sum gradients
        smoothness_loss = grad_x.mean() + grad_y.mean() + grad_z.mean()
        
        return smoothness_loss


class FlowFeatureExtractor(nn.Module):
    """
    Feature extractor for optical flow estimation.
    """
    
    def __init__(self, in_channels: int = 2, hidden_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.conv3 = nn.Conv2d(hidden_channels, hidden_channels // 2, 3, padding=1)
        self.conv4 = nn.Conv2d(hidden_channels // 2, 2, 1)
        
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.bn3 = nn.BatchNorm2d(hidden_channels // 2)
    
    def forward(self, flow_features: torch.Tensor) -> torch.Tensor:
        """
        Extract flow features.
        
        Args:
            flow_features: Flow features [B, C, H, W]
            
        Returns:
            Extracted features [B, 2, H, W]
        """
        x = self.relu(self.bn1(self.conv1(flow_features)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.conv4(x)
        
        return x


class OccupancyFlowModule(nn.Module):
    """
    Complete occupancy flow module with flow head and loss computation.
    """
    
    def __init__(self, in_channels: int, hidden_channels: int = 128,
                 flow_weight: float = 1.0, consistency_weight: float = 0.5):
        super().__init__()
        self.flow_head = OccFlowHead(in_channels, hidden_channels)
        self.flow_loss = FlowConsistencyLoss(flow_weight, consistency_weight)
        self.feature_extractor = FlowFeatureExtractor()
    
    def forward(self, occupancy_features: torch.Tensor,
                occupancy_t: torch.Tensor, occupancy_tprime: torch.Tensor,
                flow_gt: Optional[torch.Tensor] = None,
                motion_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for occupancy flow prediction and loss computation.
        
        Args:
            occupancy_features: Occupancy features [B, C, D, H, W]
            occupancy_t: Occupancy at time t [B, D, H, W]
            occupancy_tprime: Occupancy at time t' [B, D, H, W]
            flow_gt: Ground truth flow (optional)
            motion_mask: Motion mask (optional)
            
        Returns:
            Dictionary containing flow prediction and losses
        """
        # Predict flow
        flow_pred = self.flow_head(occupancy_features)
        
        # Compute losses
        losses = self.flow_loss(
            flow_pred, flow_gt, occupancy_t, occupancy_tprime, motion_mask
        )
        
        return {
            'flow_prediction': flow_pred,
            'flow_losses': losses
        }
    
    def predict_flow(self, occupancy_features: torch.Tensor) -> torch.Tensor:
        """
        Predict flow without computing losses.
        
        Args:
            occupancy_features: Occupancy features [B, C, D, H, W]
            
        Returns:
            Flow prediction [B, 3, D, H, W]
        """
        return self.flow_head(occupancy_features)


class FlowVisualization:
    """
    Utilities for flow visualization.
    """
    
    @staticmethod
    def flow_to_rgb(flow: torch.Tensor) -> torch.Tensor:
        """
        Convert flow to RGB visualization.
        
        Args:
            flow: 3D flow [B, 3, D, H, W]
            
        Returns:
            RGB visualization [B, 3, D, H, W]
        """
        B, _, D, H, W = flow.shape
        
        # Normalize flow to [-1, 1]
        flow_norm = torch.tanh(flow)
        
        # Convert to RGB
        rgb = torch.zeros_like(flow)
        rgb[:, 0] = (flow_norm[:, 0] + 1) / 2  # Red channel (x)
        rgb[:, 1] = (flow_norm[:, 1] + 1) / 2  # Green channel (y)
        rgb[:, 2] = (flow_norm[:, 2] + 1) / 2  # Blue channel (z)
        
        return rgb
    
    @staticmethod
    def visualize_flow_magnitude(flow: torch.Tensor) -> torch.Tensor:
        """
        Visualize flow magnitude.
        
        Args:
            flow: 3D flow [B, 3, D, H, W]
            
        Returns:
            Magnitude visualization [B, 1, D, H, W]
        """
        magnitude = torch.norm(flow, dim=1, keepdim=True)
        magnitude = magnitude / magnitude.max()  # Normalize to [0, 1]
        
        return magnitude


def create_occupancy_flow_head(in_channels: int, hidden_channels: int = 128,
                              flow_weight: float = 1.0, consistency_weight: float = 0.5) -> OccupancyFlowModule:
    """
    Create occupancy flow head module.
    
    Args:
        in_channels: Input feature channels
        hidden_channels: Hidden layer channels
        flow_weight: Weight for flow loss
        consistency_weight: Weight for consistency loss
        
    Returns:
        OccupancyFlowModule instance
    """
    return OccupancyFlowModule(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        flow_weight=flow_weight,
        consistency_weight=consistency_weight
    )
