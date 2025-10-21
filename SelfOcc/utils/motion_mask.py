"""
Motion/static masking utilities for SelfOcc.
Supports optical flow-based and semantic-based motion detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Optional, Tuple


def get_motion_mask(batch: Dict[str, Any], source: str = 'flow', 
                   flow_threshold: float = 0.1, 
                   semantic_classes: Optional[list] = None) -> torch.Tensor:
    """
    Generate motion mask from batch data.
    
    Args:
        batch: Input batch containing images, flow, or semantic labels
        source: Source type ('flow' or 'sem')
        flow_threshold: Threshold for flow magnitude to determine motion
        semantic_classes: List of semantic classes to consider as moving objects
        
    Returns:
        motion_mask: Tensor [B, 1, H, W] with values in [0, 1]
                    1 indicates motion, 0 indicates static
    """
    if source == 'flow':
        return _get_flow_motion_mask(batch, flow_threshold)
    elif source == 'sem':
        return _get_semantic_motion_mask(batch, semantic_classes)
    else:
        raise ValueError(f"Unknown mask source: {source}")


def _get_flow_motion_mask(batch: Dict[str, Any], threshold: float) -> torch.Tensor:
    """
    Generate motion mask from optical flow.
    
    Args:
        batch: Batch containing 'flow' key with optical flow [B, 2, H, W]
        threshold: Flow magnitude threshold for motion detection
        
    Returns:
        motion_mask: Tensor [B, 1, H, W] with motion regions marked as 1
    """
    if 'flow' not in batch:
        # If no precomputed flow, try to compute from images
        if 'img' in batch and 'img_tprime' in batch:
            flow = _compute_optical_flow(batch['img'], batch['img_tprime'])
        else:
            # Fallback: return zero mask
            img_shape = batch['img'].shape if 'img' in batch else batch['rgb'].shape
            return torch.zeros(img_shape[0], 1, img_shape[2], img_shape[3], 
                             device=batch['img'].device if 'img' in batch else batch['rgb'].device)
    else:
        flow = batch['flow']
    
    # Compute flow magnitude
    flow_magnitude = torch.sqrt(flow[:, 0:1]**2 + flow[:, 1:2]**2)
    
    # Create binary mask based on threshold
    motion_mask = (flow_magnitude > threshold).float()
    
    # Apply soft thresholding for smoother masks
    motion_mask = torch.sigmoid((flow_magnitude - threshold) * 10)
    
    return motion_mask


def _get_semantic_motion_mask(batch: Dict[str, Any], 
                             semantic_classes: Optional[list] = None) -> torch.Tensor:
    """
    Generate motion mask from semantic labels.
    
    Args:
        batch: Batch containing semantic labels
        semantic_classes: List of class IDs to consider as moving objects
                         Default: [car, bus, truck, pedestrian, bicycle, motorcycle]
        
    Returns:
        motion_mask: Tensor [B, 1, H, W] with moving object regions marked as 1
    """
    if semantic_classes is None:
        # Default moving object classes in nuScenes
        semantic_classes = [1, 2, 3, 4, 5, 6]  # car, bus, truck, pedestrian, bicycle, motorcycle
    
    if 'semantic' not in batch:
        # Fallback: return zero mask
        img_shape = batch['img'].shape if 'img' in batch else batch['rgb'].shape
        return torch.zeros(img_shape[0], 1, img_shape[2], img_shape[3], 
                         device=batch['img'].device if 'img' in batch else batch['rgb'].device)
    
    semantic_labels = batch['semantic']  # [B, H, W] or [B, 1, H, W]
    
    if semantic_labels.dim() == 4:
        semantic_labels = semantic_labels.squeeze(1)  # [B, H, W]
    
    # Create motion mask for moving object classes
    motion_mask = torch.zeros_like(semantic_labels, dtype=torch.float32)
    for class_id in semantic_classes:
        motion_mask += (semantic_labels == class_id).float()
    
    # Clamp to [0, 1] and add channel dimension
    motion_mask = torch.clamp(motion_mask, 0, 1).unsqueeze(1)  # [B, 1, H, W]
    
    return motion_mask


def _compute_optical_flow(img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
    """
    Compute optical flow between two images using a simple method.
    This is a placeholder - in practice, you might want to use RAFT or other flow methods.
    
    Args:
        img1: First image [B, C, H, W]
        img2: Second image [B, C, H, W]
        
    Returns:
        flow: Optical flow [B, 2, H, W]
    """
    # Simple implementation using gradient-based flow estimation
    # In practice, you might want to integrate RAFT-tiny or other flow methods
    
    # Convert to grayscale if needed
    if img1.shape[1] == 3:
        img1_gray = 0.299 * img1[:, 0:1] + 0.587 * img1[:, 1:2] + 0.114 * img1[:, 2:3]
        img2_gray = 0.299 * img2[:, 0:1] + 0.587 * img2[:, 1:2] + 0.114 * img2[:, 2:3]
    else:
        img1_gray = img1
        img2_gray = img2
    
    # Compute gradients
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                          dtype=torch.float32, device=img1.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                          dtype=torch.float32, device=img1.device).view(1, 1, 3, 3)
    
    Ix1 = F.conv2d(img1_gray, sobel_x, padding=1)
    Iy1 = F.conv2d(img1_gray, sobel_y, padding=1)
    Ix2 = F.conv2d(img2_gray, sobel_x, padding=1)
    Iy2 = F.conv2d(img2_gray, sobel_y, padding=1)
    
    # Simple flow estimation (Lucas-Kanade style)
    It = img2_gray - img1_gray
    
    # Avoid division by zero
    denominator = Ix1**2 + Iy1**2 + 1e-8
    
    u = -(Ix1 * It) / denominator
    v = -(Iy1 * It) / denominator
    
    flow = torch.cat([u, v], dim=1)  # [B, 2, H, W]
    
    return flow


def compute_flow_consistency_loss(img_t: torch.Tensor, img_tprime: torch.Tensor, 
                                 flow: torch.Tensor, motion_mask: torch.Tensor) -> torch.Tensor:
    """
    Compute flow consistency loss for motion regions.
    
    Args:
        img_t: Image at time t [B, C, H, W]
        img_tprime: Image at time t' [B, C, H, W]
        flow: Optical flow [B, 2, H, W]
        motion_mask: Motion mask [B, 1, H, W]
        
    Returns:
        loss: Flow consistency loss scalar
    """
    # Warp img_tprime using flow to get warped image
    warped_img = _warp_image(img_tprime, flow)
    
    # Compute photometric error
    photometric_error = torch.abs(img_t - warped_img).mean(dim=1, keepdim=True)  # [B, 1, H, W]
    
    # Apply motion mask and compute loss
    masked_error = motion_mask * photometric_error
    
    return masked_error.mean()


def _warp_image(img: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """
    Warp image using optical flow.
    
    Args:
        img: Input image [B, C, H, W]
        flow: Optical flow [B, 2, H, W]
        
    Returns:
        warped_img: Warped image [B, C, H, W]
    """
    B, C, H, W = img.shape
    
    # Create coordinate grid
    grid_y, grid_x = torch.meshgrid(torch.arange(H, device=img.device),
                                   torch.arange(W, device=img.device),
                                   indexing='ij')
    grid = torch.stack([grid_x, grid_y], dim=0).float()  # [2, H, W]
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)  # [B, 2, H, W]
    
    # Add flow to grid
    warped_grid = grid + flow
    
    # Normalize to [-1, 1] for grid_sample
    warped_grid[:, 0] = 2.0 * warped_grid[:, 0] / (W - 1) - 1.0
    warped_grid[:, 1] = 2.0 * warped_grid[:, 1] / (H - 1) - 1.0
    
    # Permute for grid_sample
    warped_grid = warped_grid.permute(0, 2, 3, 1)  # [B, H, W, 2]
    
    # Sample warped image
    warped_img = F.grid_sample(img, warped_grid, mode='bilinear', 
                              padding_mode='border', align_corners=True)
    
    return warped_img


class MotionMaskModule(nn.Module):
    """
    PyTorch module for motion masking.
    """
    
    def __init__(self, source: str = 'flow', flow_threshold: float = 0.1,
                 semantic_classes: Optional[list] = None):
        super().__init__()
        self.source = source
        self.flow_threshold = flow_threshold
        self.semantic_classes = semantic_classes or [1, 2, 3, 4, 5, 6]
    
    def forward(self, batch: Dict[str, Any]) -> torch.Tensor:
        """
        Forward pass to compute motion mask.
        
        Args:
            batch: Input batch
            
        Returns:
            motion_mask: Motion mask tensor [B, 1, H, W]
        """
        return get_motion_mask(batch, self.source, self.flow_threshold, self.semantic_classes)
