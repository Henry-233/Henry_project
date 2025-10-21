"""
Enhanced occupancy regularizations for SelfOcc.
Includes distance-weighted sparsity and narrowband eikonal loss.
"""

from .base_loss import BaseLoss
from . import OPENOCC_LOSS
import torch
import torch.nn.functional as F
import numpy as np


@OPENOCC_LOSS.register_module()
class DistanceWeightedSparsityLoss(BaseLoss):
    """
    Distance-weighted sparsity loss for occupancy regularization.
    """
    
    def __init__(self, weight=1.0, alpha=0.5, input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'sdf': 'sdf',
                'depth_z': 'depth_z',  # Depth values for weighting
            }
        else:
            self.input_dict = input_dict
        
        self.alpha = alpha
        self.loss_func = self.distance_weighted_sparsity_loss
    
    def distance_weighted_sparsity_loss(self, sdf, depth_z):
        """
        Compute distance-weighted sparsity loss.
        
        Args:
            sdf: Signed distance function values [B, N_points]
            depth_z: Depth values for weighting [B, N_points]
            
        Returns:
            loss: Distance-weighted sparsity loss
        """
        # Compute distance-weighted lambda
        lambda_s = 1.0 + self.alpha * depth_z
        
        # Compute sparsity loss with distance weighting
        sparsity_term = torch.relu(-sdf)  # Only penalize negative SDF (occupied regions)
        weighted_loss = lambda_s * sparsity_term
        
        return weighted_loss.mean()


@OPENOCC_LOSS.register_module()
class NarrowbandEikonalLoss(BaseLoss):
    """
    Narrowband eikonal loss for improved gradient consistency.
    """
    
    def __init__(self, weight=1.0, band_width=0.05, input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'sdf': 'sdf',
                'eik_grad': 'eik_grad',
            }
        else:
            self.input_dict = input_dict
        
        self.band_width = band_width
        self.loss_func = self.narrowband_eikonal_loss
    
    def narrowband_eikonal_loss(self, sdf, eik_grad):
        """
        Compute narrowband eikonal loss.
        
        Args:
            sdf: Signed distance function values [B, N_points]
            eik_grad: SDF gradients [B, N_points, 3]
            
        Returns:
            loss: Narrowband eikonal loss
        """
        # Create narrowband mask
        band_mask = (torch.abs(sdf) < self.band_width).float()
        
        # Compute gradient magnitude
        grad_magnitude = torch.norm(eik_grad, dim=-1)
        
        # Compute eikonal loss
        eikonal_error = torch.abs(grad_magnitude - 1.0)
        
        # Apply narrowband mask
        masked_loss = band_mask * eikonal_error
        
        return masked_loss.mean()


@OPENOCC_LOSS.register_module()
class AdaptiveOccupancyLoss(BaseLoss):
    """
    Combined adaptive occupancy loss with distance-weighted sparsity and narrowband eikonal.
    """
    
    def __init__(self, weight=1.0, sparsity_weight=1.0, eikonal_weight=1.0,
                 sparsity_alpha=0.5, eikonal_band=0.05, input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'sdf': 'sdf',
                'depth_z': 'depth_z',
                'eik_grad': 'eik_grad',
            }
        else:
            self.input_dict = input_dict
        
        self.sparsity_weight = sparsity_weight
        self.eikonal_weight = eikonal_weight
        self.sparsity_alpha = sparsity_alpha
        self.eikonal_band = eikonal_band
        self.loss_func = self.adaptive_occupancy_loss
    
    def adaptive_occupancy_loss(self, sdf, depth_z, eik_grad):
        """
        Compute combined adaptive occupancy loss.
        
        Args:
            sdf: Signed distance function values [B, N_points]
            depth_z: Depth values for weighting [B, N_points]
            eik_grad: SDF gradients [B, N_points, 3]
            
        Returns:
            loss: Combined occupancy loss
        """
        # Distance-weighted sparsity loss
        lambda_s = 1.0 + self.sparsity_alpha * depth_z
        sparsity_term = torch.relu(-sdf)
        sparsity_loss = lambda_s * sparsity_term
        
        # Narrowband eikonal loss
        band_mask = (torch.abs(sdf) < self.eikonal_band).float()
        grad_magnitude = torch.norm(eik_grad, dim=-1)
        eikonal_error = torch.abs(grad_magnitude - 1.0)
        eikonal_loss = band_mask * eikonal_error
        
        # Combine losses
        total_loss = (self.sparsity_weight * sparsity_loss.mean() + 
                     self.eikonal_weight * eikonal_loss.mean())
        
        return total_loss


@OPENOCC_LOSS.register_module()
class MultiScaleOccupancyLoss(BaseLoss):
    """
    Multi-scale occupancy loss for different resolution levels.
    """
    
    def __init__(self, weight=1.0, scales=[1.0, 0.5, 0.25], input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'ms_sdf': 'ms_sdf',  # Multi-scale SDF
                'ms_depth_z': 'ms_depth_z',  # Multi-scale depth
                'ms_eik_grad': 'ms_eik_grad',  # Multi-scale gradients
            }
        else:
            self.input_dict = input_dict
        
        self.scales = scales
        self.loss_func = self.multiscale_occupancy_loss
    
    def multiscale_occupancy_loss(self, ms_sdf, ms_depth_z, ms_eik_grad):
        """
        Compute multi-scale occupancy loss.
        
        Args:
            ms_sdf: Multi-scale SDF values [scale1_sdf, scale2_sdf, ...]
            ms_depth_z: Multi-scale depth values [scale1_depth, scale2_depth, ...]
            ms_eik_grad: Multi-scale gradients [scale1_grad, scale2_grad, ...]
            
        Returns:
            loss: Multi-scale occupancy loss
        """
        total_loss = 0.0
        
        for i, (sdf, depth_z, eik_grad) in enumerate(zip(ms_sdf, ms_depth_z, ms_eik_grad)):
            scale_weight = self.scales[i] if i < len(self.scales) else 1.0
            
            # Distance-weighted sparsity
            lambda_s = 1.0 + 0.5 * depth_z
            sparsity_term = torch.relu(-sdf)
            sparsity_loss = lambda_s * sparsity_term
            
            # Narrowband eikonal
            band_mask = (torch.abs(sdf) < 0.05).float()
            grad_magnitude = torch.norm(eik_grad, dim=-1)
            eikonal_error = torch.abs(grad_magnitude - 1.0)
            eikonal_loss = band_mask * eikonal_error
            
            # Scale-weighted loss
            scale_loss = scale_weight * (sparsity_loss.mean() + eikonal_loss.mean())
            total_loss += scale_loss
        
        return total_loss


@OPENOCC_LOSS.register_module()
class TemporalConsistencyLoss(BaseLoss):
    """
    Temporal consistency loss for occupancy fields across time steps.
    """
    
    def __init__(self, weight=1.0, temporal_weight=0.1, input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'sdf_t': 'sdf_t',  # SDF at time t
                'sdf_tprime': 'sdf_tprime',  # SDF at time t'
                'motion_mask': 'motion_mask',  # Motion mask
            }
        else:
            self.input_dict = input_dict
        
        self.temporal_weight = temporal_weight
        self.loss_func = self.temporal_consistency_loss
    
    def temporal_consistency_loss(self, sdf_t, sdf_tprime, motion_mask):
        """
        Compute temporal consistency loss.
        
        Args:
            sdf_t: SDF at time t [B, N_points]
            sdf_tprime: SDF at time t' [B, N_points]
            motion_mask: Motion mask [B, N_points]
            
        Returns:
            loss: Temporal consistency loss
        """
        # Compute SDF difference
        sdf_diff = torch.abs(sdf_t - sdf_tprime)
        
        # Apply motion mask (higher weight for static regions)
        static_mask = 1.0 - motion_mask
        weighted_diff = static_mask * sdf_diff
        
        return weighted_diff.mean()


@OPENOCC_LOSS.register_module()
class AdaptiveSparsityLoss(BaseLoss):
    """
    Adaptive sparsity loss that adjusts based on occupancy density.
    """
    
    def __init__(self, weight=1.0, target_density=0.1, adaptive_factor=2.0, 
                 input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'sdf': 'sdf',
                'occupancy_density': 'occupancy_density',  # Current occupancy density
            }
        else:
            self.input_dict = input_dict
        
        self.target_density = target_density
        self.adaptive_factor = adaptive_factor
        self.loss_func = self.adaptive_sparsity_loss
    
    def adaptive_sparsity_loss(self, sdf, occupancy_density):
        """
        Compute adaptive sparsity loss.
        
        Args:
            sdf: Signed distance function values [B, N_points]
            occupancy_density: Current occupancy density [B, N_points]
            
        Returns:
            loss: Adaptive sparsity loss
        """
        # Compute density deviation from target
        density_deviation = torch.abs(occupancy_density - self.target_density)
        
        # Adaptive weight based on density deviation
        adaptive_weight = 1.0 + self.adaptive_factor * density_deviation
        
        # Compute sparsity loss
        sparsity_term = torch.relu(-sdf)
        weighted_loss = adaptive_weight * sparsity_term
        
        return weighted_loss.mean()
