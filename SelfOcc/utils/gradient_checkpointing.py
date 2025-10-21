"""
Gradient checkpointing utilities for SelfOcc.
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from typing import Any, Callable, Optional


def apply_gradient_checkpointing(model: nn.Module, checkpoint_modules: Optional[list] = None):
    """
    Apply gradient checkpointing to specified modules.
    
    Args:
        model: PyTorch model
        checkpoint_modules: List of module names to apply checkpointing to
    """
    if checkpoint_modules is None:
        # Default modules to checkpoint (common heavy modules)
        checkpoint_modules = [
            'backbone', 'neck', 'head', 'encoder', 'decoder',
            'transformer', 'attention', 'mlp', 'ffn'
        ]
    
    def checkpoint_wrapper(module_name: str, module: nn.Module):
        """Wrap module with gradient checkpointing."""
        original_forward = module.forward
        
        def checkpointed_forward(*args, **kwargs):
            return checkpoint(original_forward, *args, **kwargs)
        
        module.forward = checkpointed_forward
        print(f"Applied gradient checkpointing to {module_name}")
    
    # Apply checkpointing to specified modules
    for name, module in model.named_modules():
        if any(checkpoint_name in name.lower() for checkpoint_name in checkpoint_modules):
            checkpoint_wrapper(name, module)


def selective_checkpointing(model: nn.Module, 
                           checkpoint_layers: Optional[list] = None,
                           checkpoint_blocks: bool = True):
    """
    Apply selective gradient checkpointing to specific layers/blocks.
    
    Args:
        model: PyTorch model
        checkpoint_layers: List of layer indices to checkpoint
        checkpoint_blocks: Whether to checkpoint transformer blocks
    """
    if checkpoint_layers is None:
        checkpoint_layers = []
    
    def wrap_block(block_name: str, block: nn.Module):
        """Wrap a transformer block with checkpointing."""
        original_forward = block.forward
        
        def checkpointed_forward(*args, **kwargs):
            return checkpoint(original_forward, *args, **kwargs)
        
        block.forward = checkpointed_forward
        print(f"Applied gradient checkpointing to {block_name}")
    
    # Apply checkpointing to transformer blocks
    if checkpoint_blocks:
        for name, module in model.named_modules():
            if 'block' in name.lower() or 'layer' in name.lower():
                wrap_block(name, module)
    
    # Apply checkpointing to specific layers
    for layer_idx in checkpoint_layers:
        for name, module in model.named_modules():
            if f'layer{layer_idx}' in name or f'block{layer_idx}' in name:
                wrap_block(name, module)


class CheckpointedModule(nn.Module):
    """
    A wrapper module that automatically applies gradient checkpointing.
    """
    
    def __init__(self, module: nn.Module, use_checkpoint: bool = True):
        super().__init__()
        self.module = module
        self.use_checkpoint = use_checkpoint
    
    def forward(self, *args, **kwargs):
        if self.use_checkpoint and self.training:
            return checkpoint(self.module, *args, **kwargs)
        else:
            return self.module(*args, **kwargs)


def wrap_with_checkpointing(module: nn.Module, use_checkpoint: bool = True) -> CheckpointedModule:
    """
    Wrap a module with gradient checkpointing.
    
    Args:
        module: Module to wrap
        use_checkpoint: Whether to use checkpointing
        
    Returns:
        CheckpointedModule wrapper
    """
    return CheckpointedModule(module, use_checkpoint)


def dynamic_checkpointing(model: nn.Module, 
                         memory_threshold: float = 0.8,
                         checkpoint_probability: float = 0.5):
    """
    Apply dynamic gradient checkpointing based on memory usage.
    
    Args:
        model: PyTorch model
        memory_threshold: Memory usage threshold to trigger checkpointing
        checkpoint_probability: Probability of applying checkpointing
    """
    def get_memory_usage():
        """Get current GPU memory usage."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
        return 0.0
    
    def dynamic_checkpoint_wrapper(module_name: str, module: nn.Module):
        """Wrap module with dynamic checkpointing."""
        original_forward = module.forward
        
        def dynamic_forward(*args, **kwargs):
            memory_usage = get_memory_usage()
            use_checkpoint = (memory_usage > memory_threshold or 
                            torch.rand(1).item() < checkpoint_probability)
            
            if use_checkpoint:
                return checkpoint(original_forward, *args, **kwargs)
            else:
                return original_forward(*args, **kwargs)
        
        module.forward = dynamic_forward
        print(f"Applied dynamic gradient checkpointing to {module_name}")
    
    # Apply to heavy modules
    heavy_modules = ['backbone', 'neck', 'head', 'encoder', 'decoder']
    for name, module in model.named_modules():
        if any(heavy_name in name.lower() for heavy_name in heavy_modules):
            dynamic_checkpoint_wrapper(name, module)


def configure_checkpointing(model: nn.Module, 
                           strategy: str = 'selective',
                           **kwargs) -> None:
    """
    Configure gradient checkpointing strategy.
    
    Args:
        model: PyTorch model
        strategy: Checkpointing strategy ('selective', 'dynamic', 'full')
        **kwargs: Additional arguments for the strategy
    """
    if strategy == 'selective':
        selective_checkpointing(model, **kwargs)
    elif strategy == 'dynamic':
        dynamic_checkpointing(model, **kwargs)
    elif strategy == 'full':
        apply_gradient_checkpointing(model, **kwargs)
    else:
        raise ValueError(f"Unknown checkpointing strategy: {strategy}")


def enable_checkpointing_for_training(model: nn.Module, 
                                     enable: bool = True,
                                     strategy: str = 'selective') -> None:
    """
    Enable/disable gradient checkpointing for training.
    
    Args:
        model: PyTorch model
        enable: Whether to enable checkpointing
        strategy: Checkpointing strategy
    """
    if enable:
        configure_checkpointing(model, strategy=strategy)
        print(f"Gradient checkpointing enabled with strategy: {strategy}")
    else:
        print("Gradient checkpointing disabled")
