"""Optimizer safeguard kept independent of the vLLM runtime."""
import torch


def clipped_update(policy, optimizer):
    """Return the pre-clip norm. Leave weights and optimizer untouched on NaN/Inf."""
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return norm.item()
