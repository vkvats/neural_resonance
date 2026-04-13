import torch
import torch.nn.functional as F

def shannon_entropy(logits, dim=1):
    """
    Compute the Shannon entropy from classification layer logits in a numerically stable way.
    
    The function applies softmax to convert logits to probabilities, uses log_softmax for stability,
    and then computes the entropy as:
    
        H = -∑ p * log(p)
    
    Args:
        logits (torch.Tensor): Input tensor from the classification layer (without softmax),
                               e.g., shape [B, C].
        dim (int): The dimension along which to compute softmax (typically the class dimension).
        
    Returns:
        torch.Tensor: The mean Shannon entropy over the batch.
    """
    # Compute probabilities and log-probabilities in a stable way.
    logits = torch.from_numpy(logits).float()
    p = F.softmax(logits, dim=dim)
    log_p = F.log_softmax(logits, dim=dim)
    
    # Compute entropy for each sample: H = -sum(p * log(p)) along the specified dimension.
    entropy = -torch.sum(p * log_p, dim=dim)
    
    # Return the average entropy over the batch.
    return entropy.mean().item()


def shannon_entropy_conv(features, method='GAP', kernel=4, stride=2):
    """
    Compute the mean Shannon entropy from convolutional activations.
    
    This function supports two pooling methods:
    
      - 'GAP': Global Average Pooling using adaptive_avg_pool2d (output size: (1,1))
      - 'tamed-GAP': Simple average pooling with kernel_size=4 and stride=2
    
    After pooling, the features are flattened and softmax is applied over the feature dimension.
    Entropy is computed in a numerically stable manner using F.log_softmax.
    
    Args:
        features (torch.Tensor): Convolutional activations of shape [B, C, H, W].
        method (str): Pooling method to use, either 'GAP' or 'tamed-GAP'.
        
    Returns:
        float: Mean Shannon entropy across the batch.
    """
    features = torch.from_numpy(features).float()
    # Apply pooling based on chosen method
    if method == 'GAP':
        # Global average pooling: output shape becomes [B, C, 1, 1]
        pooled = F.adaptive_avg_pool2d(features, (1, 1))
    elif method == 'tamed-GAP':
        # Simple average pooling with kernel_size 4 and stride 2
        pooled = F.avg_pool2d(features, kernel_size=kernel, stride=stride)
    else:
        raise ValueError("Unsupported method. Use 'GAP' or 'tamed-GAP'.")
    
    # Flatten the spatial dimensions so that pooled features have shape [B, D],
    # where D = C * (pooled H) * (pooled W)
    pooled = pooled.flatten(start_dim=1)
    
    # Compute probabilities in a numerically stable way:
    # - Use softmax to get probabilities
    # - Use log_softmax to get log probabilities
    probs = F.softmax(pooled, dim=1)
    log_probs = F.log_softmax(pooled, dim=1)
    
    # Compute Shannon entropy per sample: H = - sum(p * log(p)) over the feature dimension
    entropy = -torch.sum(probs * log_probs, dim=1)
    
    # Return the average entropy across the batch as a Python scalar
    return entropy.mean().item()