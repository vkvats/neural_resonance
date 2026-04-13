import torch
import torch.nn.functional as F
import numpy as np


def kl_divergence(input_, target_):
    """
    Compute numerically stable KL divergence between two activation tensors:
    Assumes inputs are numpy arrays with shape [B, C, ...]
    Applies softmax (to get probabilities) and log_softmax (for input log-probs)

    Args:
        input_ (np.ndarray): Model outputs or features from generation t
        target_ (np.ndarray): Model outputs or features from generation t+1

    Returns:
        float: KL divergence (scalar)
    """
    ## make their shape equal
    input_l, target_l = input_.shape[0], target_.shape[0]
    limit = min(input_l, target_l)
    # print(f"Limit: {limit}")
    # Convert numpy to torch
    input_ = torch.from_numpy(input_[:limit]).float()
    target_ = torch.from_numpy(target_[:limit]).float()

    # Compute log softmax of input (numerically stable)
    log_input = F.log_softmax(input_, dim=1)

    # Compute softmax of target
    target_probs = F.softmax(target_, dim=1)

    # KL divergence (input must be log-probs, target must be probs)
    kl_div = F.kl_div(log_input, target_probs, reduction='batchmean')

    return kl_div.item()


## KL-div with Global Average Pooling
def kl_divergence_gap(input_, target_):
    """
    Compute KL divergence between two activation tensors:
    1. Apply Global Average Pooling
    2. Apply Softmax to get probability distributions
    3. Compute KL divergence using torch.nn.functional.kl_div

    Args:
        input_ (np.ndarray): Activation tensor from generation t (shape: B x C x H x W)
        target_ (np.ndarray): Activation tensor from generation t+1 (same shape)

    Returns:
        float: KL divergence (scalar)
    """
    ## make their shape equal
    input_l, target_l = input_.shape[0], target_.shape[0]
    limit = min(input_l, target_l)
    # print(f"Limit: {limit}")
    # Convert numpy to torch
    input_ = torch.from_numpy(input_[:limit]).float()
    target_ = torch.from_numpy(target_[:limit]).float()

    # Global average pooling over spatial dimensions (H x W)
    input_gap = F.adaptive_avg_pool2d(input_, (1, 1)).squeeze(-1).squeeze(-1)   # Shape: [B, C]
    target_gap = F.adaptive_avg_pool2d(target_, (1, 1)).squeeze(-1).squeeze(-1) # Shape: [B, C]

    # Apply softmax along the channel dimension (per sample)
    input_probs = F.log_softmax(input_gap, dim=1)  # Log softmax for KL
    target_probs = F.softmax(target_gap, dim=1)

    # Compute KL divergence (batchmean = average over batch)
    kl_div = F.kl_div(input_probs, target_probs, reduction='batchmean')

    return kl_div.item()

## KL-divergence Less aggressive than Global Average pooling 
def kl_divergence_tamed(input_, target_, pool_size=(4, 4), stride=2):
    """
    Compute KL divergence between two activation tensors using a tamed version of average pooling.
    
    The steps are:
      1. Convert numpy arrays (assumed shape [B, C, H, W]) to torch tensors.
      2. Apply adaptive average pooling with pool_size (e.g., (2,2)) to retain spatial structure.
      3. For each spatial location in the pooled output, compute:
         - log_softmax (input) and softmax (target) along the channel dimension.
         - KL divergence for that location.
      4. Average the KL divergence over the pooled spatial locations.
    
    Args:
        input_ (np.ndarray): Activation tensor from generation t (shape: [B, C, H, W]).
        target_ (np.ndarray): Activation tensor from generation t+1 (same shape).
        pool_size (tuple): using average pooling 2d inplace of adaptive average pooling
        
    Returns:
        float: Averaged KL divergence over the spatial positions.
    """
    ## make their shape equal
    input_l, target_l = input_.shape[0], target_.shape[0]
    limit = min(input_l, target_l)
    # Convert numpy arrays to float tensors
    input_tensor = torch.from_numpy(input_[:limit]).float()
    target_tensor = torch.from_numpy(target_[:limit]).float()

    # Apply adaptive average pooling with the specified pool_size
    input_pooled = F.avg_pool2d(input_tensor, kernel_size=pool_size, stride=stride)
    target_pooled = F.avg_pool2d(target_tensor, kernel_size=pool_size, stride=stride)
    
    # Get pooled spatial dimensions (e.g., 2 x 2)
    B, C, H_out, W_out = input_pooled.shape

    # Reshape to combine spatial dimensions into one: shape [B, C, L] where L = H_out * W_out
    L = H_out * W_out
    input_pooled = input_pooled.view(B, C, L)
    target_pooled = target_pooled.view(B, C, L)
    
    # Compute KL divergence per spatial location, then average
    kl_total = 0.0
    for i in range(L):
        # For the i-th spatial location across the batch, compute the probability distributions
        # Compute log_softmax on the input and softmax on the target for stability
        log_input = F.log_softmax(input_pooled[:, :, i], dim=1)
        target_probs = F.softmax(target_pooled[:, :, i], dim=1)
        
        # Compute KL divergence for this spatial location with batchmean reduction
        kl_i = F.kl_div(log_input, target_probs, reduction='batchmean')
        kl_total += kl_i
    
    # Average the KL divergence across the L spatial positions
    kl_avg = kl_total / L
    return kl_avg.item()

