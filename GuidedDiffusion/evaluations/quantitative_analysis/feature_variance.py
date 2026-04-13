import torch
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F

## ----------------------- Intra-Class Feature variance ------------------------------
class FeatureVarianceAnalysis:
    "Track variance of the features and its centroid for each class label"
    def __init__(self):          
        # Initialize lists for computed metrics
        self.mean_variances = None
        self.covariances = None
        self.centroids = None
        self.weighted_centroids = None

    ## Compute Class variance in feature space.
    def _class_variance(self, features, method="GAP", poolsize=4, stride=2):
        """
        Compute the per-generation mean variance and covariance matrices.
        Stores results in self.mean_variances and self.covariances.
        """
        # If features have spatial dimensions (e.g., [B, C, H, W]), flatten spatial dims with GAP
        if features.dim() > 2:
            # Assume shape is [B, C, H, W]
            if method == "GAP": 
                features = torch.flatten(F.adaptive_avg_pool2d(features, (1, 1)), start_dim=1)
            elif method == "tamed-GAP": 
                features = torch.flatten(F.avg_pool2d(features, kernel_size=poolsize, stride=stride), start_dim=1)
        
        var = features.var(dim=0) ## Dim=0 as we need to estimate variance across examples.
        mean_var = var.mean().item()
        self.mean_variances = mean_var
        ## Covariance matrix
        # cov_matrix = torch.cov(features.T)
        # self.covariances = cov_matrix.detach().numpy()
    
    ## Equally weighted centroid vector estimation 
    def _centroids(self, features, method="GAP", poolsize=4, stride=2):
        """
        Compute centroids for each generation.
        Stores the centroids in self.centroids.
        """
        if features.dim() > 2:
            # Use global average pooling if features have spatial dimensions.
            if method == "GAP": 
                features = torch.flatten(F.adaptive_avg_pool2d(features, (1, 1)), start_dim=1)
            elif method == "tamed-GAP": 
                features = torch.flatten(F.avg_pool2d(features, kernel_size=poolsize, stride=stride), start_dim=1)
        centroid = features.mean(dim=0)
        self.centroids = centroid.detach().numpy()

    ## Weighted centroid vector estimation
    def _weighted_centroid(self, feature_maps):
        """
        Compute the centroid of feature maps using weighted pooling.
        
        The weights are computed as the L2 norm of the activations across channels for each spatial location.
        
        Args:
            feature_maps (torch.Tensor): Tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Centroid vector of shape (C,).
        """
        # B, C, H, W = feature_maps.shape
        if feature_maps.dim() > 2:
            # Compute L2 norm over channels for each spatial location -> shape (B, 1, H, W)
            weights = torch.norm(feature_maps, p=2, dim=1, keepdim=True)
            # Normalize weights spatially (so that they sum to 1 per sample)
            weights_sum = weights.sum(dim=[2, 3], keepdim=True) + 1e-6  # avoid division by zero
            normalized_weights = weights / weights_sum

            # Compute weighted sum over spatial dimensions
            weighted_features = feature_maps * normalized_weights  # shape (B, C, H, W)
            pooled_weighted = weighted_features.sum(dim=[2, 3])       # shape (B, C)

            # Average over batch to get the centroid
            centroid = pooled_weighted.mean(dim=0)
            self.weighted_centroids = centroid.detach().numpy()
        else: 
            # If features are already flattened, compute the centroid directly
            centroid = feature_maps.mean(dim=0)
            self.weighted_centroids = centroid.detach().numpy()

    ## Compute class variance, centroids and weighted centroids in feature space.
    def compute(self, features, method="GAP", kernel=4, stride=2): 
        features = torch.from_numpy(features).float()
        self._class_variance(features, 
                             method=method, 
                             poolsize=kernel, 
                             stride=stride) 
        # self._centroids(features, 
        #                 method=method, 
        #                 poolsize=kernel, 
        #                 stride=stride) 
        # self._weighted_centroid(features)
        return self.mean_variances #, self.covariances, self.centroids, self.weighted_centroids

## Estimate Image Mean and STD
def computer_img_mean_std(imgs): 
    img_mean = np.mean(imgs, axis=0)
    img_std = np.std(imgs, axis=0)
    return img_mean, img_std
