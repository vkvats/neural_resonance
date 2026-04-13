import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors


def estimate_local_intrinsic_dimensionality(features, k=20):
    """
    Estimate the local intrinsic dimensionality (LID) for each point using k-nearest neighbors.
    This implementation uses the maximum likelihood estimator proposed by Levina and Bickel (2005).
    
    Args:
        features (np.ndarray): Array of shape (n_samples, n_features).
        k (int): Number of nearest neighbors to use.
        
    Returns:
        np.ndarray: Array of LID estimates for each sample.
    """
    n_samples = features.shape[0]
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(features)
    distances, _ = nbrs.kneighbors(features)
    # distances: shape (n_samples, k); first column is 0 (distance to self)
    lids = []
    eps = 1e-10  # small constant to avoid division by zero
    for i in range(n_samples):
        d_i = distances[i, 1:k]  # ignore the zero distance to self
        d_k = distances[i, k-1]
        # Maximum Likelihood Estimate for LID:
        lid = -1.0 / (np.mean(np.log((d_i + eps) / (d_k + eps))) + eps)
        lids.append(lid)
    return np.array(lids)


def compute_manifold_metrics(features, pca_threshold=0.9, perplexity=30, k=20, n_components=2):
    """
    For each generation in generation_features_list, compute:
      - PCA: cumulative explained variance and number of components needed to exceed pca_threshold.
      - t-SNE: 2D embedding of the features.
      - LID: Estimate of local intrinsic dimensionality for each sample and its average.
    
    Args:
        generation_features_list (list): List of numpy arrays, each of shape (n_samples, n_features),
                                           one per generation.
        pca_threshold (float): Fraction of variance to explain (e.g., 0.9 for 90%).
        perplexity (float): Perplexity for t-SNE.
        k (int): Number of nearest neighbors for LID estimation.
    
    Returns:
        dict: Dictionary with keys 'pca', 'tsne', 'lid'. Each is a list of length equal to the number
              of generations, containing the computed metrics for that generation.
              - metrics['pca'][i] is a dict with keys 'cum_variance' (1D array) and 'n_components' (int).
              - metrics['tsne'][i] is the 2D embedding (array of shape (n_samples, 2)).
              - metrics['lid'][i] is a dict with keys 'lids' (array of LID estimates) and 'avg_lid' (float).
    """
    # PCA Analysis
    # pca = PCA()
    # pca.fit(features)
    # cum_variance = np.cumsum(pca.explained_variance_ratio_)
    # n_components_needed = np.searchsorted(cum_variance, pca_threshold) + 1
    
    # t-SNE Embedding
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    tsne_embedding = tsne.fit_transform(features)
    
    # LID Estimation
    # lids = estimate_local_intrinsic_dimensionality(features, k=k)
    # avg_lid = np.mean(lids)
    
    return tsne_embedding #(cum_variance, n_components_needed, tsne_embedding, lids, avg_lid)