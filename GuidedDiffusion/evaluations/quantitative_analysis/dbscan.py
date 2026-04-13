import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

## DBSCAN Clusterer
# A simple wrapper around the DBSCAN implementation in scikit-learn.
# This class provides a simple interface to fit DBSCAN on a set of features and retrieve the cluster labels.
# It also provides a method to get the number of clusters detected (excluding noise points labeled as -1).
# Note: This class is intended for educational purposes and may not be suitable for production use.
# Other possible metrics: ‘cosine’, ‘euclidean’, ‘l1’, ‘l2’
# More info: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise_distances.html#sklearn.metrics.pairwise_distances

class DBSCANClusterer:
    def __init__(self, eps=0.5, min_samples=5, metric='euclidean'):
        """
        Initialize the DBSCAN clusterer.
        
        Parameters:
        - eps (float): The maximum distance between two samples for them to be considered as in the same neighborhood.
        - min_samples (int): The number of samples (or total weight) in a neighborhood for a point to be considered as a core point.
        - metric (str): The metric to use for distance computation.
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_labels = None

    def fit(self, features):
        """
        Fit DBSCAN to the provided features.
        
        Parameters:
        - features (np.ndarray): 2D array of shape (n_samples, n_features) representing the extracted features.
        
        Returns:
        - labels (np.ndarray): Cluster labels for each sample. Noise is labeled as -1.
        """
        # Initialize and run DBSCAN
        dbscan = DBSCAN(eps=self.eps, 
                        min_samples=self.min_samples, 
                        metric=self.metric)
        self.cluster_labels = dbscan.fit_predict(features)
        return self.cluster_labels

    def get_num_clusters(self):
        """
        Returns the number of clusters found (excluding noise points labeled as -1).
        
        Returns:
        - num_clusters (int): Number of clusters detected.
        """
        if self.cluster_labels is None:
            raise ValueError("The model has not been fitted yet. Call the 'fit' method first.")
        
        # Exclude noise (-1 label) from the count
        unique_labels = set(self.cluster_labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)
        return len(unique_labels)

## Mode estimation using DBSCAN
def estimate_modes(features, eps=0.5, min_samples=10, scale_features=True):
    """
    Estimates the number of clusters/modes in a set of features using DBSCAN.
    
    The function optionally scales the features to ensure that differences in magnitude 
    do not affect clustering performance, which improves the mathematical stability of the estimation.
    
    Args:
        features (np.ndarray): Array of shape (n_samples, n_features) containing the features.
        eps (float): The maximum distance between two samples for one to be considered as 
                     in the neighborhood of the other.
        min_samples (int): The number of samples in a neighborhood for a point to be considered 
                           as a core point.
        scale_features (bool): If True, apply StandardScaler to features before clustering.
    
    Returns:
        int: The number of clusters (modes) detected, excluding the noise cluster.
    """
    # Ensure input is a numpy array of float type.
    features = np.asarray(features, dtype=np.float64)
    
    # Optionally scale features to zero mean and unit variance.
    if scale_features:
        features = StandardScaler().fit_transform(features)
    
    # Perform DBSCAN clustering.
    dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    labels = dbscan.fit_predict(features)
    
    # Count unique clusters, excluding noise (label == -1)
    unique_labels = set(labels)
    if -1 in unique_labels:
        unique_labels.remove(-1)
    num_clusters = len(unique_labels)
    
    return num_clusters