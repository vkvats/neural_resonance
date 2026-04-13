import numpy as np
# import ot
import torch
# from geomloss import SamplesLoss
from sklearn.neighbors import NearestNeighbors
from utils import *
from itertools import combinations

class UGVEvaluator:
    """
    Evaluator for the Unified Geometric-Variance (UGV) metric,
    with selectable inter-class distance method ('euclidean', 'sinkhorn', or 'geom'),
    and added Participation Ratio computation.
    """
    def __init__(self, X0, labels0,
                 k_neighbors=10,
                 top_k_classes=None,
                 inter_method='euclidean',
                 sinkhorn_reg=0.1,
                 eps=1e-10):
        """
        Parameters
        ----------
        X0 : np.ndarray, shape (n0, d)
            Baseline latent vectors.
        labels0 : array-like, shape (n0,)
            Class labels for X0.
        k_neighbors : int
            Number of neighbors for intrinsic dimensionality.
        top_k_classes : int or None
            Consider only the top-K largest classes.
        inter_method : {'euclidean', 'sinkhorn', 'geom'}
            Method for inter-class distance.
        sinkhorn_reg : float
            Entropic regularization for Sinkhorn divergence.
        eps : float
            Small constant for numerical stability.
        """
        self.eps = eps
        self.k = k_neighbors
        self.top_k_classes = top_k_classes
        self.inter_method = inter_method
        self.sinkhorn_reg = sinkhorn_reg

        # Setup GeomLoss if needed
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if inter_method == 'geom':
            self.geom_loss = SamplesLoss("sinkhorn", p=2, blur=self.sinkhorn_reg, debias=True)

        # Baseline metrics
        self.id0 = self.compute_intrinsic_dim(X0)
        self.sigma0 = self.compute_intra_class_sigma(X0, labels0)
        self.inter0 = self.compute_inter_class_distance(X0, labels0)
        self.pr0 = self.compute_class_participation_ratio(X0, labels0)
        self.over_pr0 = self.compute_overall_participation_ratio(X0)
        # print(self.inter0, self.pr0, self.over_pr0, self.id0)
        self.m0 = {
            'intrinsic_dim': self.id0,
            'intra_sigma': self.sigma0,
            'inter_dist': self.inter0,
            'participation_ratio': self.pr0,
            'overall_pr': self.over_pr0,
            'UGV': 1.0
        }
        print(self.m0)
        self.manifold = get_manifold_dict()
        self.manifold = add_metric2dict(self.manifold, self.m0 )
        print(f"Manifold dictionary created and Gen 0 added...")

    def compute_intrinsic_dim(self, X):
        nbrs = NearestNeighbors(n_neighbors=self.k + 1).fit(X)
        distances, _ = nbrs.kneighbors(X)
        dists = distances[:, 1:]
        m = self.k
        log_terms = [np.log((dists[:, m-1] + self.eps) / (dists[:, j-1] + self.eps))
                     for j in range(1, m)]
        avg_log = np.mean(np.stack(log_terms, axis=1))
        return 1.0 / (avg_log + self.eps)

    def compute_intra_class_sigma(self, X, labels):
        classes = np.unique(labels)
        if self.top_k_classes and len(classes) > self.top_k_classes:
            counts = {c: np.sum(labels == c) for c in classes}
            classes = sorted(classes, key=lambda c: counts[c], reverse=True)[:self.top_k_classes]
        sigmas = []
        for c in classes:
            Xc = X[labels == c]
            if Xc.shape[0] < 2:
                continue
            diffs = Xc - Xc.mean(axis=0)
            sigmas.append(np.sqrt(np.mean((diffs**2).sum(axis=1)) + self.eps))
        return float(np.mean(sigmas)) if sigmas else self.eps

    def compute_overall_participation_ratio(self, X):
        """Compute global Participation Ratio of X."""
        cov = np.cov(X.T)
        eigs = np.linalg.eigvalsh(cov)
        pr = (np.sum(eigs)**2) / (np.sum(eigs**2) + self.eps)
        return pr
    
    def compute_class_participation_ratio(self, X, labels):
        """Compute per-class Participation Ratio and then average."""
        classes = np.unique(labels)
        if self.top_k_classes and len(classes) > self.top_k_classes:
            counts = {c: np.sum(labels == c) for c in classes}
            classes = sorted(classes, key=lambda c: counts[c], reverse=True)[:self.top_k_classes]
        pr_list = []
        for c in classes:
            Xc = X[labels == c]
            if Xc.shape[0] < 2:
                continue
            cov = np.cov(Xc.T)
            eigs = np.linalg.eigvalsh(cov)
            pr = (np.sum(eigs)**2) / (np.sum(eigs**2) + self.eps)
            pr_list.append(pr)
        return pr_list if pr_list else self.eps

    def compute_inter_class_distance(self, X, labels):
        if self.inter_method == 'euclidean':
            return self._euclidean_inter(X, labels)
        elif self.inter_method == 'sinkhorn':
            return self._sinkhorn_inter(X, labels)
        elif self.inter_method == 'geom':
            return self._geom_inter(X, labels)
        else:
            raise ValueError(f"Unknown inter_method {self.inter_method}")

    def _euclidean_inter(self, X, labels):
        classes = np.unique(labels)
        if self.top_k_classes and len(classes) > self.top_k_classes:
            counts = {c: np.sum(labels == c) for c in classes}
            classes = sorted(classes, key=lambda c: counts[c], reverse=True)[:self.top_k_classes]
        centroids = [X[labels == c].mean(axis=0) for c in classes if np.any(labels == c)]
        centroids = np.stack(centroids, axis=0)
        dists = np.linalg.norm(centroids[:, None] - centroids[None, :], axis=2)
        mask = ~np.eye(len(centroids), dtype=bool)
        return float(np.mean(dists[mask]))

    def _sinkhorn_inter(self, X, labels):
        classes = np.unique(labels)
        if self.top_k_classes and len(classes) > self.top_k_classes:
            counts = {c: np.sum(labels == c) for c in classes}
            classes = sorted(classes, key=lambda c: counts[c], reverse=True)[:self.top_k_classes]
        divergences = []
        for c1, c2 in combinations(classes, 2):
            X1, X2 = X[labels == c1], X[labels == c2]
            n1, n2 = len(X1), len(X2)
            if n1 < 1 or n2 < 1:
                continue
            a, b = np.ones(n1)/n1, np.ones(n2)/n2
            M12 = ot.dist(X1, X2)
            M11 = ot.dist(X1, X1)
            M22 = ot.dist(X2, X2)
            sink12 = ot.sinkhorn2(a, b, M12, self.sinkhorn_reg)
            sink11 = ot.sinkhorn2(a, a, M11, self.sinkhorn_reg)
            sink22 = ot.sinkhorn2(b, b, M22, self.sinkhorn_reg)
            divergences.append(sink12 - 0.5*(sink11 + sink22))
        return float(np.mean(divergences)) if divergences else self.eps

    def _geom_inter(self, X, labels):
        divergences = []
        classes = np.unique(labels)
        if self.top_k_classes and len(classes) > self.top_k_classes:
            counts = {c: np.sum(labels == c) for c in classes}
            classes = sorted(classes, key=lambda c: counts[c], reverse=True)[:self.top_k_classes]
        for c1, c2 in combinations(classes, 2):
            X1, X2 = X[labels == c1], X[labels == c2]
            if X1.size == 0 or X2.size == 0:
                continue
            x1 = torch.from_numpy(X1).float().to(self.device)
            x2 = torch.from_numpy(X2).float().to(self.device)
            a = torch.full((len(X1),), 1/len(X1), device=self.device)
            b = torch.full((len(X2),), 1/len(X2), device=self.device)
            divergences.append(self.geom_loss(a, x1, b, x2).item())
        return float(np.mean(divergences)) if divergences else self.eps

    def evaluate(self, X, labels):
        id_m = self.compute_intrinsic_dim(X)
        sigma_m = self.compute_intra_class_sigma(X, labels)
        inter_m = self.compute_inter_class_distance(X, labels)
        pr_m = self.compute_class_participation_ratio(X, labels)
        over_pr_m = self.compute_overall_participation_ratio(X)

        ugv = (id_m / (self.id0 + self.eps)) * \
              (sigma_m / (self.sigma0 + self.eps)) * \
              (inter_m / (self.inter0 + self.eps))

        metrics =  {
            'intrinsic_dim': id_m,
            'intra_sigma': sigma_m,
            'inter_dist': inter_m,
            'participation_ratio': pr_m,
            'overall_pr': over_pr_m,
            'UGV': ugv
        }
        ## add metric to dict
        self.manifold = add_metric2dict(self.manifold, metrics )
        return self.manifold
    
################################ estimate optimal K for a given data ############################
def compute_id_for_K_range(X, k_min=5, k_max=50, step=1, eps=1e-8):
    """
    Compute Levina-Bickel intrinsic dimension estimates for K in [k_min, k_max].
    Returns arrays Ks and Ms (estimated dimensions).
    """
    Ks = np.arange(k_min, k_max + 1, step)
    Ms = []
    for K in Ks:
        print(f"Estimating Dims for K: {K}")
        # Nearest neighbors distances
        nbrs = NearestNeighbors(n_neighbors=K + 1).fit(X)
        distances, _ = nbrs.kneighbors(X)
        dists = distances[:, 1:]  # drop self-distance
        # Compute MLE estimate for this K
        log_terms = [(np.log((dists[:, K-1] + eps) / (dists[:, j-1] + eps)))
                     for j in range(1, K)]
        avg_log = np.mean(np.stack(log_terms, axis=1))
        Ms.append(1.0 / (avg_log + eps))
    return Ks, np.array(Ms)

def compute_dims(X, K=45, eps=1e-8):
    """
    Compute Levina-Bickel intrinsic dimension estimates for K in [k_min, k_max].
    Returns arrays Ks and Ms (estimated dimensions).
    """
    # Nearest neighbors distances
    nbrs = NearestNeighbors(n_neighbors=K + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)
    dists = distances[:, 1:]  # drop self-distance
    # Compute MLE estimate for this K
    log_terms = [(np.log((dists[:, K-1] + eps) / (dists[:, j-1] + eps)))
                    for j in range(1, K)]
    avg_log = np.mean(np.stack(log_terms, axis=1))
    Ms = 1.0 / (avg_log + eps)
    return Ms

def compute_overall_participation_ratio(X,eps=1e-8):
    """Compute global Participation Ratio of X."""
    cov = np.cov(X.T)
    eigs = np.linalg.eigvalsh(cov)
    pr = (np.sum(eigs)**2) / (np.sum(eigs**2) + eps)
    return pr