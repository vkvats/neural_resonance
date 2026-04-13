import numpy as np

## Distribution level mean-ratio
def estimate_quadratic_lambda(features_prev: np.ndarray,
                      features_next: np.ndarray,
                      method: str = "ratio_of_means",
                      percentile: float | None = None,
                      p: int = 2) -> float:

    if features_prev.shape != features_next.shape:
        raise ValueError("Input arrays must have the same shape and dtype")
    if features_prev.ndim != 2:
        raise ValueError("Feature arrays must be 2-D (N, d)")

    # squared L2 norms row-wise
    norm2_prev = np.sum(features_prev**p, axis=1)
    norm2_next = np.sum(features_next**p, axis=1)

    if method == "ratio_of_means":
        return float(norm2_next.mean() / (norm2_prev.mean() + 1e-12))
    elif method == 'worst-case': 
        ratios = norm2_next / (norm2_prev + eps)
        if percentile is None:
            return float(np.max(ratios))
        else:
            if not (0 < percentile <= 100):
                raise ValueError("percentile must be in (0, 100]")
            return float(np.percentile(ratios, percentile))
    elif method == "mean_of_ratios":
        ratios = norm2_next / (norm2_prev + 1e-12)
    else:
        raise ValueError("method must be 'ratio_of_means' or 'mean_of_ratios'")

## Empirical drift for Polynomial (sub-geometric) ergodicity 
import numpy as np
from typing import Literal

def empirical_drift(features_prev: np.ndarray,
                    features_next: np.ndarray,
                    p: int = 2):
    """
    One-step empirical drift for the Lyapunov function
        V_p(x) = 1 + ||x||^p.

    ΔV = Agg_i [ V_p(x'ᵢ) − V_p(xᵢ) ]

    Parameters
    ----------
    features_prev : (N, d) ndarray
        Feature vectors at generation g.
    features_next : (N, d) ndarray
        Corresponding feature vectors at generation g+1.
    p : int >= 1
        Power in the Lyapunov function.
    aggregate : {"mean", "max"}
        Aggregate over the N per-sample drifts.
        • "mean" → average drift  (useful for stationarity check)
        • "max"  → worst-case drift (useful for Lyapunov diagnostics)

    Returns
    -------
    float
        Empirical drift according to the chosen aggregate.
    """
    if features_prev.shape != features_next.shape:
        raise ValueError("Input arrays must have identical shape")
    if p < 1:
        raise ValueError("p must be positive")

    # squared-norms
    norm_prev = np.linalg.norm(features_prev, axis=1)
    norm_next = np.linalg.norm(features_next, axis=1)

    V_prev = 1.0 + norm_prev ** p
    V_next = 1.0 + norm_next ** p
    delta  = V_next - V_prev                          # per-sample drift

    return float(delta.mean()), float(delta.max())





