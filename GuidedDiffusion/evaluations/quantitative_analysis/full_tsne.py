import argparse, sys, os, random, glob, math, warnings
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
# from cuml.manifold import TSNE as cuTSNE
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from utils import load_inception_model, load_input_files, round_, stacked_list_to_array, flatten_arr
from activations import ActivationReader

sys.path.insert(1, '/nfs/thundurus/data/md0/vkvats/DiffusionProcess/DiffusionModels/GuidedDiffusion/evaluations')
from mnistClassification.mnist_inception import MNISTInception

model = MNISTInception()

from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

#################################### CUDA t-sne #################################
import torch

def tsne_pytorch(
    X: torch.Tensor,
    dim: int = 2,
    perplexity: float = 30.0,
    n_iter: int = 2000,
    lr: float = 200.0,
    momentum: float = 0.5,
    final_momentum: float = 0.8,
    early_exaggeration: float = 12.0,
    exaggeration_iter: int = 250,
    device: str = 'cuda'
) -> torch.Tensor:
    """
    Basic t-SNE implementation in PyTorch (GPU).
    Warning: O(N^2) memory and compute; suitable for N up to ~10k–20k.
    
    Args:
        X: input tensor, shape (N, D), values on CPU or GPU.
        dim: output embedding dimension (default 2).
        perplexity: target perplexity for Gaussian affinities.
        n_iter: total number of iterations.
        lr: learning rate.
        momentum: initial momentum.
        final_momentum: momentum after early exaggeration.
        early_exaggeration: multiplier for P during initial iterations.
        exaggeration_iter: number of iterations to keep early exaggeration.
        device: 'cuda' or 'cpu'.
    
    Returns:
        Y: torch.Tensor, shape (N, dim), the embedded coordinates on device.
    """
    # Move data to device
    X = X.to(device)
    N, D = X.shape
    
    # 1. Compute pairwise squared distances in high-D
    sum_X = torch.sum(X * X, dim=1, keepdim=True)
    dist_sq = sum_X + sum_X.t() - 2.0 * (X @ X.t())
    dist_sq.fill_diagonal_(0)
    
    # 2. Compute P affinities with perplexity via binary search
    def compute_P(distances, perplexity, tol=1e-5, max_tries=50):
        N = distances.size(0)
        P = torch.zeros((N, N), device=device)
        logU = torch.log(torch.tensor(perplexity, device=device))
        for i in range(N):
            betamin, betamax = None, None
            beta = torch.tensor(1.0, device=device)
            D_i = distances[i, torch.arange(N) != i]
            for _ in range(max_tries):
                P_i = torch.exp(-D_i * beta)
                sum_P_i = torch.sum(P_i)
                H = torch.log(sum_P_i) + beta * torch.sum(D_i * P_i) / sum_P_i
                H_diff = H - logU
                if torch.abs(H_diff) < tol:
                    break
                if H_diff > 0:
                    betamin = beta.clone()
                    beta = beta * 2 if betamax is None else (beta + betamax) / 2
                else:
                    betamax = beta.clone()
                    beta = beta / 2 if betamin is None else (beta + betamin) / 2
            P[i, torch.arange(N) != i] = P_i / sum_P_i
        P = (P + P.t()) / (2.0 * N)
        return P
    
    P = compute_P(dist_sq, perplexity)
    P = P * early_exaggeration
    
    # 3. Initialize low-D embeddings Y
    Y = torch.randn(N, dim, device=device) * 1e-4
    Y_momentum = torch.zeros_like(Y, device=device)
    gains = torch.ones_like(Y, device=device)
    
    # 4. Gradient descent
    for iter in range(n_iter):
        # Compute pairwise distances in embedding space
        sum_Y = torch.sum(Y * Y, dim=1, keepdim=True)
        num = 1.0 / (1.0 + sum_Y + sum_Y.t() - 2.0 * (Y @ Y.t()))
        num.fill_diagonal_(0)
        Q = num / torch.sum(num)
        
        # Compute gradient: 4 * sum_j (P_ij - Q_ij) * num_ij * (Y_i - Y_j)
        PQ_diff = P - Q
        # force matrix: elementwise multiply PQ_diff and num
        forces = (PQ_diff * num)
        # gradient: 4 * [diag_row_sums(Y * force) - force @ Y]
        grad = torch.zeros_like(Y)
        grad = 4.0 * (torch.diag(torch.sum(forces, dim=1)) @ Y - forces @ Y)
        
        # Update gains (optional, like in original TSNE)
        gains = (gains + 0.2) * ((grad > 0) != (Y_momentum > 0)).float() + \
                (gains * 0.8) * ((grad > 0) == (Y_momentum > 0)).float()
        gains = gains.clamp(min=0.01)
        
        # Update momentum
        current_mom = momentum if iter < exaggeration_iter else final_momentum
        
        # Update Y with momentum and adaptive learning rate
        Y_momentum = current_mom * Y_momentum - lr * (gains * grad)
        Y = Y + Y_momentum
        Y = Y - torch.mean(Y, dim=0, keepdim=True)
        
        # Anneal early exaggeration
        if iter == exaggeration_iter:
            P = P / early_exaggeration
        
        # Optional: print progress
        if iter % 100 == 0 or iter == n_iter - 1:
            loss = torch.sum(P * torch.log((P + 1e-8) / (Q + 1e-8)))
            print(f"Iteration {iter+1}/{n_iter}, KL divergence = {loss.item():.4f}")
    
    return Y

####################################### SKlearn t-SNE ################################

def compute_tsne(features, perplexity=30, n_components=2):
   
    # t-SNE Embedding
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    tsne_embedding = tsne.fit_transform(features)

    return tsne_embedding 

# Example call:

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", help="path to the experiment file")
    ## used argument: ReferenceMOdelWeights, Checkpoints, GenerateDataFile, ActivationType, Perplexity, GeneratedDataBase
    args = parser.parse_args()
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()

    ## load the model 
    model = load_inception_model(model=model,
                                 model_weights_path=cfg.Eval.ReferenceModelWeights)
    ## Activateion extraction instance 
    activations = ActivationReader(cfg=cfg)
    ## List of all generations
    model_start, model_end = cfg.Eval.Checkpoints
    all_models = [1,25,50,75,100,125,150,175,200,225,250] #range(model_start, model_end+1, 1)
    all_images = []
    ## Iterate over the list of generations to collect all images
    for model_no in all_models: 
        data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_no}/{cfg.Eval.GeneratedDataFile}"
        input_gen = load_input_files(data_path, adjust_range=True)
        all_images.append(input_gen)
    all_images = stacked_list_to_array(list_=all_images)
    print(f"All images: {all_images.shape}")
    ## Extrac feagtures
    sp1, sp2, sp3 = activations.compute(eval_model=model,
                                        inputs=all_images,
                                        activation_type=cfg.Eval.ActivationType)
    sp1 = flatten_arr(sp1)
    sp2 = flatten_arr(sp2)
    sp3 = flatten_arr(sp3)
    ## Perform t-SNE
    all_embeddings = {}
    all_embeddings["gens"] = all_models
    print("Estimating overall t-SNE for SP1")
    embeddings1 = compute_tsne(sp1, perplexity=cfg.Eval.Manifold.Perplexity)
    all_embeddings["emb1"] = embeddings1
    np.savez(f"{cfg.Eval.GeneratedDataBase}/tsne_fw_1to250.npz", embeddings=all_embeddings)

    print("Estimating overall t-SNE for SP2")
    embeddings2 = compute_tsne(sp2, perplexity=cfg.Eval.Manifold.Perplexity)
    all_embeddings["emb2"] = embeddings2
    np.savez(f"{cfg.Eval.GeneratedDataBase}/tsne_fw_1to250.npz", embeddings=all_embeddings)
    
    print("Estimating overall t-SNE for SP3")
    embeddings3 = compute_tsne(sp3, perplexity=cfg.Eval.Manifold.Perplexity)
    all_embeddings["emb3"] = embeddings3
    np.savez(f"{cfg.Eval.GeneratedDataBase}/tsne_fw_1to250.npz", embeddings=all_embeddings)
    
