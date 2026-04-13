import os
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models
from kldiv import kl_divergence  # assume this takes numpy arrays
from sklearn.manifold import TSNE

def load_generations(number):
    file_a = f"/nfs/thundurus/data/md0/InfDiffImgNetConditonal/samples/imgnet{number}/samples_50000x128x128x3.npz"
    arr_a = np.load(file_a,allow_pickle='TRUE')
    arr_a = (arr_a["arr_0"] + 1.0)* 127.50
    return arr_a

def estimate_var(features): 
    var = features.var(axis=0) ## Dim=0 as we need to estimate variance across examples.
    mean_var = var.mean().item()
    return mean_var

def compute_tsne(features, perplexity=30, n_components=2):
   
    # t-SNE Embedding
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    tsne_embedding = tsne.fit_transform(features)

    return tsne_embedding 

def extract_features(imgs_, model, device, batch_size=64):
    """
    Given two NumPy arrays of images (prev and curr), extract InceptionV3 features
    (high-level and pre-logits) in batches.
    
    Returns:
        high_prev, pre_prev, high_curr, pre_curr: torch.Tensor of shapes
          (N, D_high), (N, D_pre), (N, D_high), (N, D_pre)
    """
    N = imgs_.shape[0]
    high_, pre_ = [], []
    
    for i in range(0, N, batch_size):
        # slice batch
        batch_ = imgs_[i:i+batch_size]
        # to torch, permute, normalize, resize
        def prep(x_np):
            x = torch.from_numpy(x_np).permute(0,3,1,2).float()
            if x.max()>1.0:
                x = x/255.0
            x = F.interpolate(x, size=(299,299), mode='bilinear', align_corners=False)
            mean = torch.tensor([0.485,0.456,0.406],device=device).view(1,3,1,1)
            std  = torch.tensor([0.229,0.224,0.225],device=device).view(1,3,1,1)
            return ((x.to(device)-mean)/std)
        
        inp_ = prep(batch_)

        
        # forward both through model hooks
        with torch.no_grad():
            _ = model(inp_)
            feat_high = model.features['high'].flatten(1).cpu()
            feat_pre  = model.features['pre'].flatten(1).cpu()
        
        high_.append(feat_high)
        pre_ .append(feat_pre)

    
    return (torch.cat(high_, dim=0),
            torch.cat(pre_,  dim=0))

def extract_features_batch(imgs_prev_np, imgs_curr_np, model, device, batch_size=64):
    """
    Given two NumPy arrays of images (prev and curr), extract InceptionV3 features
    (high-level and pre-logits) in batches.
    
    Returns:
        high_prev, pre_prev, high_curr, pre_curr: torch.Tensor of shapes
          (N, D_high), (N, D_pre), (N, D_high), (N, D_pre)
    """
    N = imgs_prev_np.shape[0]
    high_prev, pre_prev = [], []
    high_curr, pre_curr = [], []
    
    for i in range(0, N, batch_size):
        # slice batch
        batch_prev = imgs_prev_np[i:i+batch_size]
        batch_curr = imgs_curr_np[i:i+batch_size]
        # to torch, permute, normalize, resize
        def prep(x_np):
            x = torch.from_numpy(x_np).permute(0,3,1,2).float()
            if x.max()>1.0:
                x = x/255.0
            x = F.interpolate(x, size=(299,299), mode='bilinear', align_corners=False)
            mean = torch.tensor([0.485,0.456,0.406],device=device).view(1,3,1,1)
            std  = torch.tensor([0.229,0.224,0.225],device=device).view(1,3,1,1)
            return ((x.to(device)-mean)/std)
        
        inp_prev = prep(batch_prev)
        inp_curr = prep(batch_curr)
        
        # forward both through model hooks
        with torch.no_grad():
            _ = model(inp_prev)
            feat_prev_high = model.features['high'].flatten(1).cpu()
            feat_prev_pre  = model.features['pre'].flatten(1).cpu()
            _ = model(inp_curr)
            feat_curr_high = model.features['high'].flatten(1).cpu()
            feat_curr_pre  = model.features['pre'].flatten(1).cpu()
        
        high_prev.append(feat_prev_high)
        pre_prev .append(feat_prev_pre)
        high_curr.append(feat_curr_high)
        pre_curr .append(feat_curr_pre)
    
    return (torch.cat(high_prev, dim=0),
            torch.cat(pre_prev,  dim=0),
            torch.cat(high_curr, dim=0),
            torch.cat(pre_curr,  dim=0))


def batch_kl_divergence(feat_prev, feat_curr, batch_size=512):
    """
    Compute KL divergence between two torch.Tensor feature sets in batches.
    feat_prev and feat_curr are of shape (N, D). Returns scalar KL.
    """
    N = feat_prev.shape[0]
    total = 0.0
    for i in range(0, N, batch_size):
        a = feat_prev[i:i+batch_size].numpy()
        b = feat_curr[i:i+batch_size].numpy()
        kl = kl_divergence(input_=a, target_=b)
        total += kl * a.shape[0]
    return total / N


def compute_generation_pair_kl(imgs_prev_np, imgs_curr_np,
                               device="cuda:0",
                               feat_batch_size=64,
                               kl_batch_size=512):
    """
    Given two generations of images (NumPy arrays shape (N,H,W,3)), compute
    overall KL divergence of Inception features by batching:
      1) Extract features in chunks via extract_features_batch
      2) Compute KL(face_prev, feat_curr) for high-level and pre-logits via batch_kl_divergence
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    # load model once
    model = models.inception_v3(pretrained=True, aux_logits=True).to(device)
    model.eval()
    # attach hooks
    model.features = {}
    def hook_high(m, i, o): model.features['high'] = o.detach()
    def hook_pre (m, i, o): model.features['pre']  = i[0].detach()
    model.Mixed_7c.register_forward_hook(hook_high)
    model.fc.register_forward_hook(hook_pre)
    
    # extract all features
    print("Extracting features from InceptionV3...")
    high_prev, pre_prev, high_curr, pre_curr = extract_features_batch(
        imgs_prev_np, imgs_curr_np, model, device, batch_size=feat_batch_size
    )
    
    # compute KL divergences
    print("Estimating KL-divergence")
    kl_high = batch_kl_divergence(high_prev, high_curr, batch_size=kl_batch_size)
    kl_pre  = batch_kl_divergence(pre_prev,  pre_curr,  batch_size=kl_batch_size)
    
    return kl_high, kl_pre

def compute_combined_tnse(imgs_,
                 device="cuda:0",
                 feat_batch_size=64):

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    # load model once
    model = models.inception_v3(pretrained=True, aux_logits=True).to(device)
    model.eval()
    # attach hooks
    model.features = {}
    def hook_high(m, i, o): model.features['high'] = o.detach()
    def hook_pre (m, i, o): model.features['pre']  = i[0].detach()
    model.Mixed_7c.register_forward_hook(hook_high)
    model.fc.register_forward_hook(hook_pre)
    
    # extract all features
    print("Extracting features from InceptionV3...")
    high_, pre_ = extract_features(imgs_, model, device, 
                                   batch_size=feat_batch_size)
    
    # compute KL divergences
    print("Estimating t-SNE for High level features")
    tsne_high = compute_tsne(high_, perplexity=30, n_components=2)
    print("Estimating t-SNE for pre-classification level features")
    tsne_pre  = compute_tsne(pre_, perplexity=30, n_components=2)
    
    return tsne_high, tsne_pre

def compute_feat_var(imgs_,
                 device="cuda:0",
                 feat_batch_size=64):

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    # load model once
    model = models.inception_v3(pretrained=True, aux_logits=True).to(device)
    model.eval()
    # attach hooks
    model.features = {}
    def hook_high(m, i, o): model.features['high'] = o.detach()
    def hook_pre (m, i, o): model.features['pre']  = i[0].detach()
    model.Mixed_7c.register_forward_hook(hook_high)
    model.fc.register_forward_hook(hook_pre)
    
    # extract all features
    print("Extracting features from InceptionV3...")
    high_, pre_ = extract_features(imgs_, model, device, 
                                   batch_size=feat_batch_size)
    
    # compute KL divergences
    print("Estimating Variance for High level features")
    var_high = estimate_var(high_)
    print("Estimating Variance for pre-classification level features")
    var_pre  = estimate_var(pre_)
    
    return var_high, var_pre


# Example of use:
if __name__ == "__main__":
    variance_dict = {
        "high": [],
        "pre": [],
        "gens":[]
    }

    ## Variance Estimation
    print("Estimation latent feature Variance on ImageNet model using Inception V3")
    gens = range(1,11)
    variance_dict['gens'].extend(gens)
    for gen in gens: 
        print(f"Loading images from generation:{gen}")
        var_high, var_pre = compute_feat_var(load_generations(gen), device="cuda:2", feat_batch_size=64)
        variance_dict['high'].append(var_high)
        variance_dict['pre'].append(var_pre)
        ## Save intermediate results
        np.savez(f"/nfs/thundurus/data/md0/InfDiffImgNetConditonal/samples/variance_latent_1t010", variance_dict)

    # ## Estimate Combined t-SNE
    # print("Estimation t-SNE on ImageNet model using Inception V3")
    # input_imges = []
    # gens = [1,5,10]
    # for gen in gens: 
    #     print(f"Loading images from generation:{gen}")
    #     input_imges.extend(load_generations(gen))
    # ## t-SNE call 
    # gens = np.array(gens)
    # input_imges = np.stack(input_imges, axis=0)
    # print(f"Input images shape: {input_imges.shape}")
    # tsne_high, tsne_pre = compute_combined_tnse(input_imges, device="cuda:2", feat_batch_size=64)
    # np.savez(f"/nfs/thundurus/data/md0/InfDiffImgNetConditonal/samples/combined_cond_tsne", gens, tsne_high, tsne_pre)



    ## KL-divergence Estimation 
    # #  load two generations
    # kl_high, kl_pre = [], []
    # for gen in range(2, 11): 
    #     A1 = load_generations(gen-1)
    #     A2 = load_generations(gen)
    #     ## Compute KL-divergence
    #     kh, kp = compute_generation_pair_kl(
    #         A1, A2,
    #         device="cuda:3",
    #         feat_batch_size=128,
    #         kl_batch_size=1024
    #     )
    #     print(f"KL High: {kh:.4f}, KL Pre: {kp:.4f}")
    #     kl_high.append(kh)
    #     kl_pre.append(kp)
    #     ## Save
    #     np.savez(f"/nfs/thundurus/data/md0/InfDiffImgNetConditonal/samples/Cond_imgnet_1to10.npy", kl_high, kl_pre)


