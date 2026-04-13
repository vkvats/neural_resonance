import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models
from kldiv import kl_divergence, kl_divergence_gap, kl_divergence_tamed
from sklearn.manifold import TSNE
from fid import FIDStatistics
from utils import load_inception_model, load_input_files, round_, stacked_list_to_array, flatten_arr


def load_generations(number):
    file_a = f"/nfs/thundurus/data/md0/CycleGAN/recreated_As_{number}.npy"
    file_b = f"/nfs/thundurus/data/md0/CycleGAN/recreated_Bs_{number}.npy"
    gen_As = np.load(file_a,allow_pickle='TRUE')
    gen_Bs = np.load(file_b,allow_pickle='TRUE')
    if gen_As.max() > 1.0:
        print("Inputs Normalized while loading!!")
        gen_As = gen_As / 255.0
    if gen_Bs.max() > 1.0:
        print("Inputs Normalized while loading!!")
        gen_Bs = gen_Bs / 255.0
    return gen_As, gen_Bs

def compute_tsne(features, perplexity=30, n_components=2):
   
    # t-SNE Embedding
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=42)
    tsne_embedding = tsne.fit_transform(features)

    return tsne_embedding 

## FIDs
def estiamte_fid(inputs, targets, RandomShuffle=False): 
    sp_high, sp_pre = inputs
    sp_high_prev, sp_pre_prev = targets 
    # print(sp_high.shape, sp_pre.shape)
    ## Flatten 
    fid_fn = FIDStatistics()
    if RandomShuffle: 
        np.random.shuffle(sp_high)
        np.random.shuffle(sp_pre)
        np.random.shuffle(sp_high_prev)
        np.random.shuffle(sp_pre_prev)
    ## FID related function calls 
    fid_score_list = fid_fn.compute(generated=(sp_pre.detach().cpu().numpy(),),
                                        referenced=(sp_pre_prev.detach().cpu().numpy(),))
    return fid_score_list[0] #, fid_score_list[1]

### Feature Extraction use an Inception V3 models
def extract_inception_v3_features(images_np, device=None):
    """
    Extracts two sets of features from a pretrained Inception v3 model:
      1) High-level feature map after Mixed_7c (shape [N, 2048, 8, 8])
      2) Pre-logits feature (input to the final FC, shape [N, 2048])

    Parameters
    ----------
    images_np : numpy.ndarray
        Array of shape (N, H, W, 3), dtype uint8 (0-255) or float (0-1).
    device : str or torch.device, optional
        Device to run inference on. Defaults to CUDA if available.

    Returns
    -------
    high_level_feats : torch.Tensor
        Feature map from Mixed_7c (N, 2048, 8, 8).
    pre_logits_feats : torch.Tensor
        Flattened features before the final FC (N, 2048).
    """
    # Convert to torch tensor and reshape channels
    imgs = torch.from_numpy(images_np).permute(0, 3, 1, 2).float()
    
    # Scale to [0,1] if needed
    if imgs.max() > 1.0:
        print("Inputs Normalized!!")
        imgs = imgs / 255.0
    
    # Resize to 299×299 for Inception
    imgs = F.interpolate(imgs, size=(299, 299), mode='bilinear', align_corners=False)
    
    # Normalize with Inception v3 mean/std
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    imgs = (imgs - mean) / std

    # Move to device
    device = device or (f'cuda:{device}' if torch.cuda.is_available() else 'cpu')
    imgs = imgs.to(device)

    # Load pretrained Inception v3
    model = models.inception_v3(pretrained=True, aux_logits=True).to(device)
    model.eval()

    # Containers for features
    features = {}

    # Hook for high-level feature map (Mixed_7c)
    def hook_mixed_7c(module, input, output):
        features['high_level'] = output.detach()

    # Hook for pre-logits (input to fc)
    def hook_fc(module, input, output):
        # input[0] is the flattened feature vector
        features['pre_logits'] = input[0].detach()

    # Register hooks
    model.Mixed_7c.register_forward_hook(hook_mixed_7c)
    model.fc.register_forward_hook(hook_fc)

    # Forward pass
    with torch.no_grad():
        _ = model(imgs)

    return features['high_level'].flatten(start_dim=1), features['pre_logits'].flatten(start_dim=1)

## Estimate Overall KL-div
def estimat_overall_kldiv(inputs, targets):
        high_f, pre_f = inputs
        high_f_prev, pre_f_prev = targets 
        kl_div_pre = float(kl_divergence(input_=pre_f.detach().cpu().numpy(), 
                                         target_=pre_f_prev.detach().cpu().numpy()))
        kl_div_high = float(kl_divergence(input_=high_f.detach().cpu().numpy(), 
                                          target_=high_f_prev.detach().cpu().numpy()))

        return kl_div_high, kl_div_pre

def estimate_var(features): 
    var = features.var(axis=0) ## Dim=0 as we need to estimate variance across examples.
    mean_var = var.mean().item()
    return mean_var


if __name__ == "__main__":
    ## Feture Variance 
    # feat_var = {
    #     'high_a': [],
    #     'pre_a': [],
    #     'high_b':[],
    #     'pre_b': []
    # }
    # generations = np.array(range(0,201))
    # for generation in generations:
    #     print(f"Loading image from generation:{generation}")
    #     a_imgs, b_imgs = load_generations(number=generation)
    #     high_feats_a, pre_feats_a = extract_inception_v3_features(a_imgs, device=4)
    #     high_feats_b, pre_feats_b = extract_inception_v3_features(a_imgs, device=4)

    #     high_feats_a = high_feats_a.detach().cpu().numpy()
    #     high_feats_b = high_feats_b.detach().cpu().numpy()
    #     pre_feats_a = pre_feats_a.detach().cpu().numpy()
    #     pre_feats_b = pre_feats_b.detach().cpu().numpy()
    #     feat_var['high_a'].append(estimate_var(high_feats_a))
    #     feat_var['pre_a'].append(estimate_var(pre_feats_a))
    #     feat_var['high_b'].append(estimate_var(high_feats_b))
    #     feat_var['pre_b'].append(estimate_var(pre_feats_b))
    #     ## save intermediate results
    #     np.savez(f"/nfs/thundurus/data/md0/CycleGAN/variance_As_and_Bs", feat_var)
##############################################################################################################

    # ## t-SNE estiamtion 
    # all_As_high, all_As_pre = [], []
    # generations = np.array(range(0,201,10))
    # for generation in generations:
    #     print(f"Loading image from generation:{generation}")
    #     a_imgs, b_imgs = load_generations(number=generation)
    #     high_feats_a, pre_feats_a = extract_inception_v3_features(a_imgs, device=4)
    #     high_feats_b, pre_feats_b = extract_inception_v3_features(a_imgs, device=4)

    #     all_As_high.extend(high_feats_a.detach().cpu().numpy())
    #     all_As_high.extend(high_feats_b.detach().cpu().numpy())
    #     all_As_pre.extend(pre_feats_a.detach().cpu().numpy())
    #     all_As_pre.extend(pre_feats_b.detach().cpu().numpy())
    # all_As_high = np.stack(np.array(all_As_high),axis=0)
    # all_As_pre = np.stack(np.array(all_As_pre),axis=0)
    # print(f"Estimating t-SNE for High level features shape{all_As_high.shape}")
    # tsne_high = compute_tsne(all_As_high, perplexity=30, n_components=2)
    
    # print("Estimating t-SNE for pre-classification level features")
    # tsne_pre  = compute_tsne(all_As_pre, perplexity=30, n_components=2)
    ## Save intermediate results
    # np.savez(f"/nfs/thundurus/data/md0/CycleGAN/combined_tsne_ABs", generations, tsne_high, tsne_pre)
##############################################################################################################

    ## KL-Divergence and FID estimation
    random_shuffle = False
    As_prev, Bs_prev = load_generations(number=0)
    high_feats_a_prev, pre_feats_a_prev = extract_inception_v3_features(As_prev, device=4)
    high_feats_b_prev, pre_feats_b_prev = extract_inception_v3_features(Bs_prev, device=4)
    # kl_div_high_a_list, kl_div_pre_a_list = [],[]
    # kl_div_high_b_list, kl_div_pre_b_list = [],[]
    all_kldivs = {
        "a_high": [],
        "a_pre": [],
        "b_high": [], 
        "b_pre": []
    }
    for generation in range(1,201): 
        As, Bs = load_generations(number=generation)
        high_feats_a, pre_feats_a = extract_inception_v3_features(As, device=4)
        high_feats_b, pre_feats_b = extract_inception_v3_features(Bs, device=4)
        
        # ## Estimate KL-divergence
        # kldiv_high_a, kldiv_pre_a = estimat_overall_kldiv(inputs=(high_feats_a, pre_feats_a),
        #                                                   targets=(high_feats_a_prev, pre_feats_a_prev))
        # kldiv_high_b, kldiv_pre_b = estimat_overall_kldiv(inputs=(high_feats_b, pre_feats_b),
        #                                                   targets=(high_feats_b_prev, pre_feats_b_prev))
        ## Estimate FID
        # kldiv_high_a, 
        kldiv_pre_a = estiamte_fid(inputs=(high_feats_a, pre_feats_a),
                                                 targets=(high_feats_a_prev, pre_feats_a_prev),
                                                 RandomShuffle=random_shuffle)
        # kldiv_high_b, 
        kldiv_pre_b = estiamte_fid(inputs=(high_feats_b, pre_feats_b),
                                                 targets=(high_feats_b_prev, pre_feats_b_prev),
                                                 RandomShuffle=random_shuffle)
        
        # print(f"KLdiv A-B high:{kldiv_high_a,kldiv_high_b}, kldiv A-B pre:{kldiv_pre_a,kldiv_pre_b}")
        print(f"kldiv A-B pre:{kldiv_pre_a,kldiv_pre_b}")
        
        # all_kldivs["a_high"].append(kldiv_high_a)
        all_kldivs["a_pre"].append(kldiv_pre_a)
        # all_kldivs["b_high"].append(kldiv_high_b)
        all_kldivs["b_pre"].append(kldiv_pre_b)
        
        high_feats_a_prev, pre_feats_a_prev = high_feats_a, pre_feats_a
        high_feats_b_prev, pre_feats_b_prev = high_feats_b, pre_feats_b

        # save the dictionary 
        np.save(f"/nfs/thundurus/data/md0/CycleGAN/cycleGAN_FIDs_pre.npy", all_kldivs)
##############################################################################################################