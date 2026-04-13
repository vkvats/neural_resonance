import numpy as np
import torch
import warnings
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
import sys, argparse
from utils import *
from torchvision import models
from activations import ActivationReader
from ugv import UGVEvaluator, compute_id_for_K_range, compute_dims, compute_overall_participation_ratio

sys.path.insert(1, '/nfs/thundurus/data/md0/vkvats/DiffusionProcess/DiffusionModels/GuidedDiffusion')
from guided_diffusion.image_datasets import load_data

warnings.filterwarnings('ignore', category=UserWarning)

######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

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


######################### Feature Extraction use an Inception V3 models#########################
def extract_features(imgs_, model, device, batch_size=64):
    N = imgs_.shape[0]
    high_, pre_ = [], []
    
    for i in range(0, N, batch_size):
        # slice batch
        batch_ = imgs_[i:i+batch_size]
        # to torch, permute, normalize, resize
        def prep(x_np):
            if type(x_np) is np.ndarray:
                x = torch.from_numpy(x_np).permute(0,3,1,2).float()
            else: 
                x = x_np.float() ## only for dataloader image loading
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

def extract_all_features(imgs_,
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
    # print("Extracting features from InceptionV3...")
    high_, pre_ = extract_features(imgs_, model, device, 
                                   batch_size=feat_batch_size)
    return high_, pre_ 

################################################################################################
if __name__ == "__main__":
    experiment_file="./../../config/experiments/quantitative_mnist.yaml"
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", default=experiment_file, help="path to the experiment file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()
    print(f"Generated files at: {cfg.Eval.GeneratedDataBase}")
    device = (f'cuda:{cfg.Eval.Device}' if torch.cuda.is_available() else 'cpu')

    ########################## Estimate Optimal K ###################
    # #--------------------For ImageNet-5 --------------------##
    # arr0 = np.load(f"{cfg.Eval.GeneratedDataBase}/imgnet1/{cfg.Eval.GeneratedDataFile}")
    # baseline_X, baseline_labels = arr0["arr_0"], arr0["arr_1"]
    # ## Extract features 
    # high_0, pre_0 = extract_all_features(baseline_X, device=device, feat_batch_size=256)
    # high_0, pre_0 = flatten_arr(high_0), flatten_arr(pre_0)

    # ## Sweep K and estimate intrinsic dims
    # KM_dict = {
    #     'high': None, 
    #     'pre': None, 
    # }
    # for idx, X in enumerate([pre_0,]): 
    #     Ks, Ms = compute_id_for_K_range(X, k_min=100, k_max=250, step=5)
    #     KM_dict[f"high"] = [Ks, Ms]
    #     np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", KM_dict)

    ##-------------------- For CycleGAN --------------------##
    # print(f"Loading image from generation:{0}")
    # a_imgs, b_imgs = load_generations(number=0)
    # high_feats_a, pre_feats_a = extract_all_features(a_imgs, device=device, feat_batch_size=25)
    # high_feats_b, pre_feats_b = extract_all_features(a_imgs, device=device, feat_batch_size=25)

    # high_feats_a = flatten_arr(high_feats_a.detach().cpu().numpy())
    # high_feats_b = flatten_arr(high_feats_b.detach().cpu().numpy())
    # pre_feats_a = flatten_arr(pre_feats_a.detach().cpu().numpy())
    # pre_feats_b = flatten_arr(pre_feats_b.detach().cpu().numpy())

    # KM_dict = {
    #     'high_a': None, 
    #     'pre_a': None, 
    #     'high_b': None, 
    #     'pre_b': None,
    # }
    # keys = ['high_a', 'pre_a', 'high_b', 'pre_b']
    # for idx, X in enumerate([high_feats_a,pre_feats_a,high_feats_b,pre_feats_b]): 
    #     Ks, Ms = compute_id_for_K_range(X, k_min=5, k_max=49, step=5)
    #     KM_dict[keys[idx]] = [Ks, Ms]
    #     np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", KM_dict)
    
    
    ############################### UGV Estimation ###############################
    ##--------------------For ImageNet-5 --------------------##
    model_start, model_end = cfg.Eval.Checkpoints
    ## load imagent0 images using dataloader. 
    feat_high, feat_pre, baseline_labels = [], [], []
    feat_data = load_data(
                data_dir="/nfs/thundurus/data/md0/InfDiffImgNetConditonal/trainDatasets/imgnet0_train",
                batch_size=cfg.Eval.BatchSize,
                image_size=128,
                class_cond=True,
                deterministic=True, ## keep True for deterministic
                random_crop=False,
                random_flip=False,
                dataset="imagenet-animals",
            )
    print("Extraction Base generation features ...")
    counter = 0
    for batch in feat_data:
        feat_batch, labels_ = batch
        high_, pre_ = extract_all_features(feat_batch, device=device, feat_batch_size=64)
        high_, pre_ = high_.detach().cpu().numpy(), pre_.detach().cpu().numpy()
        labels_ = labels_['y'].detach().cpu().numpy()
        # feat_high.extend(high_)
        feat_pre.extend(pre_)
        baseline_labels.extend(labels_)
        counter += feat_batch.shape[0]
        # print(counter)
        if counter >= 51200: 
            break

    # feat_high = np.stack(feat_high, axis=0)
    feat_pre = np.stack(feat_pre, axis=0)
    baseline_labels = np.array(baseline_labels)
    print(feat_pre.shape, baseline_labels.shape)

    ## instance of  UGV evaluator
    # print("Evaluating base gen High features...")
    # evaluator1 = UGVEvaluator(feat_high, baseline_labels, 
    #                           k_neighbors=cfg.Eval.Manifold.Kneighbors, 
    #                           top_k_classes=cfg.Eval.Manifold.topKclasses,
    #                           inter_method=cfg.Eval.Manifold.InterDistMethod,
    #                           sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)
    print("Evaluating base gen Pre features...")
    evaluator2 = UGVEvaluator(feat_pre, baseline_labels, 
                              k_neighbors=cfg.Eval.Manifold.Kneighbors, 
                              top_k_classes=cfg.Eval.Manifold.topKclasses,
                              inter_method=cfg.Eval.Manifold.InterDistMethod,
                              sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)

    for gen in range(model_start, model_end+1): 
        print(f"Eestimating UGV for geneation: {gen}")
        gen_name = f"imgnet{gen}"
        sample_path = f"{cfg.Eval.GeneratedDataBase}/{gen_name}/{cfg.Eval.GeneratedDataFile}"
        arr_ = np.load(sample_path)
        img_gen, label_gen = arr_["arr_0"], arr_["arr_1"]
        ## Extract features
        high_gen, pre_gen = extract_all_features(img_gen, device=device, feat_batch_size=64)
        high_gen, pre_gen = high_gen.detach().cpu().numpy(), pre_gen.detach().cpu().numpy()
        high_gen, pre_gen = flatten_arr(high_gen), flatten_arr(pre_gen)
        ## Estimate metric
        # metrics1 = evaluator1.evaluate(X=high_gen, labels=label_gen)
        metrics2 = evaluator2.evaluate(X=pre_gen, labels=label_gen)
        ## Print and Save
        print(f"Saving intermediate results ...")
        np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", metrics2)

    ##-------------------- For CycleGAN (Only intrinsic dims and PR_G)--------------------##
    # metric1 = {
    #     'intrinsic_dim': [],
    #     'overall_pr': [],
    # }
    # metric2 = {
    #     'intrinsic_dim': [],
    #     'overall_pr': [],
    # }

    # model_start, model_end = cfg.Eval.Checkpoints
    # for gen in range(model_start, model_end+1): 
    #     a_imgs_g, b_imgs_g = load_generations(number=gen)
    #     high_feats_a_g, _ = extract_all_features(a_imgs_g, device=device, feat_batch_size=25)
    #     high_feats_b_g, _ = extract_all_features(b_imgs_g, device=device, feat_batch_size=25)
    #     ## detach and flatten
    #     high_feats_a_g = flatten_arr(high_feats_a_g.detach().cpu().numpy())
    #     high_feats_b_g = flatten_arr(high_feats_b_g.detach().cpu().numpy())
    #     ## Estimate metric
    #     print(f"estimationg dims for gen:{gen}")
    #     dims_a = compute_dims(high_feats_a_g, K=cfg.Eval.Manifold.Kneighbors)
    #     print("estimated dims for A")
    #     # pr_a = compute_overall_participation_ratio(high_feats_a_g)
    #     metric1['intrinsic_dim'].append(dims_a)
    #     # metric1['overall_pr'].append(pr_a)
    #     print("Estimating dims for B")
    #     dims_b = compute_dims(high_feats_b_g, K=cfg.Eval.Manifold.Kneighbors)
    #     # pr_b = compute_overall_participation_ratio(high_feats_b_g)
    #     metric2['intrinsic_dim'].append(dims_b)
    #     # metric2['overall_pr'].append(pr_b)
    #     ## Print and Save
    #     print(f"Saving intermediate results ...")
    #     np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", metric1,metric2)

    ##-------------------- For CycleGAN (Combined class A and B)--------------------##

    # a_imgs, b_imgs = load_generations(number=0)
    # _, high_feats_a = extract_all_features(a_imgs, device=device, feat_batch_size=25)
    # _, high_feats_b = extract_all_features(b_imgs, device=device, feat_batch_size=25)
    # class_labels = [0]*50 + [1]*50
    # class_labels = np.array(class_labels)
    # ## detach and flatten
    # high_feats_a = flatten_arr(high_feats_a.detach().cpu().numpy())
    # high_feats_b = flatten_arr(high_feats_b.detach().cpu().numpy())
    # feats_ab = np.concatenate((high_feats_a, high_feats_b), axis=0)
    # print(class_labels.shape, feats_ab.shape)

    # evaluator1 = UGVEvaluator(feats_ab, class_labels, 
    #                           k_neighbors=cfg.Eval.Manifold.Kneighbors, 
    #                           top_k_classes=cfg.Eval.Manifold.topKclasses,
    #                           inter_method=cfg.Eval.Manifold.InterDistMethod,
    #                           sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)
    
    # model_start, model_end = cfg.Eval.Checkpoints
    # for gen in range(model_start, model_end+1): 
    #     print(f"Estimating for gen: {gen}")
    #     a_imgs_g, b_imgs_g = load_generations(number=gen)
    #     _, high_feats_a_g = extract_all_features(a_imgs_g, device=device, feat_batch_size=25)
    #     _, high_feats_b_g = extract_all_features(b_imgs_g, device=device, feat_batch_size=25)
    #     ## detach and flatten
    #     high_feats_a_g = flatten_arr(high_feats_a_g.detach().cpu().numpy())
    #     high_feats_b_g = flatten_arr(high_feats_b_g.detach().cpu().numpy())
    #     feats_ab_g = np.concatenate((high_feats_a_g, high_feats_b_g), axis=0)

    #     metrics1 = evaluator1.evaluate(X=feats_ab_g, labels=class_labels)
    #     print(f"Saving intermediate results ...")
    #     np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", metrics1)
    
