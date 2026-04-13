from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse, sys, os, random, glob, math, warnings
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from scipy.linalg import sqrtm
from typing import Iterable, Optional, Tuple
import blobfile as bf
from PIL import Image

from activations import ActivationReader
from utils import load_inception_model, load_input_files, round_, stacked_list_to_array, flatten_arr
from fid import FIDStatistics
from kldiv import kl_divergence, kl_divergence_gap, kl_divergence_tamed
from entropy import shannon_entropy, shannon_entropy_conv
from feature_variance import FeatureVarianceAnalysis, computer_img_mean_std
from dbscan import DBSCAN, estimate_modes
from manifold_analysis import compute_manifold_metrics
from frequency_domain import FrequencyDomainAnalysis as FDA
from contraction_coeff import estimate_quadratic_lambda, empirical_drift


sys.path.insert(1, '/nfs/thundurus/data/md0/vkvats/DiffusionProcess/DiffusionModels/GuidedDiffusion/evaluations')
from mnistClassification.mnist_inception import MNISTInception

## model instance
default_model = MNISTInception()


######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

############################### MNIST data loaders #########################
#### Load original MNIST images
def _list_image_files_recursively(data_dir):
    results = []
    for entry in sorted(bf.listdir(data_dir)):
        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]
        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif","npy"]:
            results.append(full_path)
        elif bf.isdir(full_path):
            results.extend(_list_image_files_recursively(full_path))
    return results

def load_original_mnist_data(mnist_train): 
    r = _list_image_files_recursively(mnist_train)
    ## load images and class labels
    images = []
    class_labels = []
    for f in r: 
        img_class = f.split("/")[-1][0]
        class_labels.append(int(img_class))
        pil_image = Image.open(f)
        pil_image.load()
        images.append(np.array(pil_image.convert("L")).reshape(28,28,1))

    mnist_orig_img = np.stack(images, axis=0)
    original_labels = np.array(class_labels)
    return mnist_orig_img, original_labels

def original_mnist_class_selection(mnist_orig_img, original_labels, class_no): 
    ## select class-based images from the original MNIST training examples. 
    class_idx = np.where(original_labels == class_no)[0]
    # print(class_idx.shape)
    # selected_idx = np.random.choice(class_idx, 
    #                                 size=(5000,), ## changed for blurring 
    #                                 replace=False)
    mnist_orig_class = mnist_orig_img[class_idx]
    return mnist_orig_class

def generated_mnist_class_selection(start, end, step, images_): 
    images_out = []
    for idx in range(start, end, step): 
        images_out.append(images_[idx])
    return np.array(images_out)

def extract_classwise_image(images_, labels_=None, type_="gen", end=50000, class_=10):
    output = [] 
    for class_no in range(class_):
        if type_=="gen": 
            class_img_tmp = generated_mnist_class_selection(start=class_no, 
                                                            end=end, 
                                                            step=class_, 
                                                            images_=images_) 
            output.append(class_img_tmp)
        else: 
            class_img_tmp = original_mnist_class_selection(images_, labels_, class_no)  
            output.append(class_img_tmp)
    return output

##################################################################################

class GenerationalCollapseAnalysis:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.activations = ActivationReader(cfg=self.cfg)
        self.score_dict = {key: [] for key in cfg.Eval.MetricsList}
        print(len(self.score_dict.keys()), self.score_dict.keys())
        ## Model checkpoints and feature extraction. 
        model_start, model_end = self.cfg.Eval.Checkpoints
        self.all_models = range(model_start, model_end+1, 1)

    ## ------------------------- Metric Call functions --------------------------
    ## Overall KL-divergence
    def estimat_overall_kldiv(self, inputs, targets, method='GAP', poolsize=(2,2), stride=2):
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        kl_div1 = float(kl_divergence(input_=sp1_gen, target_=sp1_prev))
        if method == "GAP": 
            kl_div2 = float(kl_divergence_gap(input_=sp2_gen, target_=sp2_prev))
            kl_div3 = float(kl_divergence_gap(input_=sp3_gen, target_=sp3_prev))
        elif method == "tamed-GAP": 
            kl_div2 = float(kl_divergence_tamed(input_=sp2_gen, 
                                                target_=sp2_prev, 
                                                pool_size=poolsize, 
                                                stride=stride))
            kl_div3 = float(kl_divergence_tamed(input_=sp3_gen, 
                                                target_=sp3_prev, 
                                                pool_size=poolsize, 
                                                stride=stride))
        if method == "GAP": 
            self.score_dict["overallkldiv"].append([kl_div1, kl_div2, kl_div3]) 
        elif method == "tamed-GAP": 
            self.score_dict["overallkldiv-tamed"].append([kl_div1, kl_div2, kl_div3])
        
        return None 
    
    ## Classwise KL-divergence
    def estimate_classwise_kldiv(self, inputs, targets, method="GAP", poolsize=(4,4), stride=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        classwise_tmp = []
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            sp1_prev_c, sp2_prev_c, sp3_prev_c = sp1_prev[s:e,:], sp2_prev[s:e,:], sp3_prev[s:e,:]
            kl_div_class1 = float(kl_divergence(input_=sp1_gen_c, target_=sp1_prev_c))
            if method == "GAP": 
                kl_div_class2 = float(kl_divergence_gap(input_=sp2_gen_c, target_=sp2_prev_c))
                kl_div_class3 = float(kl_divergence_gap(input_=sp3_gen_c, target_=sp3_prev_c))
            elif method == "tamed-GAP": 
                kl_div_class2 = float(kl_divergence_tamed(input_=sp2_gen_c, 
                                                          target_=sp2_prev_c, 
                                                          pool_size=poolsize, 
                                                          stride=stride))
                kl_div_class3 = float(kl_divergence_tamed(input_=sp3_gen_c, 
                                                          target_=sp3_prev_c, 
                                                          pool_size=poolsize, 
                                                          stride=stride))
            classwise_tmp.append([kl_div_class1, kl_div_class2, kl_div_class3])
            s = e 
        if method == "GAP": 
            self.score_dict["classwisekldiv"].append(classwise_tmp)
        elif method == "tamed-GAP": 
            self.score_dict["classwisekldiv-tamed"].append(classwise_tmp)
        return None 
    
    ## Mean Image Class-wise
    def estimate_mean_img_std(self, imgs): 
        mean_img, std_img = [], []
        s = 0
        for e in range(5000,50001,5000): 
            imgs_c = imgs[s:e,:]
            img_mean, img_std = computer_img_mean_std(imgs=imgs_c)
            mean_img.append(img_mean)
            std_img.append(img_std)
            s = e 
        self.score_dict["img-mean"].append(mean_img)
        self.score_dict["img-std"].append(std_img)
        
        return None

    ## Manifold analysis: 
    def classwise_manifold_analysis(self, inputs, pca_thresh=0.9, perplexity=30, k=20, n_components=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        cum_var, components, tsne_embb, lids_, avg_lids_  = [],[],[],[],[]
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            sp1_gen_c = flatten_arr(sp1_gen_c)
            sp2_gen_c = flatten_arr(sp2_gen_c)
            sp3_gen_c = flatten_arr(sp3_gen_c)
            out1 = compute_manifold_metrics(sp1_gen_c, 
                                            pca_threshold=pca_thresh, 
                                            perplexity=perplexity, 
                                            k=k,
                                            n_components=n_components)
            out2 = compute_manifold_metrics(sp2_gen_c,
                                            pca_threshold=pca_thresh, 
                                            perplexity=perplexity, 
                                            k=k,
                                            n_components=n_components)
            out3 = compute_manifold_metrics(sp3_gen_c, 
                                            pca_threshold=pca_thresh, 
                                            perplexity=perplexity, 
                                            k=k,
                                            n_components=n_components)
            ## order of output: (cum_variance, n_components_needed, tsne_embedding, lids, avg_lid)
            # cum_var.append([out1[0], out2[0], out3[0]])
            # components.append([out1[1], out2[1], out3[1]])
            # tsne_embb.append([out1[2], out2[2], out3[2]])
            # lids_.append([out1[3], out2[3], out3[3]])
            # avg_lids_.append([out1[4], out2[4], out3[4]])
            tsne_embb.append([out1, out2, out3])
            s = e  
        # self.score_dict["cum_variance"].append(cum_var)
        # self.score_dict["n_components"].append(components)
        if n_components == 2: 
            self.score_dict["tsne"].append(tsne_embb)
        elif n_components == 3: 
            self.score_dict["tsne3d"].append(tsne_embb)
        # self.score_dict["lids"].append(lids_)
        # self.score_dict["avg_lid"].append(avg_lids_)

        return None

    ## Manifold analysis: 
    def overall_manifold_analysis(self, inputs, pca_thresh=0.9, perplexity=30, k=20, n_components=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        cum_var, components, tsne_embb, lids_, avg_lids_  = [],[],[],[],[]
        out1 = compute_manifold_metrics(sp1_gen, 
                                        pca_threshold=pca_thresh, 
                                        perplexity=perplexity, 
                                        k=k,
                                        n_components=n_components)
        out2 = compute_manifold_metrics(sp2_gen,
                                        pca_threshold=pca_thresh, 
                                        perplexity=perplexity, 
                                        k=k,
                                        n_components=n_components)
        out3 = compute_manifold_metrics(sp3_gen, 
                                        pca_threshold=pca_thresh, 
                                        perplexity=perplexity, 
                                        k=k,
                                        n_components=n_components)
        ## order of output: (cum_variance, n_components_needed, tsne_embedding, lids, avg_lid)
        # cum_var.append([out1[0], out2[0], out3[0]])
        # components.append([out1[1], out2[1], out3[1]])
        # tsne_embb.append([out1[2], out2[2], out3[2]])
        # lids_.append([out1[3], out2[3], out3[3]])
        # avg_lids_.append([out1[4], out2[4], out3[4]])
        tsne_embb.append([out1, out2, out3]) 
        # self.score_dict["cum_variance"].append(cum_var)
        # self.score_dict["n_components"].append(components)
        if n_components == 2: 
            self.score_dict["overall-tsne"].append(tsne_embb)
        elif n_components == 3: 
            self.score_dict["overall-tsne3d"].append(tsne_embb)
        # self.score_dict["lids"].append(lids_)
        # self.score_dict["avg_lid"].append(avg_lids_)

        return None
    
    ## Entropy
    def estimate_entropy(self, inputs, method="GAP", kernel=4, stride=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        entropy1 = shannon_entropy(sp1_gen)
        if method == "GAP": 
            entropy2 = shannon_entropy_conv(sp2_gen, method=method) 
            entropy3 = shannon_entropy_conv(sp3_gen, method=method) 
        elif method == "tamed-GAP": 
            entropy2 = shannon_entropy_conv(sp2_gen, method=method, kernel=kernel, stride=stride) 
            entropy3 = shannon_entropy_conv(sp3_gen, method=method, kernel=kernel, stride=stride) 
        if method == "GAP": 
            self.score_dict["entropy"].append([entropy1, entropy2, entropy3])  
        elif method == "tamed-GAP": 
            self.score_dict["entropy-tamed"].append([entropy1, entropy2, entropy3]) 
        
        return None

    ## Classwise Entropy
    def estimate_classwise_entropy(self, inputs, method="GAP", kernel=4, stride=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        classwise_entropy_tmp = []
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            entropy1 = shannon_entropy(sp1_gen_c)
            if method == "GAP": 
                entropy2 = shannon_entropy_conv(sp2_gen_c, method=method) 
                entropy3 = shannon_entropy_conv(sp3_gen_c, method=method) 
            elif method == "tamed-GAP": 
                entropy2 = shannon_entropy_conv(sp2_gen_c, method=method, kernel=kernel, stride=stride) 
                entropy3 = shannon_entropy_conv(sp3_gen_c, method=method, kernel=kernel, stride=stride) 
            classwise_entropy_tmp.append([entropy1, entropy2, entropy3])
            s = e 
        if method == "GAP": 
            self.score_dict["class-entropy"].append(classwise_entropy_tmp)
        elif method == "tamed-GAP": 
            self.score_dict["tamed-class-entropy"].append(classwise_entropy_tmp)
        
        return None  

    def get_np_range(self,eps): 
        start, end, step = eps
        return np.arange(start, end, step)
    
    ## Classwise DBSCAN modes 
    def estimate_classwise_dbscan_modes(self, inputs, eps_range, min_samples=5, scale_features=True): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        eps1 = self.get_np_range(eps_range[0]) 
        eps2 = self.get_np_range(eps_range[1]) 
        eps3 = self.get_np_range(eps_range[2])
        class_modes_tmp= []
        s = 0
        for e in range(5000,50001,5000): 
            ## Extract classwise features and flatten them
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            sp1_gen_c = flatten_arr(sp1_gen_c)
            sp2_gen_c = flatten_arr(sp2_gen_c)
            sp3_gen_c = flatten_arr(sp3_gen_c)
            eps_tmp1, eps_tmp2, eps_temp3 = [],[],[]
            ## loop 
            for eps_1, eps_2, eps_3 in zip(eps1, eps2, eps3): 
                modes1_eps = estimate_modes(sp1_gen_c, 
                                        eps=eps_1, 
                                        min_samples=min_samples, 
                                        scale_features=scale_features)
                modes2_eps = estimate_modes(sp2_gen_c, 
                                        eps=eps_2, 
                                        min_samples=min_samples, 
                                        scale_features=scale_features)
                modes3_eps = estimate_modes(sp3_gen_c, 
                                        eps=eps_3, 
                                        min_samples=min_samples, 
                                        scale_features=scale_features)
                eps_tmp1.append(modes1_eps)
                eps_tmp2.append(modes2_eps)
                eps_temp3.append(modes3_eps)
            class_modes_tmp.append([eps_tmp1, eps_tmp2, eps_temp3])
            s = e 
        self.score_dict["modes"].append(class_modes_tmp)
        
        return None
    
    ## ClassWise Feature Variance and Centroids
    def estimate_feature_variance_and_centroids(self, inputs, method="GAP", kernel=4, stride=2): 
        """The estimates of centroids are C-dimensional vectors."""
        feat_var = FeatureVarianceAnalysis() ## instance of the class 
        sp1_gen, sp2_gen, sp3_gen = inputs
        var_tmp, covar_tmp, centroid_tmp, w_cent_tmp = [], [], [], []
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            var1, covar1, centroid1, w_cent1 = feat_var.compute(sp1_gen_c, 
                                                                method=method, 
                                                                kernel=kernel, 
                                                                stride=stride)
            var2, covar2, centroid2, w_cent2 = feat_var.compute(sp2_gen_c, 
                                                                method=method, 
                                                                kernel=kernel, 
                                                                stride=stride)
            var3, covar3, centroid3, w_cent3 = feat_var.compute(sp3_gen_c, 
                                                                method=method, 
                                                                kernel=kernel, 
                                                                stride=stride)
            var_tmp.append([var1, var2, var3])
            covar_tmp.append([covar1, covar2, covar3])
            centroid_tmp.append([centroid1, centroid2, centroid3])
            w_cent_tmp.append([w_cent1, w_cent2, w_cent3])
            s = e 
        if method == "GAP": 
            self.score_dict["class-variance"].append(var_tmp)
            self.score_dict["class-covar"].append(covar_tmp)
            self.score_dict["class-centroids"].append(centroid_tmp)
            self.score_dict["weighted-class-centroids"].append(w_cent_tmp)
        elif method == "tamed-GAP": 
            self.score_dict["tamed-class-variance"].append(var_tmp)
            self.score_dict["tamed-class-covar"].append(covar_tmp)
            self.score_dict["tamed-class-centroids"].append(centroid_tmp)
            self.score_dict["tamed-weighted-class-centroids"].append(centroid_tmp)
        
        return None 
    
    ## Overall Feature Variance
    def estimate_overall_feature_variance(self, inputs, method="GAP", kernel=4, stride=2): 
        """The estimates of centroids are C-dimensional vectors."""
        feat_var = FeatureVarianceAnalysis() ## instance of the class 
        sp1_gen, sp2_gen, sp3_gen = inputs
        var1 = feat_var.compute(sp1_gen, 
                                method=method, 
                                kernel=kernel, 
                                stride=stride)
        var2 = feat_var.compute(sp2_gen, 
                                method=method, 
                                kernel=kernel, 
                                stride=stride)
        var3 = feat_var.compute(sp3_gen, 
                                method=method, 
                                kernel=kernel, 
                                stride=stride)
        if method == "GAP": 
            self.score_dict["overall-variance"].append([var1, var2, var3])
        elif method == "tamed-GAP": 
            self.score_dict["tamed-overall-variance"].append([var1, var2, var3])
        return None 

    ## Overall contraction coefficient
    def estimate_overall_contraction_coeff(self, inputs, targets, 
                                            percentile=None, 
                                            original_dist=False,
                                            p=2): 
        """The estimates of centroids are C-dimensional vectors."""
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        ## Flatten 
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        sp1_prev = flatten_arr(sp1_prev)
        sp2_prev = flatten_arr(sp2_prev)
        sp3_prev = flatten_arr(sp3_prev)
        
        ## Generation-by-generation calculation
        c1 = estimate_quadratic_lambda(features_prev=sp1_prev, 
                                        features_next=sp1_gen, 
                                        method='worst-case', 
                                        p=p, 
                                        percentile=percentile)
        c2 = estimate_quadratic_lambda(features_prev=sp2_prev, 
                                        features_next=sp2_gen, 
                                        method='worst-case', 
                                        p=p, 
                                        percentile=percentile)
        c3 = estimate_quadratic_lambda(features_prev=sp3_prev, 
                                        features_next=sp3_gen, 
                                        method='worst-case', 
                                        p=p, 
                                        percentile=percentile)
        if original_dist: 
            self.score_dict["contraction-coeff-orig"].append([c1, c2, c3]) 
        else: 
            self.score_dict["contraction-coeff"].append([c1, c2, c3])

        ## Mean-ratio calculation 
        c1_m = estimate_quadratic_lambda(features_prev=sp1_prev, 
                                features_next=sp1_gen,
                                method="ratio_of_means",
                                p=p, percentile=None)
        c2_m = estimate_quadratic_lambda(features_prev=sp2_prev, 
                                features_next=sp2_gen,
                                method="ratio_of_means",
                                p=p, percentile=None)
        c3_m = estimate_quadratic_lambda(features_prev=sp3_prev, 
                                features_next=sp3_gen,
                                method="ratio_of_means",
                                p=p, percentile=None)
        if original_dist: 
            self.score_dict["mean-contraction-coeff-orig"].append([c1_m, c2_m, c3_m]) 
        else: 
            self.score_dict["mean-contraction-coeff"].append([c1_m, c2_m, c3_m])

        return None 

    ## Classwise contraction coefficients
    def estimate_classwise_contraction_coeff(self, inputs, targets, 
                                            percentile=None, 
                                            original_dist=False,
                                            p=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        ## Flatten 
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        sp1_prev = flatten_arr(sp1_prev)
        sp2_prev = flatten_arr(sp2_prev)
        sp3_prev = flatten_arr(sp3_prev)

        classwise_g2g_tmp = []
        mean_classwise_tmp = []
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            sp1_prev_c, sp2_prev_c, sp3_prev_c = sp1_prev[s:e,:], sp2_prev[s:e,:], sp3_prev[s:e,:]
            ## Generation-by-generation calculation
            c1 = estimate_quadratic_lambda(features_prev=sp1_prev_c, 
                                        features_next=sp1_gen_c, 
                                        method='worst-case', 
                                        p=p, 
                                        percentile=percentile)
            c2 = estimate_quadratic_lambda(features_prev=sp2_prev_c, 
                                            features_next=sp2_gen_c, 
                                            method='worst-case', 
                                            p=p, 
                                            percentile=percentile)
            c3 = estimate_quadratic_lambda(features_prev=sp3_prev_c, 
                                            features_next=sp3_gen_c, 
                                            method='worst-case', 
                                            p=p, 
                                            percentile=percentile)
            classwise_g2g_tmp.append([c1, c2, c3])

            ## Mean-ratio calculation 
            c1_m = estimate_quadratic_lambda(features_prev=sp1_prev_c, 
                                    features_next=sp1_gen_c,
                                    method="ratio_of_means",
                                    p=p, percentile=None)
            c2_m = estimate_quadratic_lambda(features_prev=sp2_prev_c, 
                                    features_next=sp2_gen_c,
                                    method="ratio_of_means",
                                    p=p, percentile=None)
            c3_m = estimate_quadratic_lambda(features_prev=sp3_prev_c, 
                                    features_next=sp3_gen_c,
                                    method="ratio_of_means",
                                    p=p, percentile=None)
            mean_classwise_tmp.append([c1_m, c2_m, c3_m])
            s = e 
        if original_dist: 
            self.score_dict["class-contraction-coeff-orig"].append(classwise_g2g_tmp) 
            self.score_dict["class-mean-contraction-coeff-orig"].append(mean_classwise_tmp) 
        else: 
            self.score_dict["class-contraction-coeff"].append(classwise_g2g_tmp)
            self.score_dict["class-mean-contraction-coeff"].append(mean_classwise_tmp)

        return None  

    ## Classwise empirical drift for polynomial ergodicity
    def estimate_classwise_poly_drift(self, inputs, targets, 
                                    p=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        ## Flatten 
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        sp1_prev = flatten_arr(sp1_prev)
        sp2_prev = flatten_arr(sp2_prev)
        sp3_prev = flatten_arr(sp3_prev)

        max_classwise_tmp = []
        mean_classwise_tmp = []
        s = 0
        for e in range(5000,50001,5000): 
            sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
            sp1_prev_c, sp2_prev_c, sp3_prev_c = sp1_prev[s:e,:], sp2_prev[s:e,:], sp3_prev[s:e,:]
            ## Generation-by-generation calculation
            c1_m, c1 = empirical_drift(features_prev=sp1_prev_c, 
                                        features_next=sp1_gen_c, 
                                        p=p)
            c2_m, c2 = empirical_drift(features_prev=sp2_prev_c, 
                                            features_next=sp2_gen_c, 
                                            p=p)
            c3_m, c3 = empirical_drift(features_prev=sp3_prev_c, 
                                            features_next=sp3_gen_c, 
                                            p=p)
            max_classwise_tmp.append([c1, c2, c3])
            mean_classwise_tmp.append([c1_m, c2_m, c3_m])
            s = e 
        self.score_dict["class-max-ploy-drif"].append(max_classwise_tmp) 
        self.score_dict["class-mean-ploy-drif"].append(mean_classwise_tmp) 

        return None 

    ## Overall polynomial drift 
    def estimate_overall_poly_drift(self, inputs, targets, 
                                    p=2): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        ## Flatten 
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        sp1_prev = flatten_arr(sp1_prev)
        sp2_prev = flatten_arr(sp2_prev)
        sp3_prev = flatten_arr(sp3_prev)

        c1_m, c1 = empirical_drift(features_prev=sp1_prev, 
                                    features_next=sp1_gen, 
                                    p=p)
        c2_m, c2 = empirical_drift(features_prev=sp2_prev, 
                                    features_next=sp2_gen, 
                                    p=p)
        c3_m, c3 = empirical_drift(features_prev=sp3_prev, 
                                    features_next=sp3_gen, 
                                    p=p)

        self.score_dict["overall-max-ploy-drif"].append([c1, c2, c3]) 
        self.score_dict["overall-mean-ploy-drif"].append([c1_m, c2_m, c3_m]) 

        return None 

    
    
    ## FIDs
    def estiamte_fid(self, inputs, targets): 
        sp1_gen, sp2_gen, sp3_gen = inputs
        sp1_prev, sp2_prev, sp3_prev = targets 
        ## Flatten 
        sp1_gen = flatten_arr(sp1_gen)
        sp2_gen = flatten_arr(sp2_gen)
        sp3_gen = flatten_arr(sp3_gen)
        sp1_prev = flatten_arr(sp1_prev)
        sp2_prev = flatten_arr(sp2_prev)
        sp3_prev = flatten_arr(sp3_prev)
        fid_fn = FIDStatistics()
        if cfg.Eval.FID.RandomShuffle: 
            np.random.shuffle(sp1_gen)
            np.random.shuffle(sp2_gen)
            np.random.shuffle(sp3_gen)
            np.random.shuffle(sp1_prev)
            np.random.shuffle(sp2_prev)
            np.random.shuffle(sp3_prev)
        ## FID related function calls 
        fid_score_list = fid_fn.compute(generated=(sp1_gen, sp2_gen, sp3_gen),
                                            referenced=(sp1_prev, sp2_prev, sp3_prev))
        self.score_dict["fid"].append(fid_score_list)
        
        return None 

    ## ------------------------- dataloading call -------------------------------
    def load_model_and_initial_data(self,): 
        ## Load inception model
        self.model = load_inception_model(model=self.model, 
                                            model_weights_path=self.cfg.Eval.ReferenceModelWeights)

        ## Load Features 
        if self.all_models[0] in [0,1]:
            print(f"Loading original MNIST images from {self.cfg.Eval.OriginalMNISTData}...")
            inputs_ref, inputs_ref_label =  load_original_mnist_data(mnist_train = self.cfg.Eval.OriginalMNISTData)
            inputs_ref_class = extract_classwise_image(images_=inputs_ref,
                                                    labels_=inputs_ref_label,
                                                    type_="orig")
        else: 
            gen_data_path = f"{self.cfg.Eval.GeneratedDataBase}/mnist{self.all_models[0]-1}/{self.cfg.Eval.GeneratedDataFile}" ## changed for blurring experiment
            ## load image data
            print(f"Loading generated Images for reference mnist:{self.all_models[0]-1} ...")
            inputs_gen = load_input_files(gen_data_path,
                                            adjust_range=True) ## True for adjusting image range from -1,1 to 0, 255
            inputs_ref_class = extract_classwise_image(images_=inputs_gen, 
                                                    labels_=None, 
                                                    type_="gen", 
                                                    end=50000, 
                                                    class_=10)
        ## Stacked array 
        input_ref_class_stacked = stacked_list_to_array(list_=inputs_ref_class)
        input_ref_class_stacked = input_ref_class_stacked/255.0
        print(f"max: {input_ref_class_stacked.max()}")
        # input_ref_class_stacked = inputs_gen
        ## Load Spatial activations.
        # activation_reader=ActivationReader(cfg=self.cfg)
        sp1_ref, sp2_ref, sp3_ref = self.activations.compute(eval_model=self.model,
                                                            inputs=input_ref_class_stacked,
                                                            activation_type=self.cfg.Eval.ActivationType)
        return sp1_ref, sp2_ref, sp3_ref
    
    ## Frequency domain analysis
    def start_frequency_domain_analysis(self,): 
        ## frequency domain analysis class instance 
        analysis = FDA()
        ## Empty dictionaries 
        power_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)}
        radial_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)} 
        hl_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)} 
        entropy_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)} 
        centroid_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)} 
        slope_dict = {key:[] for key in range(self.cfg.Eval.NumClasses)}
        ## main model loop
        for model_n in self.all_models: 
            model_name_ = f"mnist{model_n}"
            print(f"\n-------------------------------FDA-Evaluating model : {model_name_}-------------------------------")
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_n}/{cfg.Eval.GeneratedDataFile}"
            print(f"Loading generated Images for reference mnist:{model_n} ...")
            inputs_gen = np.squeeze(load_input_files(gen_data_path, adjust_range=True))
            ############### class-wise Frequency domain analysis ################################# 
            s = 0
            for cls_, e in enumerate(range(5000,50001,5000)): 
                class_images = inputs_gen[s:e,:]
                ## Average Power Spectrum
                avg_power = analysis.compute_average_power_spectrum(class_images)
                ## Radial Spectrum 
                radii, radial_profile = analysis.compute_radial_power_spectrum(avg_power, 
                                                                                num_bins=self.cfg.Eval.FrequencyAnalysis.NumBinsRadial)
                ## High-to-low Frequency ratio
                hl_ratio = analysis.compute_high_low_ratio(avg_power, 
                                                            low_radius=self.cfg.Eval.FrequencyAnalysis.HLRatioLowRadius, 
                                                            high_radius=self.cfg.Eval.FrequencyAnalysis.HKRatioHighRadius)
                ## Spectral Entropy 
                spec_entropy = analysis.compute_spectral_entropy(avg_power)
                ## Spectral Centroid 
                spec_centroid = analysis.compute_spectral_centroid(avg_power)
                ## Spectral Slope and Intercept
                spec_slope, spec_intercept = analysis.compute_spectral_slope(avg_power, 
                                                                            num_bins=self.cfg.Eval.FrequencyAnalysis.NumBinsSlope)
                ## Collect everything in a classwise dictionary key: class label, value: metric of current generation 
                ## "power-spectrum", "radial-spectrum", "hl-ratio", "spectral-entropy", "spectral-centroid", "spectral-slope-intercept"
                power_dict[cls_].append(avg_power)
                radial_dict[cls_].append([radii, radial_profile])
                hl_dict[cls_].append(hl_ratio)
                entropy_dict[cls_].append(spec_entropy)
                centroid_dict[cls_].append(spec_centroid)
                slope_dict[cls_].append([spec_slope, spec_intercept])
                s = e 
        ## Add things to the final dictionary 
        self.score_dict["class-power-spectrum"].append(power_dict)
        self.score_dict["class-radial-spectrum"].append(radial_dict)
        self.score_dict["class-hl-ratio"].append(hl_dict)
        self.score_dict["class-spectral-entropy"].append(entropy_dict)
        self.score_dict["class-spectral-centroid"].append(centroid_dict)
        self.score_dict["class-spectral-slope-intercept"].append(slope_dict)

        return self.score_dict 

    ## ------------------------------------- Main Loop --------------------------------------
    def start_collapse_analysis(self,):
        sp1_ref, sp2_ref, sp3_ref = self.load_model_and_initial_data()
        # sp1_prev, sp2_prev, sp3_prev = None, None, None
        ## Start the sequential iteration over all the generations of models 
        sp1_prev, sp2_prev, sp3_prev = sp1_ref, sp2_ref, sp3_ref
        # assert sp1_prev is not None, "Initial input feautres can not be None !!"

        # print(f"\n------------------------------- Metrics calculation for Original MNIST ------------------------------")
        # ## Entropy Calculation of original dataset
        # if "entropy" in self.cfg.Eval.MetricsList: 
        #     print(f"Estimating Shannon's entropy ...")
        #     self.estimate_entropy(inputs=(sp1_ref, sp2_ref, sp3_ref), 
        #                             method=self.cfg.Eval.Entropy.Methods[0] # GAP
        #                             )
        # ## Tamed Version of Entropy of original dataset
        # if "entropy-tamed" in self.cfg.Eval.MetricsList:
        #     print(f"Estimating Tamed version of Shannon's entropy ...")
        #     self.estimate_entropy(inputs=(sp1_ref, sp2_ref, sp3_ref), 
        #                             method=self.cfg.Eval.Entropy.Methods[1], # tamed-GAP
        #                             kernel=self.cfg.Eval.Entropy.PoolSize,
        #                             stride=self.cfg.Eval.Entropy.Stride)
        # ## Feature Variance and their centroid 
        # if "class-variance" in self.cfg.Eval.MetricsList:
        #     print(f"Estimating classwise feature variance and their centroids ...")
        #     self.estimate_feature_variance_and_centroids(inputs=(sp1_ref, sp2_ref, sp3_ref), 
        #                                                     method=self.cfg.Eval.FeatVariance.Methods[0], ## GAP
        #                                                     kernel=self.cfg.Eval.FeatVariance.PoolSize,
        #                                                     stride=self.cfg.Eval.FeatVariance.Stride)
        # ## Tamed version of Feature Variance and their Centroids
        # if "tamed-class-variance" in self.cfg.Eval.MetricsList:
        #     print(f"Estimating Tamed version of classwise feature variance and their centroids ...")
        #     self.estimate_feature_variance_and_centroids(inputs=(sp1_ref, sp2_ref, sp3_ref), 
        #                                                     method=self.cfg.Eval.FeatVariance.Methods[1], ## tamedGAP
        #                                                     kernel=self.cfg.Eval.FeatVariance.PoolSize,
        #                                                     stride=self.cfg.Eval.FeatVariance.Stride)

        ## NOTE: Centroid estimation needs a relook -- chatgpt has few suggestions
        ## Variance estimation also needs a relook
        ## 

        ## Iterate over all Generated models 
        for model_n in self.all_models: 
            model_name_ = f"mnist{model_n}"
            print(f"\n-------------------------------Evaluating model : {model_name_}-------------------------------")
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_n}/{cfg.Eval.GeneratedDataFile}" ## Changed for blurring
            ## load image data
            print("Loading generated Images ...")
            input_gen = load_input_files(gen_data_path,
                                          adjust_range=True)## NOTE: range of images are adjusted from -1,1 to 0, 255 for images
            input_gen = extract_classwise_image(images_=input_gen, 
                                                      labels_=None, 
                                                      type_="gen", 
                                                      end=10000, ## change for Latent-feedback models
                                                      class_=10)
            input_gen_class_stacked = stacked_list_to_array(list_=input_gen)
            input_gen_class_stacked = input_gen_class_stacked/255.0 ## changed for blurring
            print(f"Pixel ranges: {input_gen_class_stacked.min(), input_gen_class_stacked.max()}")
            
            ## Estimate Images mean and std 
            if ("img-mean" in self.cfg.Eval.MetricsList) and ("img-std" in self.cfg.Eval.MetricsList): 
                print(f"Estimating Images Mean and Std pixelwise ...")
                self.estimate_mean_img_std(imgs=input_gen_class_stacked)
                
            ## Load Spatial activations.   
            sp1_gen, sp2_gen, sp3_gen = self.activations.compute(eval_model=self.model,
                                                                inputs=input_gen_class_stacked,
                                                                activation_type=self.cfg.Eval.ActivationType)
            # print(f"After feature activation: {sp1_gen.shape[0]}")
            
            ## Overall KL-Div
            if "overallkldiv" in self.cfg.Eval.MetricsList and self.cfg.Eval.KLdiv.Overall: 
                print(f"Estimation Overall KL-Divergence Score ...")
                self.estimat_overall_kldiv(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                           targets=(sp1_prev, sp2_prev, sp3_prev),
                                           method=self.cfg.Eval.KLdiv.Methods[0] # GAP
                                           )
            
            ## Overall KL-div Tamed 
            if "overallkldiv-tamed" in self.cfg.Eval.MetricsList and self.cfg.Eval.KLdiv.Overall: 
                print(f"Estimating Tamed version of overall KL-Divergence Score ...")
                self.estimat_overall_kldiv(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                           targets=(sp1_prev, sp2_prev, sp3_prev),
                                           method=self.cfg.Eval.KLdiv.Methods[1], # tamed-GAP
                                           poolsize=self.cfg.Eval.KLdiv.PoolSize,
                                           stride=self.cfg.Eval.KLdiv.Stride)
            
            ## Overall Variance
            if "overall-variance" in self.cfg.Eval.MetricsList:
                print(f"Estimating Overall feature variance ...")
                self.estimate_overall_feature_variance(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                    method=self.cfg.Eval.FeatVariance.Methods[0], ## GAP
                                                    kernel=self.cfg.Eval.FeatVariance.PoolSize,
                                                    stride=self.cfg.Eval.FeatVariance.Stride)
            ## Tamed-Overall-Variance
            if "tamed-overall-variance" in self.cfg.Eval.MetricsList:
                print(f"Estimating tamed version of Overall feature variance ...")
                self.estimate_overall_feature_variance(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                    method=self.cfg.Eval.FeatVariance.Methods[1], ## Tamed-GAP
                                                    kernel=self.cfg.Eval.FeatVariance.PoolSize,
                                                    stride=self.cfg.Eval.FeatVariance.Stride)
            
            ## Calculate Class-wise KL-Div
            if "classwisekldiv" in self.cfg.Eval.MetricsList and self.cfg.Eval.KLdiv.ClassWise:
                print(f"Estimation Class-wise KL-Divergence Score ...")
                self.estimate_classwise_kldiv(inputs=(sp1_gen, sp2_gen, sp3_gen),
                                              targets=(sp1_prev, sp2_prev, sp3_prev),
                                              method=self.cfg.Eval.KLdiv.Methods[0] # GAP
                                              )
            ## Class-wise Tamed KL-Div 
            if "classwisekldiv-tamed" in self.cfg.Eval.MetricsList and self.cfg.Eval.KLdiv.ClassWise:
                print(f"Estimation Tamed version Class-wise KL-Divergence Score ...")
                self.estimate_classwise_kldiv(inputs=(sp1_gen, sp2_gen, sp3_gen),
                                              targets=(sp1_prev, sp2_prev, sp3_prev),
                                              method=self.cfg.Eval.KLdiv.Methods[1], # tamed-GAP
                                              poolsize=self.cfg.Eval.KLdiv.PoolSize,
                                              stride=self.cfg.Eval.KLdiv.Stride)
            ## Entropy Calculation 
            if "entropy" in self.cfg.Eval.MetricsList: 
                print(f"Estimating Shannon's entropy ...")
                self.estimate_entropy(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                      method=self.cfg.Eval.Entropy.Methods[0] # GAP
                                      )
            ## Tamed Version of Entropy
            if "entropy-tamed" in self.cfg.Eval.MetricsList:
                print(f"Estimating Tamed version of Shannon's entropy ...")
                self.estimate_entropy(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                      method=self.cfg.Eval.Entropy.Methods[1], # tamed-GAP
                                      kernel=self.cfg.Eval.Entropy.PoolSize,
                                      stride=self.cfg.Eval.Entropy.Stride)
            ## Classwise Entropy 
            if "class-entropy" in self.cfg.Eval.MetricsList: 
                print(f"Estimating Classwise Shannon's Entropy ... ")
                self.estimate_classwise_entropy(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        method=self.cfg.Eval.Entropy.Methods[0], # GAP
                                                        kernel=self.cfg.Eval.Entropy.PoolSize,
                                                        stride=self.cfg.Eval.Entropy.Stride)
            ## Tamed Classwise Entropy 
            if "tamed-class-entropy" in self.cfg.Eval.MetricsList: 
                print(f"Estimating Tamed version of Classwise Shannon's Entropy ... ")
                self.estimate_classwise_entropy(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        method=self.cfg.Eval.Entropy.Methods[1], # tamed-GAP
                                                        kernel=self.cfg.Eval.Entropy.PoolSize,
                                                        stride=self.cfg.Eval.Entropy.Stride)
            ## Feature Variance and their centroid 
            if "class-variance" in self.cfg.Eval.MetricsList:
                print(f"Estimating Classwise feature variance and their centroids ...")
                self.estimate_feature_variance_and_centroids(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                             method=self.cfg.Eval.FeatVariance.Methods[0], ## GAP
                                                             kernel=self.cfg.Eval.FeatVariance.PoolSize,
                                                             stride=self.cfg.Eval.FeatVariance.Stride)
            if "tamed-class-variance" in self.cfg.Eval.MetricsList:
                print(f"Estimating Tamed version of classwise feature variance and their centroids ...")
                self.estimate_feature_variance_and_centroids(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                             method=self.cfg.Eval.FeatVariance.Methods[1], ## tamed-GAP
                                                             kernel=self.cfg.Eval.FeatVariance.PoolSize,
                                                             stride=self.cfg.Eval.FeatVariance.Stride)
            ## Perform Manifold analysis in feature space.
            if "tsne" in self.cfg.Eval.MetricsList: 
                print(f"Performing Manifold Analysis on input features ...")
                self.classwise_manifold_analysis(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                pca_thresh=self.cfg.Eval.Manifold.PcaThresh, 
                                                perplexity=self.cfg.Eval.Manifold.Perplexity, 
                                                k=self.cfg.Eval.Manifold.Kneighbors,
                                                n_components=2)
            if "tsne3d" in self.cfg.Eval.MetricsList: 
                print(f"Performing Manifold Analysis on input features ...")
                self.classwise_manifold_analysis(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                pca_thresh=self.cfg.Eval.Manifold.PcaThresh, 
                                                perplexity=self.cfg.Eval.Manifold.Perplexity, 
                                                k=self.cfg.Eval.Manifold.Kneighbors,
                                                n_components=3)
            ## Perform Overall Manifold analysis in feature space.
            if "overall-tsne" in self.cfg.Eval.MetricsList: 
                print(f"Performing Overall t-SNE analysis on input features ...")
                self.overall_manifold_analysis(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                pca_thresh=self.cfg.Eval.Manifold.PcaThresh, 
                                                perplexity=self.cfg.Eval.Manifold.Perplexity, 
                                                k=self.cfg.Eval.Manifold.Kneighbors,
                                                n_components=2)
            if "overall-tsne3d" in self.cfg.Eval.MetricsList: 
                print(f"Performing Overall t-SNE analysis on input features ...")
                self.overall_manifold_analysis(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                pca_thresh=self.cfg.Eval.Manifold.PcaThresh, 
                                                perplexity=self.cfg.Eval.Manifold.Perplexity, 
                                                k=self.cfg.Eval.Manifold.Kneighbors,
                                                n_components=3)
            ## Calculate DBSCAN modes 
            if "modes" in self.cfg.Eval.MetricsList:
                print(f"Estimating number of modes ...")
                eps_ranges = [self.cfg.Eval.DBSCANModes.EpsRange1,self.cfg.Eval.DBSCANModes.EpsRange2,self.cfg.Eval.DBSCANModes.EpsRange3]
                self.estimate_classwise_dbscan_modes(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                     eps_range=eps_ranges, 
                                                     min_samples=self.cfg.Eval.DBSCANModes.MinSamples, 
                                                     scale_features=self.cfg.Eval.DBSCANModes.ScaleFeature)
            ## Calculate Contraction Coefficient
            if "contraction-coeff" in self.cfg.Eval.MetricsList: 
                print(f"Estimating Contraction Coefficients ...")
                self.estimate_overall_contraction_coeff(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        targets=(sp1_prev, sp2_prev, sp3_prev), 
                                                        percentile=self.cfg.Eval.ContractionCoeff.Percentile,
                                                        original_dist=False,
                                                        method='worst-case',
                                                        p=self.cfg.Eval.ContractionCoeff.P) ## generation-by-generation estimation
            ## Calculate lambda wrt original distribution 
            if "contraction-coeff-orig" in self.cfg.Eval.MetricsList: 
                print(f"Estimating contraction coefficient w.r.t. original distribution ...")
                self.estimate_overall_contraction_coeff(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        targets=(sp1_ref, sp2_ref, sp3_ref), 
                                                        percentile=self.cfg.Eval.ContractionCoeff.Percentile, 
                                                        original_dist=True,
                                                        p=self.cfg.Eval.ContractionCoeff.P) ## generation to G_0 estimation
            ## Classwise Contraction Coefficient
            if "class-contraction-coeff" in self.cfg.Eval.MetricsList: 
                print(f"Estimating class Contraction Coefficients ...")
                self.estimate_classwise_contraction_coeff(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        targets=(sp1_prev, sp2_prev, sp3_prev), 
                                                        percentile=self.cfg.Eval.ContractionCoeff.Percentile,
                                                        original_dist=False,
                                                        p=self.cfg.Eval.ContractionCoeff.P) ## generation-by-generation estimation
                                                        
            ## Classwise lambda wrt original distribution 
            if "class-contraction-coeff-orig" in self.cfg.Eval.MetricsList: 
                print(f"Estimating class contraction coefficient w.r.t. original distribution ...")
                self.estimate_classwise_contraction_coeff(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                        targets=(sp1_ref, sp2_ref, sp3_ref), 
                                                        percentile=self.cfg.Eval.ContractionCoeff.Percentile, 
                                                        original_dist=True,
                                                        p=self.cfg.Eval.ContractionCoeff.P) ## generation to G_0 estimation
            ## Calculate overall polynomial drift 
            if "overall-max-ploy-drif" in self.cfg.Eval.MetricsList and "overall-mean-ploy-drif" in self.cfg.Eval.MetricsList: 
                print("Estimation overall mean/max plolynomial drifts...")
                self.estimate_overall_poly_drift(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                targets=(sp1_prev, sp2_prev, sp3_prev), 
                                                p=self.cfg.Eval.ContractionCoeff.P)
            ## Calculate classwise polynomial drift
            if "class-max-ploy-drif" in self.cfg.Eval.MetricsList and "class-mean-ploy-drif" in self.cfg.Eval.MetricsList: 
                print("Estimation classwife mean/max plolynomial drifts...")
                self.estimate_classwise_poly_drift(inputs=(sp1_gen, sp2_gen, sp3_gen), 
                                                    targets=(sp1_prev, sp2_prev, sp3_prev), 
                                                    p=self.cfg.Eval.ContractionCoeff.P)

            ## Calculate FID Score
            if "fid" in self.cfg.Eval.MetricsList:
                print("Estimating Sequential FID Score ...")
                self.estiamte_fid(inputs=(sp1_gen, sp2_gen, sp3_gen),
                                   targets=(sp1_prev, sp2_prev, sp3_prev))

            ## Reassign variables 
            sp1_prev, sp2_prev, sp3_prev = sp1_gen, sp2_gen, sp3_gen
            ## Save intermediate results
            print(f"Saving intermediate results ...")
            np.save(f"{self.cfg.Eval.GeneratedDataBase}/{self.cfg.Eval.FileName}.npy", self.score_dict)

        # ## Estimage centroid drift
        # if "class-centroids" in self.cfg.Eval.MetricsList: 
        #     centroid_drift = compute_centroid_drift(self.score_dict["class-centroids"])
        #     self.score_dict["class-centroid-drift"] = centroid_drift
        # ## Estimate tamed centroid drift
        # if "tamed-class-centroids" in self.cfg.Eval.MetricsList:
        #     centroid_drift_tamed = compute_centroid_drift(self.score_dict["tamed-class-centroids"])
        #     self.score_dict["class-centroid-drift-tamed"] = centroid_drift_tamed
        
        return self.score_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", help="path to the experiment file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()
    print(f"Generated files at: {cfg.Eval.GeneratedDataBase}")

    gc_analysis = GenerationalCollapseAnalysis(model=default_model, cfg=cfg)
    ## Feature space analysis
    output_dict = gc_analysis.start_collapse_analysis()
    ## Frequency domain Analysis
    # output_dict = gc_analysis.start_frequency_domain_analysis()
    ## Save the dictionary as npz file 
    np.save(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}.npy", output_dict)
