from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse, os, random, glob, math, warnings
import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg
from scipy.linalg import sqrtm
from typing import Iterable, Optional, Tuple
import blobfile as bf
from PIL import Image

from mnistClassification.mnist_inception import MNISTInception
from activation_loader import ActivationReader
from eval_utils import load_inception_model, load_input_files, round_

## model instance
eval_model = MNISTInception()

######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

################################### FID ##############################################
class FIDStatistics:
    # def __init__(self, mu: np.ndarray, sigma: np.ndarray):
    #     self.mu = mu
    #     self.sigma = sigma

    def frechet_distance(self, gen, ref, eps=1e-6):
        """
        Compute the Frechet distance between two sets of statistics.
        """
        # https://github.com/bioinf-jku/TTUR/blob/73ab375cdf952a12686d9aa7978567771084da42/fid.py#L132
        mu1, sigma1 = ref[0], ref[1] 
        mu2, sigma2 = gen[0], gen[1]

        mu1 = np.atleast_1d(mu1)
        mu2 = np.atleast_1d(mu2)

        sigma1 = np.atleast_2d(sigma1)
        sigma2 = np.atleast_2d(sigma2)

        assert (
            mu1.shape == mu2.shape
        ), f"Training and test mean vectors have different lengths: {mu1.shape}, {mu2.shape}"
        assert (
            sigma1.shape == sigma2.shape
        ), f"Training and test covariances have different dimensions: {sigma1.shape}, {sigma2.shape}"

        diff = mu1 - mu2

        # product might be almost singular
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
        if not np.isfinite(covmean).all():
            msg = (
                "fid calculation produces singular product; adding %s to diagonal of cov estimates"
                % eps
            )
            warnings.warn(msg)
            offset = np.eye(sigma1.shape[0]) * eps
            covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

        # numerical error might give slight imaginary component
        if np.iscomplexobj(covmean):
            # if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            #     m = np.max(np.abs(covmean.imag))
            #     raise ValueError("Imaginary component {}".format(m))
            covmean = covmean.real

        tr_covmean = np.trace(covmean)

        return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    
    ## Functions 
    def compute_mu_sigma(self, activations):
        mu = np.mean(activations, axis=0)
        sigma = np.cov(activations, rowvar=False)
        return mu, sigma

    def compute_fid_score(self, generated, observed):
        ## Estimate MU and Sigma for activations 
        mu_gen, sigma_gen = self.compute_mu_sigma(generated)
        mu_ref, sigma_ref = self.compute_mu_sigma(observed)
        ## estimate score 
        fid_ = self.frechet_distance(ref=(mu_ref, sigma_ref), 
                                     gen=(mu_gen, sigma_gen))

        return fid_


##### calculate frechet inception distance: Machine learning mastery #################
def calculate_fid_mlm(ref, gen):
	# calculate mean and covariance statistics
	mu1, sigma1 = ref.mean(axis=0), np.cov(ref, rowvar=False)
	mu2, sigma2 = gen.mean(axis=0), np.cov(gen, rowvar=False)
	# calculate sum squared difference between means
	ssdiff = np.sum((mu1 - mu2)**2.0)
	# calculate sqrt of product between cov
	covmean = sqrtm(sigma1.dot(sigma2))
	# check and correct imaginary numbers from sqrt
	if np.iscomplexobj(covmean):
		covmean = covmean.real
	# calculate score
	fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
	return fid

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
    selected_idx = np.random.choice(class_idx, size=(5000,), replace=False)
    mnist_orig_class = mnist_orig_img[selected_idx]
    return mnist_orig_class

def generated_mnist_class_selection(start, end, step, images_): 
    images_out = []
    for idx in range(start, end, step): 
        images_out.append(images_[idx])
    return np.array(images_out)

def extract_classwise_image(images_, labels_=None, type_="gen"):
    output = [] 
    for class_no in range(10):
        if type_=="gen": 
            class_img_tmp = generated_mnist_class_selection(start=class_no, 
                                                            end=50000, 
                                                            step=10, 
                                                            images_=images_) 
            output.append(class_img_tmp)
        else: 
            class_img_tmp = original_mnist_class_selection(images_, labels_, class_no)  
            output.append(class_img_tmp)
    return output


def estimate_FIDs(generated, referenced): 
    sp1_gen, sp2_gen, sp3_gen = generated
    sp1_prev, sp2_prev, sp3_prev = referenced
    FID_ = FIDStatistics()
    fid1 = FID_.compute_fid_score(generated=sp1_gen, observed=sp1_prev)
    fid2 = FID_.compute_fid_score(generated=sp2_gen, observed=sp2_prev)
    fid3 = FID_.compute_fid_score(generated=sp3_gen, observed=sp3_prev)
    print(f"FID: {fid1}, sFID x3: {fid2}, sFID maxPool2: {fid3}")
    return fid1, fid2, fid3

def stacked_list_to_array(list_): 
    arr_ = []
    for a in list_: 
        arr_.extend(a)
    arr_ = np.stack(arr_, axis=0)
    return arr_

def estimate_kl_div(input_, target_):
    input_ = F.softmax(torch.from_numpy(input_), dim=1)
    target_ =  F.softmax(torch.from_numpy(target_), dim=1)
    kl_divergence = F.kl_div(torch.log(input_), target_, reduction='batchmean', log_target=True)
    kl = kl_divergence.detach().numpy()
    return kl



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", help="path to the experiment file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()
    print(f"Generated files at: {cfg.Eval.GeneratedDataBase}")

    score_dict = {}
    all_models = range(cfg.Eval.Checkpoints) if type(cfg.Eval.Checkpoints)== int else cfg.Eval.Checkpoints
    ## Load inception model
    inception_model = load_inception_model(model=eval_model, 
                                        model_weights_path=cfg.Eval.ReferenceModelWeights)

    
    if cfg.Eval.ClassWise: 
        print("Loading Class-wise Observed Images ...")
        if all_models[0] in [0,1]:
            inputs_ref, inputs_ref_label =  load_original_mnist_data(mnist_train = "/nfs/thundurus/data/md0/datasets/mnist_train")
            inputs_ref_class = extract_classwise_image(images_=inputs_ref,
                                                    labels_=inputs_ref_label,
                                                    type_="orig")
        else: 
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{all_models[0]-1}/{cfg.Eval.GeneratedDataFile}"
            ## load image data
            print(f"Loading generated Images for reference mnist:{all_models[0]-1} ...")
            inputs_gen = load_input_files(gen_data_path,
                                          adjust_range=True)
            inputs_ref_class = extract_classwise_image(images_=inputs_gen, 
                                                    labels_=None, 
                                                    type_="gen")
        ## Stacked array 
        input_ref_class_stacked = stacked_list_to_array(list_=inputs_ref_class)
        ## Load Spatial activations.
        activation_reader=ActivationReader(cfg=cfg)
        sp1_ref, sp2_ref, sp3_ref = activation_reader.compute(eval_model=inception_model,
                                                            inputs=input_ref_class_stacked,
                                                            activation_type="spatial")
        sp1_prev, sp2_prev, sp3_prev = sp1_ref, sp2_ref, sp3_ref
        for model_n in all_models: 
            model_name_ = f"mnist{model_n}"
            print(f"\n**************** Evaluating model : {model_name_} ****************")
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_n}/{cfg.Eval.GeneratedDataFile}"
            ## load image data
            print("Loading generated Images ...")
            inputs_gen = load_input_files(gen_data_path,
                                          adjust_range=True)## NOTE: range of images are adjusted from -1,1 to 0, 255 for images
            input_gen_class = extract_classwise_image(images_=inputs_gen, 
                                                      labels_=None, 
                                                      type_="gen")
            input_gen_class_stacked = stacked_list_to_array(list_=input_gen_class)
            ## Load Spatial activations.   
            sp1_gen, sp2_gen, sp3_gen = activation_reader.compute(eval_model=inception_model,
                                                                inputs=input_gen_class_stacked,
                                                                activation_type="spatial")
            ## Overall KL-Div
            kl_div_list = [] 
            kl_value = float(estimate_kl_div(input_=sp1_gen, target_=sp1_prev))
            kl_div_list.append(kl_value) ## overall KL-Div
            ## Calculate Class-wise KL-Div
            s = 0
            # class_fid1, class_fid2, class_fid3 = [], [], []
            for e in range(5000,50001,5000): 
                sp1_gen_c, sp2_gen_c, sp3_gen_c = sp1_gen[s:e,:], sp2_gen[s:e,:], sp3_gen[s:e,:]
                sp1_prev_c, sp2_prev_c, sp3_prev_c = sp1_prev[s:e,:], sp2_prev[s:e,:], sp3_prev[s:e,:]
                # print("Estimating sequential FID")
                # fid1_c, fid2_c, fid3_c = estimate_FIDs(generated=(sp1_gen_c, sp2_gen_c, sp3_gen_c),
                #                                     referenced=(sp1_prev, sp2_prev, sp3_prev))
                kl_div_class = float(estimate_kl_div(input_=sp1_gen_c, target_=sp1_prev_c))
                kl_div_list.append(kl_div_class)
                ## add to dictionary
                # class_fid1.append(fid1_c)
                # class_fid2.append(fid2_c)
                # class_fid3.append(fid3_c)
                ## Move the index
                s = e 
            ## save scores into dictionary 
            score_dict[f"{model_name_}"] = kl_div_list
            # score_dict[f"{model_name_}"] = (class_fid1, class_fid2, class_fid3, kl_div_list) ## FID, sFID_x3, sFID_maxPool
            if cfg.Eval.SequentialEstimate:  
                sp1_prev, sp2_prev, sp3_prev = sp1_gen, sp2_gen, sp3_gen
    else:  
        if all_models[0] in [1,]:
            print("Loading original Observed Images ...") 
            inputs_ref, inputs_ref_label =  load_original_mnist_data(mnist_train = "/nfs/thundurus/data/md0/datasets/mnist_train")
            inputs_ref_class = extract_classwise_image(images_=inputs_ref,
                                                    labels_=inputs_ref_label,
                                                    type_="orig")
        else: 
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{all_models[0]-1}/{cfg.Eval.GeneratedDataFile}"
            ## load image data
            print(f"Loading generated Images for reference mnist:{all_models[0]-1} ...")
            inputs_gen = load_input_files(gen_data_path, 
                                          adjust_range=True) ## NOTE: range of images are adjusted from -1,1 to 0, 255 for images
            inputs_ref_class = extract_classwise_image(images_=inputs_gen, 
                                                    labels_=None, 
                                                    type_="gen")
        ## Stacked array 
        inputs_ref = stacked_list_to_array(list_=inputs_ref_class)
        ## Randomly shuffle the reference images
        if cfg.Eval.RandomShuffle: 
                np.random.shuffle(inputs_ref)
        
        ## Load Spatial activations.
        activation_reader=ActivationReader(cfg=cfg)
        sp1_ref, sp2_ref, sp3_ref = activation_reader.compute(eval_model=inception_model,
                                                            inputs=inputs_ref,
                                                            activation_type="spatial")
        ## FID estimation Loop 
        sp1_prev, sp2_prev, sp3_prev = sp1_ref, sp2_ref, sp3_ref
        for model_n in all_models: 
            model_name_ = f"mnist{model_n}"
            print(f"\n**************** Evaluating model : {model_name_} ****************")
            gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_n}/{cfg.Eval.GeneratedDataFile}"
            ## load image data
            print("Loading generated Images ...")
            inputs_gen = load_input_files(gen_data_path,
                                          adjust_range=True)## NOTE: range of images are adjusted from -1,1 to 0, 255 for images
            input_gen_class = extract_classwise_image(images_=inputs_gen, 
                                                    labels_=None, 
                                                    type_="gen")
            inputs_gen = stacked_list_to_array(list_=input_gen_class)
            ## Repeat Image Test
            if cfg.Eval.RepeatImageTest: 
                print(f"Performing Repeat Image Test ...")
                start_img_idx = np.random.randint(low=0, high=len(inputs_gen)-cfg.Eval.NumClasses, size=1)
                repeat_img_set = []
                for idx in range(cfg.Eval.NumClasses): 
                    repeat_img_set.append(inputs_gen[idx+start_img_idx].reshape(cfg.Eval.ImgShape))
                inputs_gen = np.stack(repeat_img_set*cfg.Eval.RepeatTimes, axis=0)
                    
            ## randomise the loaded images 
            if cfg.Eval.RandomShuffle: 
                np.random.shuffle(inputs_gen)
            ## Load Spatial activations.   
            sp1_gen, sp2_gen, sp3_gen = activation_reader.compute(eval_model=inception_model,
                                                                inputs=inputs_gen,
                                                                activation_type="spatial")
            ## FID related function calls 
            if cfg.Eval.SequentialEstimate: 
                print("Performing sequential FID")
                fid1, fid2, fid3 = estimate_FIDs(generated=(sp1_gen, sp2_gen, sp3_gen),
                                                    referenced=(sp1_prev, sp2_prev, sp3_prev))
            else: 
                fid1, fid2, fid3 = estimate_FIDs(generated=(sp1_gen, sp2_gen, sp3_gen),
                                                referenced=(sp1_ref, sp2_ref, sp3_ref))
            ## save scores into dictionary 
            score_dict[f"{model_name_}"] = (fid1, fid2, fid3) ## FID, sFID_x3, sFID_maxPool
            sp1_prev, sp2_prev, sp3_prev = sp1_gen, sp2_gen, sp3_gen

    ## Save the dictionary as npz file 
    np.save(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FIDFileName}.npy", score_dict)



    

    

