from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse, os, random, glob, math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from mnistClassification.mnist_inception import MNISTInception
from activation_loader import ActivationReader
from eval_utils import load_inception_model, load_input_files, round_

from ignite.metrics import InceptionScore as IS_ignite
from torchmetrics.image.inception import InceptionScore as IS_light

######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

## model instance
eval_model = MNISTInception()

##################### Pytorch Module-based Inception Score ################
def estimate_IS(ref_imgs_, fn_): 
        for img in ref_imgs_: 
            img = img[np.newaxis,:,:,:]
            img = torch.from_numpy(img).permute(0,3,1,2)
            fn_.update(img)
        return fn_.compute()

## Pytorch Supporting module-basee Inception score generation)
def module_based_inception_score(eval_model_, inputs, feats=10, module_name="ignite"):  
    if module_name=="ignite": 
        py_ignite = IS_ignite(num_features=feats, feature_extractor=eval_model_)
        py_ignite_score = estimate_IS(ref_imgs_=inputs, fn_=py_ignite) 
        return py_ignite_score
    elif module_name=="lightning": 
        py_light = IS_light(feature=eval_model_, splits=feats)
        py_light_score = estimate_IS(ref_imgs_=inputs, fn_=py_light)
        light_mean, light_std = py_light_score
        return light_mean, light_std
    else: 
        raise NotImplementedError("module not implemented.")  

########################### Guided Diffusion Inception Score ##########################
def guided_diffusion_inception_score(activations, split_size, eps=1e-16):
    scores = []
    for i in range(0, len(activations), split_size):
        part = activations[i : i + split_size]
        kl = part * (np.log(part + eps) - np.log(np.expand_dims(np.mean(part, 0), 0)+ eps))
        scores.append(np.exp(np.mean(np.sum(kl, 1))))
    return np.mean(scores), np.std(scores)

###################### Machine Learning Mastery Blog Implementation ##################
# https://machinelearningmastery.com/how-to-implement-the-inception-score-from-scratch-for-evaluating-generated-images/
def MLM_inception_score(yhat, n_split=10, eps=1E-16):
    scores = list()
    n_part = math.floor(yhat.shape[0] / n_split)
    for i in range(n_split):
        ix_start, ix_end = i * n_part, i * n_part + n_part
        p_yx = yhat[ix_start:ix_end]
        p_y = np.expand_dims(p_yx.mean(axis=0), 0)
        ## calculate KL divergence using log probabilities
        kl_d = p_yx * (np.log(p_yx + eps) - np.log(p_y + eps))
        is_score = np.exp(np.mean(kl_d.sum(axis=1)))
        scores.append(is_score)
    ## average across images
    is_avg, is_std = np.mean(scores), np.std(scores)
    return is_avg, is_std

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", help="path to the experiment file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()

    score_dict = {}
    ## Evaluation inception score for each model
    all_models = range(cfg.Eval.Checkpoints) if type(cfg.Eval.Checkpoints)== int else cfg.Eval.Checkpoints
    for model_no in all_models: 
        gen_data_path = f"{cfg.Eval.GeneratedDataBase}/mnist{model_no}/{cfg.Eval.GeneratedDataFile}"
        ## Load inception model
        inception_model = load_inception_model(model=eval_model, 
                                            model_weights_path=cfg.Eval.ReferenceModelWeights)
        activation_reader=ActivationReader(cfg=cfg)

        ## load image data
        if cfg.Eval.InceptionScore.EstimateObservedModel:
            print("Loading Observed Images ...") 
            inputs = load_input_files(cfg.Eval.ObservedDataPath) 
        else: 
            print("Loading Generated Images ...")
            ## Load the model and the activations
            model_name_ = f"mnist{model_no}"
            print(f"\n**************** Evaluating model : {model_name_} ****************")
            inputs = load_input_files(gen_data_path)
        
        ## Repeat Image Test
        if cfg.Eval.RepeatImageTest: 
            
            print(f"Performing Repeat Image Test ...")
            is_repeat_g, is_repeat_mlm = [],[]
            for itr_ in range(cfg.Eval.RepeatIteration): 
                start_img_idx = np.random.randint(low=0, high=len(inputs)-cfg.Eval.NumClasses, size=1)
                repeat_img_set = []
                for idx in range(cfg.Eval.NumClasses): 
                    repeat_img_set.append(inputs[idx+start_img_idx].reshape(cfg.Eval.ImgShape))
                inputs_repeat = np.stack(repeat_img_set*cfg.Eval.RepeatTimes, axis=0)
                ## Randomise the images 
                np.random.shuffle(inputs_repeat)
                ## Estimate model probabilities 
                model_probs_repeat = activation_reader.compute(eval_model=inception_model,
                                                               inputs=inputs_repeat,
                                                               activation_type="prob")
                ## Guided Diffusion method
                IS_guided_diff = guided_diffusion_inception_score(activations=model_probs_repeat, 
                                                                split_size=cfg.Eval.InceptionScore.GDSplitSize)
                mean_g = IS_guided_diff[0]
                is_repeat_g.append(mean_g)
                ## MLM methods
                IS_mlm = MLM_inception_score(yhat=model_probs_repeat, eps=1E-16, 
                                            n_split=cfg.Eval.InceptionScore.MLM_NSplit)
                mean_mlm = IS_mlm[0]
                is_repeat_mlm.append(mean_mlm)
            score_dict[f"{model_name_}_B{cfg.Eval.InceptionScore.GDSplitSize}"] = np.mean(is_repeat_g)
            score_dict[f"{model_name_}_B{len(inputs_repeat)//cfg.Eval.InceptionScore.MLM_NSplit}"] = np.mean(is_repeat_mlm)
            # print(f"Batch size: {cfg.Eval.InceptionScore.GDSplitSize} Mean IS for {cfg.Eval.RepeatIteration} iterations of repeat image test: {np.mean(is_repeat_g)}")
            # print(f"Batch size: {len(inputs_repeat)//cfg.Eval.InceptionScore.MLM_NSplit} Mean IS for {cfg.Eval.RepeatIteration} iterations of repeat image test: {np.mean(is_repeat_mlm)}")

        else: 
            ## randomise the loaded images 
            if cfg.Eval.RandomShuffle: 
                np.random.shuffle(inputs)
            
            ## PyTorch-Ignite Inception Score
            if cfg.Eval.InceptionScore.Ignite: 
                ignite_is = module_based_inception_score(inception_model, inputs, 
                                                        feats=10, 
                                                        module_name="ignite")
                print(f"Method: Ignite, Inception Score mean: {ignite_is}")

            ## Pytorch-lightning Inception Score
            if cfg.Eval.InceptionScore.Lightning:
                light_is_mean, light_is_std = module_based_inception_score(inception_model, inputs,
                                                                        feats=cfg.Eval.InceptionScore.LightSplitSize,
                                                                        module_name="lightning")
                print(f"Method: Lightning, Inception Score mean: {light_is_mean}, std: {light_is_std}")
            
            ################## Manual Inception score implementations ####################
            print("Estimating model probabilities ...")
            model_probs = activation_reader.compute(eval_model=inception_model, 
                                                    inputs=inputs, 
                                                    activation_type="prob")

            ## Guided-diffusion implementation of Inception Score
            if cfg.Eval.InceptionScore.GuidedDiffusion: 
                IS_guided_diff = guided_diffusion_inception_score(activations=model_probs, 
                                                                split_size=cfg.Eval.InceptionScore.GDSplitSize)
                mean_g, std_g = round_(IS_guided_diff[0], 5), round_(IS_guided_diff[1])
                print(f"Batch Size: {cfg.Eval.InceptionScore.GDSplitSize}, Inception Score mean: {mean_g}, std: {std_g}")
            
            if cfg.Eval.InceptionScore.MLM: 
                IS_mlm = MLM_inception_score(yhat=model_probs, eps=1E-16, 
                                            n_split=cfg.Eval.InceptionScore.MLM_NSplit)
                mean_mlm, std_mlm = round_(IS_mlm[0], 5), round_(IS_mlm[1])
                print(f"Batch size: {len(inputs)//cfg.Eval.InceptionScore.MLM_NSplit}, Inception Score mean: {mean_mlm}, std:{std_mlm}")

            ## save scores into dictionary 
            score_dict[f"{model_name_}_B{cfg.Eval.InceptionScore.GDSplitSize}"] = (mean_g, std_g)
            score_dict[f"{model_name_}_B{len(inputs)//cfg.Eval.InceptionScore.MLM_NSplit}"] = (mean_mlm, std_mlm)
            ## Break loop for observed model estimation: 
            if cfg.Eval.InceptionScore.EstimateObservedModel:
                break
        
    ## Save the dictionary as npz file 
    np.save(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.InceptionScore.FileName}.npy", score_dict)




    

