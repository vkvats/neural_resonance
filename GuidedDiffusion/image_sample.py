"""
Generate a large batch of image samples from a model and save them as a large
numpy array. This can be used to produce samples for FID evaluation.
"""

import argparse
import os
from guided_diffusion import dist_util, logger
import numpy as np
import torch as th
import torch.distributed as dist
from config import get_cfg_defaults
from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import (
    create_model_and_diffusion,
)

############################ feature guidance ################################
## import pre-trained mnist model 
import sys
import torch
from guided_diffusion.image_datasets import load_data

sys.path.insert(1, './evaluations')
from mnistClassification.mnist_inception import MNISTInception

## model instance
class_guidance = MNISTInception()
model_weights_path = "./data_and_ckpts/mnist_classifier.ckpt" # "/nfs/thundurus/data/md0/vkvats/DiffusionProcess/checkpoints/mnist_classification/model_000049.ckpt"

def load_inception_model(model, model_weights_path): 
    state_dict = torch.load(model_weights_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict['model'], strict=True)
    return model.eval()

class_guidance = load_inception_model(model=class_guidance, model_weights_path=model_weights_path)
class_guidance.to(dist_util.dev())
class_guidance.eval()

######################################################################

def main(cfg):
    dist_util.setup_dist(cfg=cfg)
    logger.configure(dir=cfg.Dataset.LogDir, 
                     format_strs=None, 
                     comm=None, 
                     log_suffix="")

    logger.log("creating model and diffusion...")
    model, diffusion = create_model_and_diffusion(cfg=cfg)
    model.load_state_dict(
        dist_util.load_state_dict(cfg.Defaults.ModelPath, map_location="cpu")
    )
    model.to(dist_util.dev())
    if cfg.Defaults.UseFP16:
        model.convert_to_fp16()
    model.eval()

    ########## Feature guidance ############
    if cfg.Unet.Guidance:
        logger.log("creating data loader for feature guidance...")
        sampling_model = cfg.Dataset.LogDir.split("/")[-1]
        model_name = sampling_model[:5] 
        model_suffix = int(sampling_model[5:]) - 1
        print(f"Model: {sampling_model}, Name: {model_name}, Suffix:{model_suffix}")

        feat_data = load_data(
                data_dir=f"{cfg.Unet.FeatGuided.SamplingFrom}/{model_name}{model_suffix}_sample",
                batch_size=cfg.Defaults.BatchSize,
                image_size=cfg.Unet.ImgSize,
                class_cond=cfg.Unet.ClassCond,
                deterministic=cfg.Dataset.Shuffle, ## keep True for deterministic
                random_crop=cfg.Dataset.RandomCrop,
                random_flip=cfg.Dataset.RandomFlip,
                dataset=cfg.Dataset.Dataset,
            )

    logger.log("sampling...")
    all_images = []
    all_labels = []
    while len(all_images) * cfg.Defaults.BatchSize < cfg.Defaults.NumSamples:
        model_kwargs = {}
        ## Class conditional assignment is random
        if cfg.Unet.ClassCond:
            if not cfg.Unet.Guidance:
                classes  = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]*cfg.Defaults.PerClassCount)
                classes = th.from_numpy(classes).to('cuda')
                # classes = th.randint(
                #     low=0, high=cfg.Dataset.NumClasses, size=(cfg.Defaults.BatchSize,), device=dist_util.dev()
                # )
            elif cfg.Unet.Guidance: 
                ## Extract feature batch for feature-guided class conditionals 
                feat_batch, labels_ = next(iter(feat_data))
                feat_batch = (feat_batch+1.0)/2.0
                feat_batch = feat_batch.to('cuda')
                _, classes, _ = class_guidance(feat_batch, ## convert from [-1,1] to [0,1] range
                                               softmax=False,
                                               eval_=True) 
                ## need to flatten micro Cond for feature guidance 
                classes = torch.flatten(classes, start_dim=1) 
            else: 
                NotImplementedError("Choose between feature guidance and label-class conditional!!")
            model_kwargs["y"] = classes
        
        ## Sampling  
        sample_fn = (
            diffusion.p_sample_loop if not cfg.Defaults.UseDDIM else diffusion.ddim_sample_loop
        )
        sample = sample_fn(
            model,
            (cfg.Defaults.BatchSize, cfg.Unet.InputChannels, cfg.Unet.ImgSize, cfg.Unet.ImgSize),
            clip_denoised=cfg.Defaults.ClipDenoised,
            model_kwargs=model_kwargs,
        )
        ########### Convert to images #################
        # sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8) ## convert images from [-1,1] to [0,255]
        sample = sample.permute(0, 2, 3, 1)
        sample = sample.contiguous()

        gathered_samples = [th.zeros_like(sample) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_samples, sample)  # gather not supported with NCCL
        all_images.extend([sample.cpu().numpy() for sample in gathered_samples])
        if cfg.Unet.ClassCond:
            if not cfg.Unet.Guidance:
                gathered_labels = [
                    th.zeros_like(classes) for _ in range(dist.get_world_size())
                ]
                dist.all_gather(gathered_labels, classes)
                all_labels.extend([labels.cpu().numpy() for labels in gathered_labels])
            elif cfg.Unet.Guidance: 
                all_labels.extend(labels_['y'].cpu().numpy())
        logger.log(f"created {len(all_images) * cfg.Defaults.BatchSize} samples")

    arr = np.concatenate(all_images, axis=0)
    arr = arr[: cfg.Defaults.NumSamples]
    if cfg.Unet.ClassCond:
        if not cfg.Unet.Guidance: 
            label_arr = np.concatenate(all_labels, axis=0)
            label_arr = label_arr[: cfg.Defaults.NumSamples]
        elif cfg.Unet.Guidance: 
            label_arr = np.array(all_labels[: cfg.Defaults.NumSamples])
    if dist.get_rank() == 0:
        shape_str = "x".join([str(x) for x in arr.shape])
        out_path = os.path.join(logger.get_dir(), f"samples_{shape_str}.npz")
        logger.log(f"saving to {out_path}")
        if cfg.Unet.ClassCond:
            np.savez(out_path, arr, label_arr)
        else:
            np.savez(out_path, arr)

    dist.barrier()
    logger.log("sampling complete")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='official Implementation of Infinite Diffusion')
    parser.add_argument('--experiment_file', help='experiment file path')
    parser.add_argument('--model_path')
    parser.add_argument('--log_dir') 

    args = parser.parse_args()
    ## Load config file
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.Defaults.ModelPath = args.model_path
    cfg.Dataset.LogDir = args.log_dir
    # cfg.freeze()

    main(cfg)
