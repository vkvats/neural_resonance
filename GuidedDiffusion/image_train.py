"""
Train a diffusion model on images.
"""

import argparse, sys
from config import get_cfg_defaults
from guided_diffusion import dist_util, logger
from guided_diffusion.image_datasets import load_data
from guided_diffusion.resample import create_named_schedule_sampler
from guided_diffusion.script_util import (
    create_model_and_diffusion,
)
from guided_diffusion.train_util import TrainLoop

def main(cfg):
    
    dist_util.setup_dist(cfg=cfg)
    logger.configure(dir=cfg.Dataset.LogDir, 
                     format_strs=None, 
                     comm=None, 
                     log_suffix="")

    logger.log("creating model and diffusion...")
    ## Create model
    model, diffusion = create_model_and_diffusion(cfg=cfg)
    model.to(dist_util.dev())
    schedule_sampler = create_named_schedule_sampler(cfg.Defaults.ScheduleSampler, diffusion)

    logger.log("creating data loader...")
    ######## Dataloader #################
    data = load_data(
        data_dir=cfg.Dataset.DataDir,
        batch_size=cfg.Defaults.BatchSize,
        image_size=cfg.Unet.ImgSize,
        class_cond=cfg.Unet.ClassCond,
        deterministic=cfg.Dataset.Shuffle,
        random_crop=cfg.Dataset.RandomCrop,
        random_flip=cfg.Dataset.RandomFlip,
        dataset=cfg.Dataset.Dataset,
    )

    logger.log("training...")
    TrainLoop(
        model=model,
        diffusion=diffusion,
        data=data,
        batch_size=cfg.Defaults.BatchSize,
        microbatch=cfg.Defaults.Microbatch,
        lr=cfg.Defaults.LR,
        ema_rate=cfg.Defaults.EMArate,
        log_interval=cfg.Defaults.LogInterval,
        save_interval=cfg.Defaults.SaveInterval,
        resume_checkpoint=cfg.Defaults.ResumeCheckpoint,
        use_fp16=cfg.Defaults.UseFP16,
        fp16_scale_growth=cfg.Defaults.FP16ScaleGrowth,
        schedule_sampler=schedule_sampler,
        weight_decay=cfg.Defaults.WeightDecay,
        lr_anneal_steps=cfg.Defaults.LRannealSteps,
        cfg_=cfg,
    ).run_loop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='official Implementation of infinite-diffusion')
    parser.add_argument('--experiment_file')
    parser.add_argument('--data_dir')
    parser.add_argument('--log_dir') 

    args = parser.parse_args()
    # Load config file
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.Dataset.DataDir = args.data_dir
    cfg.Dataset.LogDir = args.log_dir
    # cfg.freeze()

    main(cfg)
