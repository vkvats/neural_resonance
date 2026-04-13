from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os, time, argparse, sys, gc, datetime
import torch 
import torch.nn as nn 
import torch.nn.functional as F
from torch import optim 
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
import torch.backends.cudnn as cudnn
from mnist_inception import *
from utils_mnist import *
# from config import *
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
local_rank = int(os.environ["LOCAL_RANK"])
num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
is_distributed = num_gpus > 1

parser = argparse.ArgumentParser(description='MNIST Classification model')
parser.add_argument('--experiment_file', help='experiment file path')
parser.add_argument('--pin_m', action='store_true', help='data loader pin memory')
parser.add_argument("--local_rank", type=int, default=local_rank)
parser.add_argument('--device', default='cuda', help='select model')
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
# parse arguments and check
args = parser.parse_args()
# print("argv:", sys.argv[1:])

############################ config functions ##############################

from yacs.config import CfgNode as CN

# from lib.utils.comm import comm
_C = CN()
## Four stage model
_C.TRAIN = CN(new_allowed=True)
_C.TEST = CN(new_allowed=True)

def get_cfg_defaults():
  """Get a yacs CfgNode object with default values for my_project."""
  # Return a clone so that the defaults will not be altered
  # This is for the "local variable" use pattern
  return _C.clone()


############################################################################

## Training function 
def train(model, loss, optim, trainImgLoader, testImgLoader, start_epoch, cfg_): 

    l = len(trainImgLoader)
    
    ## Training loop
    for epoch_idx in range(start_epoch, cfg_.TRAIN.EPOCHS):
        global_step = len(trainImgLoader) * epoch_idx

        if is_distributed: 
            trainImgLoader.sampler.set_epoch(epoch_idx)
        train_acc = []

        for batch_idx, (img1, label1) in enumerate(trainImgLoader):

            global_step = len(trainImgLoader) * epoch_idx + batch_idx
            do_summary = global_step % cfg_.TRAIN.SUMMARY_FREQ == 0
            model.train() 
            optim.zero_grad() 
            img1, label1 = img1.to("cuda"), label1.to("cuda")
            print(img1.min(), img1.max())
            y_pred1 = model(img1, softmax=True)
            loss_val = loss(y_pred1, label1)
            train_acc.append(Accuracy(y_pred1, label1).detach().cpu().numpy())
            loss_val.backward() 
            optim.step()

            ## epoch summary 
            if (not is_distributed) or (dist.get_rank() == 0): 
                if do_summary: 
                    print(f"Epoch:{epoch_idx}/{cfg_.TRAIN.EPOCHS}, TrainLoss: {loss_val}, TrainAcc: {np.mean(train_acc)*100}")

        ## Save the checkpoint
        if (not is_distributed) or (dist.get_rank() == 0):
            if (epoch_idx + 1) % cfg_.TRAIN.EPOCH_SAVE_FREQ == 0:
                print("Saving model ... ")
                torch.save({
                    'epoch': epoch_idx,
                    'model': model.module.state_dict(),
                    'optimizer': optim.state_dict()},
                    "{}/model_{:0>6}.ckpt".format(cfg_.TRAIN.LOGDIR, epoch_idx))
        ## Garbage collect
        gc.collect()

        ## Testing Function
        # if (not is_distributed) or (dist.get_rank() == 0):
        test_acc = []
        with torch.no_grad():  
            for batch_idx, (img1, label1) in enumerate(testImgLoader):      
                ## Regular images  
                img1, label1 = img1.to("cuda"), label1.to("cuda")
                y_pred1 = model(img1)
                test_acc.append(Accuracy(y_pred1, label1).detach().cpu().numpy())
        
        print(f"Test accuracy: {np.mean(test_acc)*100}")
    

def Accuracy(y_preds, labels):
    return (torch.argmax(y_preds, dim=1)== labels).sum() / y_preds.shape[0]


if __name__ == '__main__':
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()
    # save_config(cfg, f"{cfg.TRAIN.LOGDIR}/config.txt")

    if is_distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(
            backend="nccl", init_method="env://"
        )
        synchronize()

    set_random_seed(args.seed)
    device = torch.device(args.local_rank)

    if (not is_distributed) or (dist.get_rank() == 0):
        # create logger for mode "train" and "testall"
        if cfg.TRAIN.MODE == "train":
            if not os.path.isdir(cfg.TRAIN.LOGDIR):
                os.makedirs(cfg.TRAIN.LOGDIR)
            current_time_str = str(datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
            print("current time", current_time_str)
            print("creating new summary file")
            logger = SummaryWriter(cfg.TRAIN.LOGDIR)
        print("argv:", sys.argv[1:])

    ## model, loss function and optimizer
    print(f"*** Using Structure Transformer network...")
    model = MNISTInception() 
    model.to(device)
    model_loss = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                            lr=cfg.TRAIN.LR, 
                            betas=(0.9, 0.999)) 
                            # weight_decay=cfg.TRAIN.WEIGHT_DECAY)
        
    ## Start training
    start_epoch = 0

    if (not is_distributed) or (dist.get_rank() == 0):
        print("start at epoch {}".format(start_epoch))
        print('Number of model parameters: {}'.format(sum([p.data.nelement() for p in model.parameters()])))

    if is_distributed:
        print("Let's use", torch.cuda.device_count(), "GPUs!")
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank], output_device=args.local_rank,
        )
    else:
        if torch.cuda.is_available():
            print("Let's use", torch.cuda.device_count(), "GPUs!")
            model = nn.DataParallel(model)
        
    ## Dataset loader: get the MNIST dataset
    train_dataset, test_dataset = get_data(cfg)

    ## Distributed training sampling
    if is_distributed:
        train_sampler = torch.utils.data.DistributedSampler(train_dataset, 
                                                            num_replicas=dist.get_world_size(), 
                                                            rank=dist.get_rank())
        TrainImgLoader = DataLoader(train_dataset, 
                                    cfg.TRAIN.BATCH_SIZE, 
                                    sampler=train_sampler, 
                                    num_workers=2,
                                    drop_last=False, 
                                    pin_memory=args.pin_m)
        test_sampler = torch.utils.data.DistributedSampler(train_dataset, 
                                                            num_replicas=dist.get_world_size(), 
                                                            rank=dist.get_rank())
        TestImgLoader = DataLoader(train_dataset, 
                                    cfg.TRAIN.BATCH_SIZE, 
                                    sampler=train_sampler, 
                                    num_workers=2,
                                    drop_last=False, 
                                    pin_memory=args.pin_m)
    ## Call training function 
    train(model, model_loss, optimizer, TrainImgLoader, TestImgLoader, start_epoch, cfg)