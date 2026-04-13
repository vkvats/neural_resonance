import os
import torch, random 
import numpy as np
import torchvision
from PIL import Image
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
import torch.distributed as dist
# from models import * 


def plot_images(images):
    plt.figure(figsize=(32, 32))
    plt.imshow(torch.cat([
        torch.cat([i for i in images.cpu()], dim=-1),
    ], dim=-2).permute(1, 2, 0).cpu())
    plt.show()


def save_images(images, path, **kwargs):
    grid = torchvision.utils.make_grid(images, **kwargs)
    ndarr = grid.permute(1, 2, 0).to('cpu').numpy()
    im = Image.fromarray(ndarr)
    im.save(path)


def get_data(cfg):
    transforms = torchvision.transforms.Compose([
        # torchvision.transforms.Resize(80),  # args.image_size + 1/4 *args.image_size
        # torchvision.transforms.RandomResizedCrop(args.image_size, scale=(0.8, 1.0)),
        torchvision.transforms.ToTensor(),
        # torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    train_dataset = torchvision.datasets.MNIST(root=cfg.TRAIN.DATA_ROOT, transform=transforms,
                             train=True, 
                             download=cfg.TRAIN.DATA_DOWNLOAD)
    test_dataset = torchvision.datasets.MNIST(root=cfg.TEST.DATA_ROOT, transform=transforms,
                             train=False, 
                             download=True)
    return train_dataset, test_dataset

def get_test_data(cfg):
    test_dataset = torchvision.datasets.MNIST(root=cfg.TEST.DATA_ROOT, 
                             train=False, 
                             download=True)
    return test_dataset


def setup_logging(run_name):
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs(os.path.join("models", run_name), exist_ok=True)
    os.makedirs(os.path.join("results", run_name), exist_ok=True)

def save_config(cfg, path):
    with open(path, 'w') as f:
        f.write(cfg.dump()) 

def synchronize():
    """
    Helper function to synchronize (barrier) among all processes when
    using distributed training
    """
    if not dist.is_available():
        return
    if not dist.is_initialized():
        return
    world_size = dist.get_world_size()
    if world_size == 1:
        return
    dist.barrier()

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


## Randomise the patches in batch
def randomise_patches(patches_): 
    ## Generate random number 
    B, _, C = patches_.shape
    new_order = torch.randperm(C)
    random_patches = torch.zeros_like(patches_)
    for b in range(B): 
        i=0
        for idx in new_order: 
            random_patches[b][:,i] = patches_[b][:,idx]
            i += 1
    return random_patches

def shuffle_truffle(patcher, unpatcher, randomizer, images): 
    patches = patcher(images)
    patches = randomizer(patches)
    imges = unpatcher(patches)
    return imges

