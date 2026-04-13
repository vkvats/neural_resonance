# import torch 
import numpy as np 
import matplotlib.pyplot as plt
import glob, os
import cv2
import argparse

def main(args): 
    ## Generated Sample path 
    # base_path = "/nfs/thundurus/data/md0/InfDiffUncond/samples"
    model_name = args.model_name
    model_path = args.log_dir

    ## output path 
    out_path = f"{args.base_dir}/training/{model_name}_train"

    ## list of all files 
    files_list = glob.glob(f"{model_path}/*.npz")
    print(files_list)

    ## Load images 
    images = np.load(files_list[0])
    images = images["arr_0"] 
    print(images.shape)

    classes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    total_images = len(images)
    total_itr = total_images // len(classes)
    class_idicies = classes * total_itr
    assert(len(class_idicies) == total_images), "Total images should match, total number of class indicies !!"

    ## Write the generated images
    img_no = 0
    os.makedirs(out_path, exist_ok=True)
    for idx, img in enumerate(images): 
        class_label = class_idicies[idx]
        if class_label == 0: 
            img_no += 1
        filename = os.path.join(out_path, f"{class_label}_{img_no:0>5}.npy") ## we might not neet to save a .png image, we might just save as .npy
        np.save(filename, img) ## numpy will be used for saving. 

    print("All images written")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='official Implementation of infinite-diffusion')
    parser.add_argument('--model_name', help='model_name')
    parser.add_argument('--log_dir', help='sampled images dir name')
    parser.add_argument('--base_dir', help='base dataset dir')
    parser.add_argument('--exp_name', default="retrained", help="latent-feedback or retrained")
    args = parser.parse_args()
    main(args)