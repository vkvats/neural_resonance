# import torch 
import numpy as np 
import matplotlib.pyplot as plt
import glob, os
import cv2
import argparse

def main(args): 
    ## Generated Sample path 
    base_path = "/nfs/thundurus/data/md0/InfDiffImgNetUncond/samples"
    model_name = args.model_name
    model_path = f"{base_path}/{model_name}"

    ## output path 
    out_path = f"/nfs/thundurus/data/md0/InfDiffImgNetUncond/trainDatasets/{model_name}_train"

    ## list of all files 
    files_list = glob.glob(f"{model_path}/*.npz")
    print(files_list)

    ## Load images 
    images = np.load(files_list[0])
    images = images["arr_0"] 
    print(images.shape)

    classes = [0, 1, 2, 3, 4]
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
    args = parser.parse_args()
    main(args)