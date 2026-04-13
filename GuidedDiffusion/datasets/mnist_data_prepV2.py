# import torch 
import numpy as np 
import matplotlib.pyplot as plt
import glob, os
import cv2
import argparse

def main(args): 
    ## Generated Sample path 
    model_name = args.model_name
    model_path = args.log_dir #f"{base_path}/{model_name}"

    ## output path 
    if args.exp_name == "latent-feedback":
        out_path =f"{args.base_dir}/samples/{model_name}_sample"
    else: 
        out_path = f"{args.base_dir}/training/{model_name}_train"
    print(out_path)

    ## list of all files 
    files_list = glob.glob(f"{model_path}/*.npz")
    print(files_list)

    ## Load images 
    arr = np.load(files_list[0])
    images = arr["arr_0"]
    # print(images.min(), images.max())
    class_idicies = arr["arr_1"]     
    assert(class_idicies.shape[0] == images.shape[0]), "Total images should match, total number of class indicies !!"

    ## Write the generated images
    img_no = 0
    os.makedirs(out_path, exist_ok=True)
    for class_label, img in zip(class_idicies,images): 
        img_no += 1
        filename = os.path.join(out_path, f"{class_label}_{img_no:0>5}.npy") ## we might not neet to save a .png image, we might just save as .npy
        np.save(filename, img)  

    print("\nAll images written")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='official Implementation of infinite-diffusion')
    parser.add_argument('--model_name', help='model_name')
    parser.add_argument('--log_dir', help='sampled images dir name')
    parser.add_argument('--base_dir', help='base dataset dir')
    parser.add_argument('--exp_name', default="retrained", help="latent-feedback or retrained")
    args = parser.parse_args()
    main(args)