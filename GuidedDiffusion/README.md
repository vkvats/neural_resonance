## Overview

This repository contains official implementation of 'Neural Resonance' paper. This repository is curated in a way to facilitate experiments on MNIST dataset. 

## Experiments Details 

We have three variations on MNIST dataset for studing the long-term impact of latent-feedback on diffusion-based Image generative models. 

- class-conditional model: where class labels are used as conditional information for diffusion models 
- Latent-feedback model: where d-dimensional representations are extracted from a pre-trained classification network and used as conditional information in diffusion-based image generative models. 
- Uncnoditional models: where no conditional information is used in the image generation process. 

## Data and Checkpoints to start the experiments: 

We provide pre-trained weights for classification and latent-feedback model in `/data_and_ckpts` (https://drive.google.com/drive/folders/1P_DkSkl8SypeMHIfZCwm1P1tj-FvV_tj?usp=drive_link). Please download the `data_and_ckpts` folder and place it inside `GuidedDiffusion`

To succefully run class-conditional and unconditional experiments, first put the original MNIST training set in the `training` dir of corresponding experiments: The prepared training set can be downloaded from: `path/to/processed/training/data`

## pre-trained models: 

We provide pre-trained weights for two models: 
- pre-trained classification network for MNIST: `./data_and_ckpts/mnist_classifier.ckpt`
- pre-trained latent-feedback model: `./data_and_ckpts/latentfeedback_mnist/checkpoints/mnist1/model200000.pt`. 

We choose to provide this weights because for latent-feedback model, we only require only one model trained on original MNIST dataset. For all other experiments, class-conditional and unconditional, we require training more than 100 models in iterative fashion. We provide the scripts to successfully run those experiment on MNIST dataset. 

## Latent-Feedback Experiments: 

This experiment requires only the first model to be trained on original MNIST dataset, after that we use the generated images to modify the latent-conditional on the learned generative model. Below are the instructions to run the iterative-feedback sampling for 250 generations. 
- There are three relevant configuration files that you need to check before starting the sampling process `/config/experiments/` dir.
    - `infinite_latentfeedback_mnist.yaml`: controls the total number of iterative feedback experiments that you want to run.
    - `train_latentfeedback_mnist.yaml`: controls the hyperparameters for training the first model. Since we provide the pre-trained weights for the first generation model, this will not be used unless you want to modify things. 
    - `sample_latentfeedback_mnist.yaml`: controls the hyperparameters for sampling different generations. 
- How to run: `python3 infinite_latentfeedback_sampling.py`: as is, it will start the sampling process using the 10k test set images of the MNIST dataset to provide the latent-conditional features for the diffusion model. 

## Class-conditional Experiments: 

This iterations-feedback variation requires retraining 100 generations of class-label conditioned diffusion generative models. We do not provide the pre-trained weights for all 100 generations of models, but we provide the exact same setup to replicate our experiment. 

- There are three relevant configuration files that you need to check before starting this training-sampling-training process. 
    - `infinite_classconditional_mnist.yaml`: controls the various aspects of the iterative process and number of iterations.
    - `train_classconditional_mnist.yaml`: controls the hyperparameters for training the diffusion model.
    - `sample_classconditional_mnist.yaml`: controls the hyperparameters for sampling using the diffusion model. 
- Run: `python3 infinite_classconditional_training.py`: it will start the training-sampling-traning process where the model will use original MNIST training data to training the first generation, sample 50K images from the trained model and then use those generated image to train the second generation of model, and so on.

## Unconditional Experiments: 

This iterative-feedback variation requires retraning 100 generation of the unconditional diffusion model for image generation. We do not provide the pre-trained weights for all 100 generation of models, but we provide the exact same setup to replicate our experiment. 

- There are three relevant configuration files that you need to check before starting this training-sampling-training process. 
    - `infinite_unconditional_retrained_mnist.yaml`: controls the various aspects of the iterative process and number of iterations.
    - `train_unconditional_retrained_mnist.yaml`: controls the hyperparameters for training the diffusion model.
    - `sample_unconditional_retrained_mnist.yaml`: controls the hyperparameters for sampling using the diffusion model. 
- Run: `python3 infinite_unconditional_training.py`: it will run the iterative-feedback training-sampling-training loop for 100 iterations.

## Visualise the Generated Images: 

Once you have completed the image generation, you can visualize the evolution of generated image using `visualize_generations.ipynb` notebook. Remeber to point to the corred root dir for the generated `.npz` images at `ROOT_DIR` and also adjust other configurations in the same notebook block. 

## Hint for preparing ImageNet dataset used in this paper: 

We merge various classes from the imagenet 1000 class dataset using wordnet hierarchy. The details can be found here: `./GuidedDiffusion/datasets/imageNet-dataset-details.txt`

We also use different impulse responses from the OpenAir dataset, details can be found here: `./GuidedDiffusion/datasets/open-air-class-txt`

# Important Note: 
    - the latent-feedback sampling takes several days to sample 250 generations of images. 
    - both class-conditional and unconditional training-sampling-training loop takes upwards of 4 weeks to generation 100 generations of data. 
