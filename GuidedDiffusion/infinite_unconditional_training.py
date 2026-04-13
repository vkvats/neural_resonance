## Infinite training loop 
import argparse, os, sys, time
import subprocess
from config import get_cfg_defaults

experiment_file="./config/experiments/infinite_unconditional_retrained_mnist.yaml"

## Training 
parser = argparse.ArgumentParser(description='official Implementation of infinite-diffusion')
parser.add_argument('--experiment_file', default=experiment_file, help='experiment file path for trianing and sampling')    
 

## Call Python script for data preparation. 
# dataprep_main(model=current_model)
if __name__ == "__main__":
    args = parser.parse_args()
    ## Load config file for training 
    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    # cfg.freeze()

    model_start = cfg.Inf.ModelIterationStart
    model_end = cfg.Inf.ModelIterationStart + cfg.Inf.ModelIteration
    model_step = 1

    for itr_no in range(model_start, model_end, model_step): 
        
        model_training = f"mnist{itr_no}"
        model_training_from = f"mnist{itr_no - 1}_train"
        print(f"Training {model_training} using generated images from {model_training_from}")
        ## Training call 
        file_path = cfg.Inf.TrainFile
        datadir = f"{cfg.Inf.DataDirBase}/{model_training_from}"
        logdir = f"{cfg.Inf.LogDirBase}/checkpoints/{model_training}"

        train_command = ['mpiexec','-n','1','python3','image_train.py','--experiment_file',file_path,'--data_dir', datadir,'--log_dir', logdir]
        subprocess.run(train_command)
        time.sleep(10)

        ## Sampling call 
        logdir_s = f"{cfg.Inf.LogDirBase}/samples/{model_training}"
        model_path = f"{logdir}/{cfg.Inf.ModelCheckpoint}"
        print(f"Sampling {model_training} . . . .")
        file_path_s = cfg.Inf.SampleFile

        sample_command = ['mpiexec','-n','1','python3','image_sample.py','--experiment_file',file_path_s,'--model_path', model_path,'--log_dir', logdir_s]
        subprocess.run(sample_command)
        time.sleep(10)

        ## Data preparation call 
        print("Preparing data for next iteration . . . .")
        data_command = ['python3','./datasets/mnist_data_prep.py','--model_name',model_training, '--log_dir', logdir_s, '--base_dir', cfg.Inf.LogDirBase, '--exp_name', "retrained"]
        subprocess.run(data_command)

        time.sleep(10)
        
