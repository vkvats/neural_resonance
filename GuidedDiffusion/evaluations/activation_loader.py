import numpy as np
import torch
from tqdm.auto import tqdm

mnist_orig_train = "/nfs/thundurus/data/md0/datasets/mnist_orig.npz"

class ActivationReader:
    def __init__(self, cfg): 
        self.batch_size=cfg.Eval.BatchSize
        self.model=None

    def compute_class_probabilities(self, batches):
        preds = []
        total_examples = len(batches)
        prev_bidx=0
        for bidx in tqdm(range(self.batch_size, total_examples+1, self.batch_size)):
            batch = batches[prev_bidx:bidx,:,:,:]
            batch = torch.from_numpy(batch.astype(np.float32))
            batch = batch.permute(0,3,1,2)
            ## extract features
            pred = self.model(batch, softmax=True, eval_=False)
            pred = pred.detach().numpy()
            preds.append(pred.reshape([pred.shape[0], -1]))
            prev_bidx = bidx
        return np.concatenate(preds, axis=0)
    
    def _torch_to_numpy(self, acts):
        if len(acts) == 4:  
            return acts.permute(0,2,3,1).detach().numpy()
        else: 
            return acts.detach().numpy()
    
    def compute_spatial_activations(self, batches):
        spatial1, spatial2, spatial3 = [],[],[]
        total_examples = len(batches)
        prev_bidx=0
        for bidx in tqdm(range(self.batch_size, total_examples+1, self.batch_size)):
            batch = batches[prev_bidx:bidx,:,:,:]
            batch = torch.from_numpy(batch.astype(np.float32))
            batch = batch.permute(0,3,1,2)
            ## extract features
            x_pool1, x_pool2, x3 = self.model(batch, softmax=False, eval_=True)
            x_pool1 = self._torch_to_numpy(x_pool1)
            x_pool2 = self._torch_to_numpy(x_pool2)
            x3 = self._torch_to_numpy(x3)
            spatial1.append(x_pool1.reshape([x_pool1.shape[0], -1]))
            spatial2.append(x_pool2.reshape([x_pool2.shape[0], -1]))
            spatial3.append(x3.reshape([x3.shape[0], -1]))
            prev_bidx = bidx
        return (
            np.concatenate(spatial1, axis=0),
            np.concatenate(spatial2, axis=0),
            np.concatenate(spatial3, axis=0)
            )

    def compute(self, eval_model, inputs, activation_type="prob"):
        ## Load MNIST model 
        self.model = eval_model
        ## Normalize between 0 and 1. 
        inputs = inputs / inputs.max()
        
        ## Computer activations
        if activation_type=="prob":
            print("Computing probabilities . . .") 
            probabilities = self.compute_class_probabilities(inputs) 
            return probabilities
        elif activation_type=="spatial": 
            print("Computing spatial activations . . .")
            sp1, sp2, sp3 = self.compute_spatial_activations(inputs) 
            return sp1,sp2,sp3
        else: 
            raise NotImplementedError("model not implemented!")