import numpy as np 
import torch 


def load_input_files(model_path, adjust_range=False): 
        images = np.load(model_path)
        try:
             images = np.array(images["arr_0"], dtype=np.float32)
        except KeyError: 
             images = np.array(images["images"], dtype=np.float32)
        if adjust_range: 
             images = (images+1.0)* 127.50
        return images

def load_inception_model(model, model_weights_path): 
    state_dict = torch.load(model_weights_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict['model'], strict=True)
    return model.eval()

def round_(values, digits=4):
    val = np.round(values, digits)
    return val

def stacked_list_to_array(list_): 
    arr_ = []
    for a in list_: 
        arr_.extend(a)
    arr_ = np.stack(arr_, axis=0)
    return arr_

def flatten_arr(arr): 
     arr = arr.reshape([arr.shape[0], -1])
     return arr

def get_manifold_dict():
    manifold_dict = {
        'intrinsic_dim': [],
        'intra_sigma':[],
        'inter_dist':[],
        'participation_ratio': [],
        'overall_pr': [],
        'UGV':[]
    }
    return manifold_dict

def add_metric2dict(m, metrics): 
    m['intrinsic_dim'].append(metrics['intrinsic_dim'])
    m['intra_sigma'].append(metrics['intra_sigma'])
    m['inter_dist'].append(metrics['inter_dist'])
    m['participation_ratio'].append(metrics['participation_ratio'])
    m['overall_pr'].append(metrics['overall_pr'])
    m['UGV'].append(metrics['UGV'])
    return m