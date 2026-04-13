import numpy as np 
import torch 


def load_input_files(model_path, adjust_range=False): 
        images = np.load(model_path)
        images = np.array(images["arr_0"], dtype=np.float32)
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