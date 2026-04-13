import numpy as np
import sys, argparse
from activations import ActivationReader
from utils import *
from ugv import UGVEvaluator, compute_id_for_K_range
from kldiv import kl_divergence, kl_divergence_gap, kl_divergence_tamed


######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()

#################################### Audio Feature Extraction ######################
import os
import torch
import torchaudio


# Device and model setup
device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
bundle = torchaudio.pipelines.WAV2VEC2_BASE
model = bundle.get_model().to(device)
model.eval()
sample_rate = bundle.sample_rate  # e.g., 16000 Hz

def extract_generation_features_torchaudio(
    input_dir: str,
    iteration: int,
    window_length_sec: float = 10.0,
    hop_length_sec: float = 5.0
):
    """
    For a given iteration, load 'iter_{iteration}.wav' from each class_* directory,
    segment each audio into overlapping windows, extract Wav2Vec2 embeddings for
    each window, mean-pool over time, and return features with class labels.

    Args:
        input_dir: Path containing class_1..class_10 subdirs.
        iteration: Iteration number to load.
        window_length_sec: Window length in seconds.
        hop_length_sec: Hop length in seconds.

    Returns:
        features: np.ndarray of shape (total_segments, hidden_dim)
        labels:   np.ndarray of shape (total_segments,)
    """
    all_features = []
    all_labels = []

    win_size = int(window_length_sec * sample_rate)
    hop_size = int(hop_length_sec * sample_rate)

    for class_idx in range(1, 11):
        # wav_path = os.path.join(input_dir, f"class_{class_idx}", f"iter_{iteration}.wav") ## for WAP
        wav_path = os.path.join(input_dir, f"segment_{iteration:02d}.wav") ## For Lucier's original audio
        waveform, sr = torchaudio.load(wav_path)
        # Mono
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        # Resample if needed
        if sr != sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
        waveform = waveform.to(device)  # shape (1, T)
        num_samples = waveform.size(1)

        # Generate segment start indices, including last window
        starts = list(range(0, max(1, num_samples - win_size) + 1, hop_size))
        if starts[-1] != max(0, num_samples - win_size):
            starts.append(max(0, num_samples - win_size))

        # Extract features per segment
        for start in starts:
            segment = waveform[:, start:start + win_size]
            with torch.inference_mode():
                emissions, _ = model(segment)  # (1, seg_len, hidden_dim)
            vec = emissions.mean(dim=1).squeeze(0).cpu().numpy()  # (hidden_dim,)
            all_features.append(vec)
            all_labels.append(class_idx)

    features = np.stack(all_features, axis=0)
    labels = np.array(all_labels, dtype=int)
    return features, labels



##########################################################################################################################
if __name__ == "__main__":
    # window_len_sec, window_len_sec = 20.0, 20.0
    ######################### Estimate Optimal K ###################
    # ## MNIST Test set: 
    # base_path = "/nfs/thundurus/data/md0/NR/lucierSegments/IRWAP"

    # # Example usage:
    # feats, lbls = extract_generation_features_torchaudio(input_dir=base_path,
    #                                                         iteration=1,
    #                                                         window_length_sec= window_len_sec,
    #                                                         hop_length_sec= window_len_sec)

    # #  # Sweep K and estimate intrinsic dims
    # KM_dict = {
    #     'feats': None, 
    # }
    # for idx, X in enumerate([feats,]): 
    #     Ks, Ms = compute_id_for_K_range(X, k_min=10, k_max=100)
    #     KM_dict["feats"] = [Ks, Ms]
    #     np.savez(f"/nfs/thundurus/data/md0/NR/lucierSegments/optimal_KM0_WAP", KM_dict)
    
    ############################### UGV Estimation ###############################

    base_path = "/nfs/thundurus/data/md0/NR/lucierSegments/mixed"
    model_start, model_end = 1, 32
    window_len_sec, window_len_sec = 10.0, 10.0
    
    ## Generation 0
    feats0, lbls0 = extract_generation_features_torchaudio(input_dir=base_path,
                                                            iteration=0,
                                                            window_length_sec= window_len_sec,
                                                            hop_length_sec= window_len_sec)
    feats0= flatten_arr(feats0)
    ## instance of  UGV evaluator
    evaluator1 = UGVEvaluator(feats0, lbls0, 
                              k_neighbors=5, ## NOTE: Change as per Optimal value of K
                              top_k_classes=1,
                              inter_method='euclidean',
                              sinkhorn_reg=0.05)


    for gen in range(model_start, model_end+1): 
        print(f"Eestimating UGV for geneation: {gen}")
        ## Extract features
        feats, lbls = extract_generation_features_torchaudio(input_dir=base_path,
                                                            iteration=gen,
                                                            window_length_sec= window_len_sec,
                                                            hop_length_sec= window_len_sec)
        ## Estimate metric
        metrics1 = evaluator1.evaluate(X=feats, labels=lbls)
        ## Print and Save
        print(f"Saving intermediate results ...")
        np.savez(f"{base_path}/manifoldX_k5_1to32", metrics1)

    ############################### KL-Div ###############################

    # base_path = "/nfs/thundurus/data/md0/NR/lucierSegments/IRWAP"
    # model_start, model_end = 1, 50
    # window_len_sec, window_len_sec = 20.0, 20.0
    
    # all_kldivs = []
    # ## Generation 0
    # feats0, lbls0 = extract_generation_features_torchaudio(input_dir=base_path,
    #                                                         iteration=0,
    #                                                         window_length_sec= window_len_sec,
    #                                                         hop_length_sec= window_len_sec)
    # feats_ref= flatten_arr(feats0)

    # for gen in range(model_start, model_end+1): 
    #     print(f"Eestimating KL-Divergence for Generation: {gen}")
    #     ## Extract features
    #     feats, lbls = extract_generation_features_torchaudio(input_dir=base_path,
    #                                                         iteration=gen,
    #                                                         window_length_sec= window_len_sec,
    #                                                         hop_length_sec= window_len_sec)
    #     feats_gen = flatten_arr(feats)
    #     ## Estimate metric
    #     kl_div1 = float(kl_divergence(input_=feats_gen, target_=feats_ref))
    #     all_kldivs.append(kl_div1)
    #     ## Print and Save
    #     print(f"Saving intermediate results ...")
    #     np.save(f"{base_path}/overallkldivs_1to50", all_kldivs)

