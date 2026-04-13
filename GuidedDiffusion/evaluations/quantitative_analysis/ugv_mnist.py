import numpy as np
import sys, argparse
from activations import ActivationReader
from utils import *
from ugv import UGVEvaluator, compute_id_for_K_range


sys.path.insert(1, '/nfs/thundurus/data/md0/vkvats/DiffusionProcess/DiffusionModels/GuidedDiffusion/evaluations')
from mnistClassification.mnist_inception import MNISTInception

## model instance
default_model = MNISTInception()
default_model.eval()

######################### Config Loader ###################################
from yacs.config import CfgNode as CN

_C = CN()
## Four stage model
_C.Eval = CN(new_allowed=True)

def get_cfg_defaults():
  return _C.clone()


##########################################################################################################################
if __name__ == "__main__":
    experiment_file="./../../config/experiments/quantitative_mnist.yaml"
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_file", default=experiment_file, help="path to the experiment file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(args.experiment_file)
    cfg.freeze()
    print(f"Generated files at: {cfg.Eval.GeneratedDataBase}")

    ########################## Estimate Optimal K ###################

    # print(f"Generated files at: {cfg.Eval.GeneratedDataBase}")
    # # m1, m2, m3 = get_manifold_dict(), get_manifold_dict(), get_manifold_dict()

    # ## MNIST Test set: 
    # base_path = cfg.Eval.GeneratedDataBase
    # model_start, model_end = cfg.Eval.Checkpoints
    # activations = ActivationReader(cfg=cfg)
    
    # # ## Generation 0
    # arr0 = np.load(f"{cfg.Eval.GeneratedDataBase}/mnist0/{cfg.Eval.GeneratedDataFile}")
    # baseline_X, baseline_labels = arr0["arr_0"], arr0["arr_1"]
    # ## Extract features 
    # sp1, sp2, sp3 = activations.compute(eval_model=default_model, 
    #                                     inputs=baseline_X,
    #                                     activation_type=cfg.Eval.ActivationType)
    # sp1, sp2, sp3 = flatten_arr(sp1), flatten_arr(sp2), flatten_arr(sp3)

    #  # Sweep K and estimate intrinsic dims
    # KM_dict = {
    #     'sp1': None, 
    #     'sp2': None, 
    #     'sp3': None
    # }
    # for idx, X in enumerate([sp2,]): 
    #     Ks, Ms = compute_id_for_K_range(X, k_min=10, k_max=200)
    #     KM_dict[f"sp{2}"] = [Ks, Ms]
    #     np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", KM_dict)
    
    ############################### UGV Estimation ###############################

    ## MNIST Test set: 
    base_path = cfg.Eval.GeneratedDataBase
    model_start, model_end = cfg.Eval.Checkpoints
    activations = ActivationReader(cfg=cfg)
    
    ## Generation 0
    arr0 = np.load(f"{cfg.Eval.GeneratedDataBase}/mnist0/{cfg.Eval.GeneratedDataFile}")
    baseline_X, baseline_labels = arr0["arr_0"], arr0["arr_1"]
    ## Extract features 
    sp1, sp2, sp3 = activations.compute(eval_model=default_model, 
                                        inputs=baseline_X,
                                        activation_type=cfg.Eval.ActivationType)
    sp1, sp2, sp3 = flatten_arr(sp1), flatten_arr(sp2), flatten_arr(sp3)
    ## instance of  UGV evaluator
    evaluator1 = UGVEvaluator(sp1, baseline_labels, 
                              k_neighbors=cfg.Eval.Manifold.Kneighbors, 
                              top_k_classes=cfg.Eval.Manifold.topKclasses,
                              inter_method=cfg.Eval.Manifold.InterDistMethod,
                              sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)
    evaluator2 = UGVEvaluator(sp2, baseline_labels, 
                              k_neighbors=cfg.Eval.Manifold.Kneighbors, 
                              top_k_classes=cfg.Eval.Manifold.topKclasses,
                              inter_method=cfg.Eval.Manifold.InterDistMethod,
                              sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)
    evaluator3 = UGVEvaluator(sp3, baseline_labels, 
                              k_neighbors=cfg.Eval.Manifold.Kneighbors, 
                              top_k_classes=cfg.Eval.Manifold.topKclasses,
                              inter_method=cfg.Eval.Manifold.InterDistMethod,
                              sinkhorn_reg=cfg.Eval.Manifold.SinkhornReg)

    for gen in range(model_start, model_end+1): 
        print(f"Eestimating UGV for geneation: {gen}")
        gen_name = f"mnist{gen}"
        sample_path = f"{cfg.Eval.GeneratedDataBase}/{gen_name}/{cfg.Eval.GeneratedDataFile}"
        arr_ = np.load(sample_path)
        img_gen, label_gen = arr_["arr_0"], arr_["arr_1"] ## Conditional models
        # img_gen = arr_["arr_0"]## Unconditional models 
        # label_gen = baseline_labels ## Comment this for Conditional models
        ## Extract features
        sp1_gen, sp2_gen, sp3_gen = activations.compute(eval_model=default_model,
                                                        inputs=img_gen,
                                                        activation_type=cfg.Eval.ActivationType)
        sp1_gen, sp2_gen, sp3_gen = flatten_arr(sp1_gen), flatten_arr(sp2_gen), flatten_arr(sp3_gen)
        ## Estimate metric
        metrics1 = evaluator1.evaluate(X=sp1_gen, labels=label_gen)
        metrics2 = evaluator2.evaluate(X=sp2_gen, labels=label_gen)
        metrics3 = evaluator3.evaluate(X=sp3_gen, labels=label_gen)
        ## Print and Save
        print(f"Saving intermediate results ...")
        np.savez(f"{cfg.Eval.GeneratedDataBase}/{cfg.Eval.FileName}", metrics1,metrics2,metrics3)

