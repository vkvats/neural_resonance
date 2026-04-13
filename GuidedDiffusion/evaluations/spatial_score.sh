experiment_file="./../config/experiments/eval_mnist.yaml"
NUM_GPUS=1
mpiexec -n $NUM_GPUS python3 spatial_score.py \
    --experiment_file=$experiment_file