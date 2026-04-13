experiment_file="./../config/experiments/eval_mnist.yaml"
NUM_GPUS=1
mpiexec -n $NUM_GPUS python3 evaluator.py \
    --experiment_file=$experiment_file