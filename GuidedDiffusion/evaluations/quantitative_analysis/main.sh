experiment_file="./../../config/experiments/quantitative_mnist.yaml"
NUM_GPUS=1
mpiexec -n $NUM_GPUS python3 main.py \
    --experiment_file=$experiment_file