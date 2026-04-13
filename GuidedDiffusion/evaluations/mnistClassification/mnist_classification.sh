#!/usr/bin/env bash
experiment_file="./../../config/experiments/mnist_classification.yaml"
NGPUS=2

torchrun --nproc-per-node=$NGPUS mnist_classification.py \
	--experiment_file=$experiment_file