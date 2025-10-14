#!/bin/sh
export WANDB_DISABLED=true
export LOGLEVEL=INFO
export HYDRA_FULL_ERROR=1
export TF_CPP_MIN_LOG_LEVEL=2
export WANDB__SERVICE_WAIT=120
export DATA_ROOT="/inspire/hdd/project/wuliqifa/chenxinyan-240108120066/lizeyu/catk/data/nuscenes_final"

MY_EXPERIMENT="local_val"
VAL_K=48
MY_TASK_NAME=$MY_EXPERIMENT-K$VAL_K"-debug"

# conda activate catk1
# local_val runs on single GPU
python \
  -m src.run \
  experiment=$MY_EXPERIMENT \
  trainer=default \
  model.model_config.validation_rollout_sampling.num_k=$VAL_K \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  trainer.strategy=auto \
  paths.cache_root=$DATA_ROOT \
  task_name=$MY_TASK_NAME

echo "bash local_val.sh done!"