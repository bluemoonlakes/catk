#!/bin/sh
export LOGLEVEL=INFO
export HYDRA_FULL_ERROR=1
export TF_CPP_MIN_LOG_LEVEL=2

DATA_SPLIT=validation # training, validation, testing
conda init
conda activate catk1

python \
  -m src.data_preprocess \
  --split $DATA_SPLIT \
  --num_workers 4 \
  --input_dir /data0/datasets/waymo_open_dataset_motion_v_1_3_0/scenario \
  --output_dir /data1/lqf/MMSim++/catk/data