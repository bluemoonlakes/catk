# #!/bin/sh
# export LOGLEVEL=INFO
# export HYDRA_FULL_ERROR=1
# export TF_CPP_MIN_LOG_LEVEL=2
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# MY_EXPERIMENT="pre_bc"
# MY_TASK_NAME=$MY_EXPERIMENT"-debug"

# # 设置分布式训练环境变量
# export MASTER_ADDR=localhost
# export MASTER_PORT=29500
# export NUM_NODES=1

# # 使用torchrun启动分布式训练
# torchrun \
#    --nproc_per_node=8 \
#    --nnodes=$NUM_NODES \
#    --rdzv_id=$RANDOM \
#    --rdzv_backend=c10d \
#    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
#    -m src.run \
#    logger.wandb.offline=True \
#    experiment=$MY_EXPERIMENT \
#    trainer=ddp \
#    task_name=$MY_TASK_NAME

# echo "bash train.sh done!"
#!/bin/sh
export LOGLEVEL=INFO
export HYDRA_FULL_ERROR=1
export TF_CPP_MIN_LOG_LEVEL=2
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MY_EXPERIMENT="pre_bc"
MY_TASK_NAME=$MY_EXPERIMENT"-debug"
export MASTER_ADDR=localhost 
export MASTER_PORT=29500 
export NUM_NODES=1
# conda init
# conda activate catk1
# torchrun \ 
#    --nproc_per_node=8 \ 
#    --nnodes=$NUM_NODES \ 
#    --rdzv_id=$RANDOM \ 
#    --rdzv_backend=c10d \ 
#    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \ 
#    -m src.run \ 
#    logger.wandb.offline=True \ 
#    experiment=$MY_EXPERIMENT \ 
#    task_name=$MY_TASK_NAME
# torchrun \
#   --standalone \
#   --nproc_per_node=8 \
#   -m src.run \
#   logger.wandb.offline=True \
#   experiment=$MY_EXPERIMENT \
#   task_name=$MY_TASK_NAME

# ! below is for training with ddp
torchrun \
  --rdzv_id 0 \
  --rdzv_backend c10d \
  --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
  --nnodes $NUM_NODES \
  --nproc_per_node gpu \
  -m src.run \
  logger.wandb.offline=True \
  experiment=$MY_EXPERIMENT \
  trainer=ddp \
  task_name=$MY_TASK_NAME

echo "bash train.sh done!"