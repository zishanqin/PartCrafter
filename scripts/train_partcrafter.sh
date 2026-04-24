NUM_MACHINES=1
NUM_LOCAL_GPUS=4
MACHINE_RANK=0

export WANDB_API_KEY="62c0d19a956e1177da9bed902ce32c0a3ac24a15" # Modify this if you use wandb

accelerate launch \
    --num_machines $NUM_MACHINES \
    --num_processes $(( $NUM_MACHINES * $NUM_LOCAL_GPUS )) \
    --machine_rank $MACHINE_RANK \
    src/train_partcrafter.py \
        --pin_memory \
        --allow_tf32 \
    --from_scratch \ # Train from scratch
$@

# python src/train_partcrafter.py
    # --num_machines $NUM_MACHINES \
    # --num_processes $(( $NUM_MACHINES * $NUM_LOCAL_GPUS )) \
    # --machine_rank $MACHINE_RANK \
    # src/train_partcrafter.py \
    #     --pin_memory \
    #     --allow_tf32 \
# $@
