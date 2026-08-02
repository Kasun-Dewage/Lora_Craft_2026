#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=120G
#SBATCH --time=72:00:00
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --partition=normal
#SBATCH --output=llama3_cs170k_r32_250_250_lr3e4.out
#SBATCH --job-name=cs170k_lr3e4
date
echo "Slurm nodes: $SLURM_JOB_NODELIST"
NUM_GPUS=$(echo $GPU_DEVICE_ORDINAL | tr ',' '\n' | wc -l)
echo "You were assigned $NUM_GPUS gpu(s)"
module load cuda/cuda-12.1
module list
nvidia-smi
echo
# Set this to a location with enough space for model weights on your cluster
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_CACHE=${HF_HOME}/hub
mkdir -p ${HF_HUB_CACHE}
# ======================================================================
# Hyperparameters
# ======================================================================
MODEL=meta-llama/Meta-Llama-3-8B
# Data paths — run download_commonsense_data.sh once first.
DATA_ROOT=./data
TRAIN_JSON=${DATA_ROOT}/ft-training_set/commonsense_170k.json
EVAL_ROOT=${DATA_ROOT}/dataset
# Tucker-LoRA
RANKS=32,250,250
ALPHA=1.0
DROPOUT=0.005
# Optimization (LLM-Adapters defaults: lr=3e-4, ep=3, cutoff=256, bs=16)
LR=3e-4
EPOCHS=3
SEED=25
WARMUP=0.06
WDECAY=0.0
CUTOFF=256
TRAIN_BS=4
EVAL_BS=8
GRAD_ACCUM=4         # effective batch = 16, matches LLM-Adapters
# Generative eval
EVAL_NUM_BEAMS=4
MAX_NEW_TOKENS=32
# Optional memory knob
GRAD_CKPT="--gradient_checkpointing"   # set to "" to disable
# Optional debug cap
MAX_TRAIN=""    # e.g. MAX_TRAIN="--max_train_examples 5000"
# Eval tasks (LLM-Adapters folder names)
EVAL_TASKS=boolq,piqa,social_i_qa,hellaswag,winogrande,ARC-Challenge,ARC-Easy,openbookqa
OUTDIR=./output/llama3_cs170k_r${RANKS//,/_}_lr${LR}_d${DROPOUT}_ep${EPOCHS}_s${SEED}
echo "========================================================"
echo "Tucker-LoRA Commonsense-170K (causal-LM) | Seed: ${SEED}"
echo "Ranks: ${RANKS} | LR: ${LR} | Dropout: ${DROPOUT} | Epochs: ${EPOCHS}"
echo "Cutoff: ${CUTOFF} | Eff BS: $(( TRAIN_BS * GRAD_ACCUM ))"
echo "Train:  ${TRAIN_JSON}"
echo "Eval:   ${EVAL_ROOT}"
echo "Output: ${OUTDIR}"
echo "========================================================"
time python src/tucker_lora_commonsense_170k.py \
    --model_name_or_path ${MODEL} \
    --train_data ${TRAIN_JSON} \
    --eval_data_root ${EVAL_ROOT} \
    --eval_tasks ${EVAL_TASKS} \
    --tucker_ranks ${RANKS} \
    --lora_dropout ${DROPOUT} \
    --lora_alpha ${ALPHA} \
    --learning_rate ${LR} \
    --num_train_epochs ${EPOCHS} \
    --per_device_train_batch_size ${TRAIN_BS} \
    --per_device_eval_batch_size ${EVAL_BS} \
    --gradient_accumulation_steps ${GRAD_ACCUM} \
    --cutoff_len ${CUTOFF} \
    --warmup_ratio ${WARMUP} \
    --weight_decay ${WDECAY} \
    --output_dir ${OUTDIR} \
    --seed ${SEED} \
    --eval_num_beams ${EVAL_NUM_BEAMS} \
    --max_new_tokens ${MAX_NEW_TOKENS} \
    --bf16 \
    ${GRAD_CKPT} \
    ${MAX_TRAIN} \
    2>&1 | tee llama3_cs170k_r${RANKS//,/_}_lr${LR}_d${DROPOUT}_s${SEED}_training.log
echo "COMPLETED at $(date)"
echo "Best checkpoint: ${OUTDIR}/best_checkpoint/adaptation_weights.pt"
echo "Results JSON:    ${OUTDIR}/results.json"