#!/bin/bash
#SBATCH -J fmm_scaling
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_scaling.%A_%a.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_scaling.%A_%a.err
#SBATCH -p h100
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 0-48:00:00
#SBATCH --array=0-2
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mmingyeong@kasi.re.kr

# ============================================
# Experiment: FMM scaling sweep
# Script name : 260605_fmm_scaling_sweep.sh
# Date        : 2026-06-05
#
# FMM-S
# - unet_base_channels = 8
# - latent_img_channels = 32
# - unet_time_dim = 64
#
# FMM-M
# - unet_base_channels = 16
# - latent_img_channels = 64
# - unet_time_dim = 128
#
# FMM-L
# - unet_base_channels = 32
# - latent_img_channels = 128
# - unet_time_dim = 256
# ============================================

set -e -o pipefail

module purge
module load cuda/12.1.1

source ~/.bashrc
conda activate torch

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export CUDA_MODULE_LOADING=LAZY
export HDF5_USE_FILE_LOCKING=FALSE
ulimit -n 65535

PROJECT_ROOT="/home/mingyeong/GAL2DM_ASIM_FMM"
YAML_PATH="${PROJECT_ROOT}/etc/asim_paths.yaml"
EXCLUDE_LIST="${PROJECT_ROOT}/filelists/exclude_bad_all.txt"

cd "$PROJECT_ROOT" || { echo "[FATAL] cd failed"; exit 2; }

# -------------------------------
# Array configs
# -------------------------------
CONFIG_NAMES=("FMM-S" "FMM-M" "FMM-L")

UNET_BASE_CHANNELS_LIST=(8 16 32)
LATENT_IMG_CHANNELS_LIST=(32 64 128)
FMM_UNET_TIME_DIM_LIST=(64 128 256)

IDX=${SLURM_ARRAY_TASK_ID}

CONFIG_NAME=${CONFIG_NAMES[$IDX]}
UNET_BASE_CHANNELS=${UNET_BASE_CHANNELS_LIST[$IDX]}
LATENT_IMG_CHANNELS=${LATENT_IMG_CHANNELS_LIST[$IDX]}
FMM_UNET_TIME_DIM=${FMM_UNET_TIME_DIM_LIST[$IDX]}

# -------------------------------
# Experiment naming
# -------------------------------
EXP_ID="260605_fmm_scaling_sweep"
RUN_ID="${EXP_ID}_${CONFIG_NAME}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"

CKPT_DIR="${PROJECT_ROOT}/results/fmm/scaling/${RUN_ID}"
LOG_RUN_DIR="${PROJECT_ROOT}/logs/fmm/scaling/${RUN_ID}"

mkdir -p "${CKPT_DIR}" "${LOG_RUN_DIR}"
LOG_FILE="${LOG_RUN_DIR}/train.log"

# -------------------------------
# Shared training config
# -------------------------------
DTYPE="float32"
TARGET_FIELD="rho"

MAX_LR=1e-4
WARMUP_RATIO=0.03
MIN_LR_RATIO=1e-2

BATCH_SIZE=4
GRAD_ACCUM_STEPS=1
EPOCHS=200
TRAIN_VAL_SPLIT=0.8
SAMPLE_FRACTION=1.0

PATIENCE=20
ES_DELTA=0
SEED=42

NUM_WORKERS=4
PIN_MEMORY=True

INPUT_CASE="both"
USE_AUGMENTATION=False
VALIDATE_KEYS=False

CLIP_GRAD=1.0
FAIL_ON_NONFINITE=True
N_SAMPLING_STEPS=20

echo "=== [JOB STARTED] $(date) ==="
echo "CONFIG_NAME         : ${CONFIG_NAME}"
echo "RUN_ID              : ${RUN_ID}"
echo "CKPT_DIR            : ${CKPT_DIR}"
echo "LOG_RUN_DIR         : ${LOG_RUN_DIR}"
echo "UNET_BASE_CHANNELS  : ${UNET_BASE_CHANNELS}"
echo "LATENT_IMG_CHANNELS : ${LATENT_IMG_CHANNELS}"
echo "FMM_UNET_TIME_DIM   : ${FMM_UNET_TIME_DIM}"
echo "BATCH_SIZE          : ${BATCH_SIZE}"
echo "GRAD_ACCUM_STEPS    : ${GRAD_ACCUM_STEPS}"
echo "EFFECTIVE_BATCH     : $((BATCH_SIZE * GRAD_ACCUM_STEPS))"
echo "MAX_LR              : ${MAX_LR}"
echo "N_SAMPLING_STEPS    : ${N_SAMPLING_STEPS}"

cat > "${LOG_RUN_DIR}/run_config.txt" <<EOF
CONFIG_NAME=${CONFIG_NAME}
EXP_ID=${EXP_ID}
RUN_ID=${RUN_ID}
DTYPE=${DTYPE}
TARGET_FIELD=${TARGET_FIELD}
MAX_LR=${MAX_LR}
MIN_LR_RATIO=${MIN_LR_RATIO}
WARMUP_RATIO=${WARMUP_RATIO}
BATCH_SIZE=${BATCH_SIZE}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}
EFFECTIVE_BATCH=$((BATCH_SIZE * GRAD_ACCUM_STEPS))
EPOCHS=${EPOCHS}
TRAIN_VAL_SPLIT=${TRAIN_VAL_SPLIT}
SAMPLE_FRACTION=${SAMPLE_FRACTION}
PATIENCE=${PATIENCE}
ES_DELTA=${ES_DELTA}
SEED=${SEED}
NUM_WORKERS=${NUM_WORKERS}
PIN_MEMORY=${PIN_MEMORY}
INPUT_CASE=${INPUT_CASE}
KEEP_TWO_CHANNELS=True
USE_AUGMENTATION=${USE_AUGMENTATION}
VALIDATE_KEYS=${VALIDATE_KEYS}
AMP=True
SCHEDULER_TYPE=cosine_warmup
UNET_BASE_CHANNELS=${UNET_BASE_CHANNELS}
LATENT_IMG_CHANNELS=${LATENT_IMG_CHANNELS}
FMM_UNET_TIME_DIM=${FMM_UNET_TIME_DIM}
CLIP_GRAD=${CLIP_GRAD}
FAIL_ON_NONFINITE=${FAIL_ON_NONFINITE}
N_SAMPLING_STEPS=${N_SAMPLING_STEPS}
REVERSE=False
EOF

python - <<'PY'
import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

srun python -u -m src.train \
  --yaml_path "${YAML_PATH}" \
  --target_field ${TARGET_FIELD} \
  --train_val_split ${TRAIN_VAL_SPLIT} \
  --sample_fraction ${SAMPLE_FRACTION} \
  --batch_size ${BATCH_SIZE} \
  --num_workers ${NUM_WORKERS} \
  --pin_memory ${PIN_MEMORY} \
  --epochs ${EPOCHS} \
  --scheduler_type cosine_warmup \
  --max_lr ${MAX_LR} \
  --warmup_ratio ${WARMUP_RATIO} \
  --min_lr_ratio ${MIN_LR_RATIO} \
  --patience ${PATIENCE} \
  --es_delta ${ES_DELTA} \
  --grad_accum_steps ${GRAD_ACCUM_STEPS} \
  --input_case ${INPUT_CASE} \
  --keep_two_channels \
  --unet_base_channels ${UNET_BASE_CHANNELS} \
  --latent_img_channels ${LATENT_IMG_CHANNELS} \
  --unet_time_dim ${FMM_UNET_TIME_DIM} \
  --n_sampling_steps ${N_SAMPLING_STEPS} \
  --clip_grad ${CLIP_GRAD} \
  --fail_on_nonfinite ${FAIL_ON_NONFINITE} \
  --ckpt_dir "${CKPT_DIR}" \
  --seed ${SEED} \
  --device cuda \
  --amp \
  --validate_keys ${VALIDATE_KEYS} \
  --exclude_list "${EXCLUDE_LIST}" \
  2>&1 | tee -a "${LOG_FILE}"

echo "=== [JOB FINISHED] $(date) ==="