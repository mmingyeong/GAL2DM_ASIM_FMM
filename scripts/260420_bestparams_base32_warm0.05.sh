#!/bin/bash
#SBATCH -J fmm_best
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/%x.%j.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/%x.%j.err
#SBATCH -p h100
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 0-48:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mmingyeong@kasi.re.kr

# ============================================
# Experiment: FMM final best params
# Script name : 260420_bestparams_fmm.sh
# Date        : 2026-04-20
#
# Final fixed settings
# - model: FMM (Flow Matching)
# - dtype=float32 + AMP
# - batch_size=4
# - grad_accum_steps=1
# - effective_batch=4
# - epochs=200
# - scheduler=cosine_warmup
# - max_lr=1e-4
# - warmup_ratio=0.05
# - min_lr_ratio=1e-2
# - patience=20
# - es_delta=0
# - input_case=both
# - keep_two_channels=True
# - target_field=rho
# - train_val_split=0.8
# - sample_fraction=1.0
# - use_augmentation=False
# - validate_keys=False
# - seed=42
#
# Stability
# - clip_grad=1.0
# - fail_on_nonfinite=True
#
# Sampling
# - n_sampling_steps=20
#
# Final architecture
# - latent_img_channels=128
# - fmm_unet_time_dim=192
# ============================================

set -e -o pipefail

# -------------------------------
# Environment
# -------------------------------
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

# -------------------------------
# Paths
# -------------------------------
PROJECT_ROOT="/home/mingyeong/GAL2DM_ASIM_FMM"
YAML_PATH="${PROJECT_ROOT}/etc/asim_paths.yaml"

# -------------------------------
# Run / experiment naming
# -------------------------------
EXP_ID="260420_bestparams_fmm"
RUN_ID="${EXP_ID}_${SLURM_JOB_ID}"

CKPT_DIR="${PROJECT_ROOT}/results/fmm/bestparams/warm0.05/${EXP_ID}"
LOG_RUN_DIR="${PROJECT_ROOT}/logs/fmm/bestparams/warm0.05/${EXP_ID}"

# -------------------------------
# Fixed training config
# -------------------------------
DTYPE="float32"
TARGET_FIELD="rho"

MAX_LR=1e-4
WARMUP_RATIO=0.05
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

# -------------------------------
# Stability / sampling
# -------------------------------
CLIP_GRAD=1.0
FAIL_ON_NONFINITE=True
N_SAMPLING_STEPS=20

# -------------------------------
# Final architecture
# -------------------------------
LATENT_IMG_CHANNELS=128
FMM_UNET_TIME_DIM=192

EXCLUDE_LIST="${PROJECT_ROOT}/filelists/exclude_bad_all.txt"

cd "$PROJECT_ROOT" || { echo "[FATAL] cd failed"; exit 2; }

echo "=== [JOB STARTED] $(date) ==="
echo "EXP_ID               : ${EXP_ID}"
echo "RUN_ID               : ${RUN_ID}"
echo "DTYPE                : ${DTYPE}"
echo "TARGET_FIELD         : ${TARGET_FIELD}"
echo "MAX_LR               : ${MAX_LR}"
echo "WARMUP_RATIO         : ${WARMUP_RATIO}"
echo "MIN_LR_RATIO         : ${MIN_LR_RATIO}"
echo "GRAD_ACCUM_STEPS     : ${GRAD_ACCUM_STEPS}"
echo "BATCH_SIZE           : ${BATCH_SIZE}"
echo "EFFECTIVE_BATCH      : $((BATCH_SIZE * GRAD_ACCUM_STEPS))"
echo "EPOCHS               : ${EPOCHS}"
echo "PATIENCE             : ${PATIENCE}"
echo "USE_AUGMENTATION     : ${USE_AUGMENTATION}"
echo "LATENT_IMG_CHANNELS  : ${LATENT_IMG_CHANNELS}"
echo "FMM_UNET_TIME_DIM    : ${FMM_UNET_TIME_DIM}"
echo "CLIP_GRAD            : ${CLIP_GRAD}"
echo "FAIL_ON_NONFINITE    : ${FAIL_ON_NONFINITE}"
echo "DEVICE               : cuda"
echo "AMP                  : ON"

python - <<'PY'
import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    x = torch.randn(2, 2, device="cuda", dtype=torch.float32)
    print("float32 test dtype:", x.dtype)
PY

# -------------------------------
# Prepare dirs
# -------------------------------
mkdir -p "${CKPT_DIR}" "${LOG_RUN_DIR}"
LOG_FILE="${LOG_RUN_DIR}/train.log"

cat > "${LOG_RUN_DIR}/run_config.txt" <<EOF
EXP_ID=${EXP_ID}
RUN_ID=${RUN_ID}
DTYPE=${DTYPE}
TARGET_FIELD=${TARGET_FIELD}
MAX_LR=${MAX_LR}
MIN_LR_RATIO=${MIN_LR_RATIO}
WARMUP_RATIO=${WARMUP_RATIO}
GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}
BATCH_SIZE=${BATCH_SIZE}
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
LATENT_IMG_CHANNELS=${LATENT_IMG_CHANNELS}
FMM_UNET_TIME_DIM=${FMM_UNET_TIME_DIM}
CLIP_GRAD=${CLIP_GRAD}
FAIL_ON_NONFINITE=${FAIL_ON_NONFINITE}
N_SAMPLING_STEPS=${N_SAMPLING_STEPS}
EOF

# -------------------------------
# Run training
# -------------------------------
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
  --latent_img_channels ${LATENT_IMG_CHANNELS} \
  --fmm_unet_time_dim ${FMM_UNET_TIME_DIM} \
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