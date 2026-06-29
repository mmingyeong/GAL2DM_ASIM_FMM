#!/bin/bash
#SBATCH -J fmm_pred_scaling
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_pred_scaling.%A_%a.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_pred_scaling.%A_%a.err
#SBATCH -p a10
#SBATCH --gres=gpu:A10:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0-24:00:00
#SBATCH --array=0-1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mmingyeong@kasi.re.kr

set -e -o pipefail

module purge
module load cuda/12.1.1

source ~/.bashrc
conda activate torch

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export HDF5_USE_FILE_LOCKING=FALSE
export CUDA_MODULE_LOADING=LAZY
ulimit -n 65535

# =========================================
# Paths
# =========================================
PROJECT_ROOT="/home/mingyeong/GAL2DM_ASIM_FMM"
YAML_PATH="${PROJECT_ROOT}/etc/asim_paths.yaml"

EXP_ID="260605_fmm_scaling_sweep"

cd "${PROJECT_ROOT}" || { echo "[FATAL] cd failed"; exit 2; }
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# =========================================
# Array configs
# =========================================
CONFIG_NAMES=("FMM-S" "FMM-M" "FMM-L")

UNET_BASE_CHANNELS_LIST=(8 16 32)
LATENT_IMG_CHANNELS_LIST=(32 64 128)
FMM_UNET_TIME_DIM_LIST=(64 128 256)

IDX=${SLURM_ARRAY_TASK_ID}

CONFIG_NAME=${CONFIG_NAMES[$IDX]}
UNET_BASE_CHANNELS=${UNET_BASE_CHANNELS_LIST[$IDX]}
LATENT_IMG_CHANNELS=${LATENT_IMG_CHANNELS_LIST[$IDX]}
FMM_UNET_TIME_DIM=${FMM_UNET_TIME_DIM_LIST[$IDX]}

# =========================================
# Checkpoint / output dirs
# =========================================
CKPT_PARENT_DIR="${PROJECT_ROOT}/results/fmm/scaling"

CKPT_DIR="$(find "${CKPT_PARENT_DIR}" -maxdepth 1 -type d -name "${EXP_ID}_${CONFIG_NAME}_*" | sort | tail -n 1)"

OUT_DIR="/home/mingyeong/GAL2DM_pred/fmm_scaling/${EXP_ID}/${CONFIG_NAME}"
RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${PROJECT_ROOT}/logs/predict/fmm_scaling/${EXP_ID}/${CONFIG_NAME}_${RUN_TS}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

# =========================================
# Config
# =========================================
BATCH_SIZE=1
SAMPLE_FRACTION=1.0
AMP_FLAG="--amp"
N_SAMPLING_STEPS=20

# =========================================
# Helper
# =========================================
find_checkpoint() {
  local dir="$1"
  local path=""
  path="$(ls -t "${dir}"/*best*.pt 2>/dev/null | head -n 1 || true)"
  if [ -z "$path" ]; then
    path="$(ls -t "${dir}"/*.pt 2>/dev/null | head -n 1 || true)"
  fi
  if [ -z "$path" ]; then
    path="$(ls -t "${dir}"/*best*.pth 2>/dev/null | head -n 1 || true)"
  fi
  if [ -z "$path" ]; then
    path="$(ls -t "${dir}"/*.pth 2>/dev/null | head -n 1 || true)"
  fi
  echo "$path"
}

# =========================================
# GPU info
# =========================================
echo "=== [PREDICT START] $(date) on $(hostname) ==="
echo "CONFIG_NAME         : ${CONFIG_NAME}"
echo "UNET_BASE_CHANNELS  : ${UNET_BASE_CHANNELS}"
echo "LATENT_IMG_CHANNELS : ${LATENT_IMG_CHANNELS}"
echo "FMM_UNET_TIME_DIM   : ${FMM_UNET_TIME_DIM}"
echo "CKPT_DIR            : ${CKPT_DIR}"
echo "OUT_DIR             : ${OUT_DIR}"
echo "LOG_DIR             : ${LOG_DIR}"

which python
python - <<'PY'
import torch
print("Torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

nvidia-smi || echo "nvidia-smi not available"

# =========================================
# Resolve checkpoint
# =========================================
if [ -z "${CKPT_DIR}" ]; then
  echo "[ERROR] No checkpoint directory found for ${CONFIG_NAME}"
  echo "[ERROR] Search pattern: ${CKPT_PARENT_DIR}/${EXP_ID}_${CONFIG_NAME}_*"
  exit 1
fi

if [ ! -d "${CKPT_DIR}" ]; then
  echo "[ERROR] CKPT_DIR not found: ${CKPT_DIR}"
  exit 1
fi

MODEL_PATH="$(find_checkpoint "${CKPT_DIR}")"

if [ -z "${MODEL_PATH}" ]; then
  echo "[ERROR] No checkpoint found in ${CKPT_DIR}"
  exit 1
fi

echo "[INFO] Using checkpoint: ${MODEL_PATH}"

RUN_LOG="${LOG_DIR}/predict_${CONFIG_NAME}.log"

# =========================================
# Run prediction
# =========================================
srun python -u "${PROJECT_ROOT}/src/predict.py" \
  --yaml_path "${YAML_PATH}" \
  --output_dir "${OUT_DIR}" \
  --model_path "${MODEL_PATH}" \
  --device cuda \
  --batch_size ${BATCH_SIZE} \
  --sample_fraction ${SAMPLE_FRACTION} \
  --input_case both \
  --keep_two_channels \
  --latent_img_channels ${LATENT_IMG_CHANNELS} \
  --unet_base_channels ${UNET_BASE_CHANNELS} \
  --unet_time_dim ${FMM_UNET_TIME_DIM} \
  --n_sampling_steps ${N_SAMPLING_STEPS} \
  ${AMP_FLAG} \
  2>&1 | tee -a "${RUN_LOG}"

STATUS=${PIPESTATUS[0]}

echo
echo "=== [PREDICT END] $(date) ==="

if [ "${STATUS}" -ne 0 ]; then
  echo "[ERROR] Prediction failed for ${CONFIG_NAME}"
  exit 1
fi

echo "[DONE] Prediction completed successfully for ${CONFIG_NAME}"
echo "[DONE] Output saved to: ${OUT_DIR}"

exit 0