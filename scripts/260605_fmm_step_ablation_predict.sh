#!/bin/bash
#SBATCH -J fmm_step_ablation
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_step_ablation.%A_%a.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/fmm_step_ablation.%A_%a.err
#SBATCH -p a100
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 0-24:00:00
#SBATCH --array=0-2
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

CKPT_DIR="${PROJECT_ROOT}/results/fmm/bestparams/260520_bestparams_fmm"
EXP_NAME="$(basename "${CKPT_DIR}")"

BASE_OUT_DIR="/home/mingyeong/GAL2DM_pred/fmm_step_ablation/${EXP_NAME}"
RUN_TS="${SLURM_ARRAY_JOB_ID}"
LOG_DIR="${PROJECT_ROOT}/logs/predict/fmm_step_ablation/${RUN_TS}"

mkdir -p "${LOG_DIR}" "${BASE_OUT_DIR}"

cd "${PROJECT_ROOT}" || { echo "[FATAL] cd failed"; exit 2; }
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# =========================================
# Config
# =========================================
BATCH_SIZE=1
SAMPLE_FRACTION=1.0
AMP_FLAG="--amp"

SAMPLING_STEPS_LIST=(5 10 30)

N_STEPS="${SAMPLING_STEPS_LIST[$SLURM_ARRAY_TASK_ID]}"

if [ -z "${N_STEPS}" ]; then
  echo "[ERROR] Invalid SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
  exit 1
fi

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
echo "=== [FMM STEP ABLATION START] $(date) on $(hostname) ==="
echo "[INFO] SLURM_ARRAY_JOB_ID  : ${SLURM_ARRAY_JOB_ID}"
echo "[INFO] SLURM_ARRAY_TASK_ID : ${SLURM_ARRAY_TASK_ID}"
echo "[INFO] n_sampling_steps    : ${N_STEPS}"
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
echo
echo "==========================================="
echo "[INFO] CKPT_DIR     : ${CKPT_DIR}"
echo "[INFO] EXP_NAME     : ${EXP_NAME}"
echo "[INFO] BASE_OUT_DIR : ${BASE_OUT_DIR}"
echo "[INFO] LOG_DIR      : ${LOG_DIR}"
echo "==========================================="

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

# =========================================
# Run one ablation condition per array task
# =========================================
OUT_DIR="${BASE_OUT_DIR}/steps${N_STEPS}"
RUN_LOG="${LOG_DIR}/fmm_predict_${EXP_NAME}_steps${N_STEPS}.log"

mkdir -p "${OUT_DIR}"

echo
echo "==========================================="
echo "[RUN] n_sampling_steps = ${N_STEPS}"
echo "[RUN] OUT_DIR          = ${OUT_DIR}"
echo "[RUN] RUN_LOG          = ${RUN_LOG}"
echo "==========================================="

srun python -u "${PROJECT_ROOT}/src/predict.py" \
  --yaml_path "${YAML_PATH}" \
  --output_dir "${OUT_DIR}" \
  --model_path "${MODEL_PATH}" \
  --device cuda \
  --batch_size ${BATCH_SIZE} \
  --sample_fraction ${SAMPLE_FRACTION} \
  --input_case both \
  --keep_two_channels \
  --latent_img_channels 128 \
  --unet_base_channels 40 \
  --unet_time_dim 192 \
  --n_sampling_steps ${N_STEPS} \
  ${AMP_FLAG} \
  2>&1 | tee -a "${RUN_LOG}"

STATUS=${PIPESTATUS[0]}

if [ "${STATUS}" -ne 0 ]; then
  echo "[ERROR] Prediction failed at n_sampling_steps=${N_STEPS}"
  exit 1
fi

echo
echo "=== [FMM STEP ABLATION END] $(date) ==="
echo "[DONE] n_sampling_steps=${N_STEPS}"
echo "[DONE] Output saved to: ${OUT_DIR}"

exit 0