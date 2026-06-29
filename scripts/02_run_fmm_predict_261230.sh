#!/bin/bash
#SBATCH -J fmm_predict
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/slurm/%x.%j.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/slurm/%x.%j.err
#SBATCH -p h100
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH -t 0-03:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mmingyeong@kasi.re.kr

# -------- Environment --------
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

# -------- Paths (single source of truth) --------
PROJECT_ROOT="/home/mingyeong/GAL2DM_ASIM_FMM"
YAML_PATH="${PROJECT_ROOT}/etc/asim_paths.yaml"
SLURM_DIR="${PROJECT_ROOT}/logs/slurm"

RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${PROJECT_ROOT}/logs/${RUN_ID}"
OUT_DIR_BASE="${PROJECT_ROOT}/results/fmm_predictions/${RUN_ID}"

mkdir -p "${SLURM_DIR}" "${LOG_DIR}" "${OUT_DIR_BASE}"
export GAL2DM_LOGDIR="${LOG_DIR}"

cd "${PROJECT_ROOT}"

# -------- System info --------
echo "=== [PREDICT START] $(date) on $(hostname) ==="
echo "[INFO] PROJECT_ROOT: ${PROJECT_ROOT}"
echo "[INFO] YAML_PATH    : ${YAML_PATH}"
which python || true

python - <<'PY'
import torch, os, platform
print("Python:", platform.python_version())
print("Torch:", torch.__version__)
print("CUDA (Torch):", getattr(torch.version, "cuda", None))
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Count:", torch.cuda.device_count())
    print("GPU Name[0]:", torch.cuda.get_device_name(0))
print("GAL2DM_LOGDIR:", os.environ.get("GAL2DM_LOGDIR"))
PY

nvidia-smi || echo "nvidia-smi not available"

python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.stderr.write("[FATAL] CUDA not available.\n")
    sys.exit(2)
PY

# -------- Fixed checkpoint (Optuna FMM) --------
MODEL_PATH="/home/mingyeong/GAL2DM_ASIM_FMM/results/optuna_fmm/icase-both_fmm_tgt-rho_bs6_acc4_eff24_cosine_warmup_wu0.024_minr8.04e-02_maxlr2.01e-03_s42_smp10_lat64_best.pt"

if [ ! -f "${MODEL_PATH}" ]; then
  echo "[ERROR] MODEL_PATH not found: ${MODEL_PATH}"
  exit 1
fi

CKPT_TAG="$(basename "${MODEL_PATH}" .pt)"
PRED_OUT_DIR="${OUT_DIR_BASE}/${CKPT_TAG}"
mkdir -p "${PRED_OUT_DIR}"

echo "[INFO] Using checkpoint: ${MODEL_PATH}"
echo "[INFO] Output dir      : ${PRED_OUT_DIR}"

# -------- Inference configuration --------
BATCH_SIZE="${BATCH_SIZE:-1}"
SAMPLE_FRACTION="${SAMPLE_FRACTION:-1.0}"

# Flow Matching options
LATENT_CH="${LATENT_CH:-64}"
N_SAMPLING_STEPS="${N_SAMPLING_STEPS:-20}"

# Conditioning channel setup (A-SIM: ngal+vpec = 2ch)
EXTRA_INPUT_FLAGS="--input_case both --keep_two_channels"

# AMP (optional)
AMP_FLAG=""
if [ "${AMP:-1}" -eq 1 ]; then
  AMP_FLAG="--amp"
fi

MODEL_NAME="fmm"
CONSOLE_LOG="${LOG_DIR}/${MODEL_NAME}_predict.log"
touch "${CONSOLE_LOG}"

# -------- Run prediction --------
srun --ntasks=1 python -u -m src.predict \
  --yaml_path "${YAML_PATH}" \
  --output_dir "${PRED_OUT_DIR}" \
  --model_path "${MODEL_PATH}" \
  --device "cuda" \
  --batch_size "${BATCH_SIZE}" \
  --sample_fraction "${SAMPLE_FRACTION}" \
  --latent_img_channels "${LATENT_CH}" \
  --n_sampling_steps "${N_SAMPLING_STEPS}" \
  ${AMP_FLAG} \
  ${EXTRA_INPUT_FLAGS} \
  2>&1 | tee -a "${CONSOLE_LOG}"

EXIT_CODE=${PIPESTATUS[0]}
echo "=== [PREDICT END] $(date) (exit=${EXIT_CODE}) ==="
exit ${EXIT_CODE}
