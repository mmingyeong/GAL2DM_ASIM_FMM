#!/bin/bash
#SBATCH -J fmm_test_h100_bf16_ep30
#SBATCH -o /home/mingyeong/GAL2DM_ASIM_FMM/logs/slurm/%x.%j.out
#SBATCH -e /home/mingyeong/GAL2DM_ASIM_FMM/logs/slurm/%x.%j.err
#SBATCH -p h100
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 0-2:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mmingyeong@kasi.re.kr

module purge
# PyTorch 2.4.1 (cu124) 버전에 맞춰 12.4 로드 시도 (없을 시 가장 가까운 12.x 사용)
module load cuda/12.4 || module load cuda/12.1.1
source ~/.bashrc
conda activate torch

# ---- Paths ----
PROJECT_ROOT="/home/mingyeong/GAL2DM_ASIM_FMM"
YAML_PATH="${PROJECT_ROOT}/etc/asim_paths.yaml"
RUN_ID="${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}"

CKPT_DIR="${PROJECT_ROOT}/results/fmm/${RUN_ID}"
mkdir -p "${CKPT_DIR}"

# ---- Env ----
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export CUDA_MODULE_LOADING=LAZY
export HDF5_USE_FILE_LOCKING=FALSE
export NCCL_P2P_DISABLE=1
# Full training: 디버그용 블로킹 모드는 끔
unset CUDA_LAUNCH_BLOCKING
ulimit -n 65535

cd "${PROJECT_ROOT}"

echo "=== [JOB STARTED] $(date) on $(hostname) ==="
START_TIME=$(date +%s)

# 환경 확인용 출력
echo "which python: $(which python)"
python - <<'PY'
import torch, platform, os
print("Python:", platform.python_version())
print("Torch:", torch.__version__)
print("CUDA (Torch):", getattr(torch.version, "cuda", None))
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("cuda.is_available():", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Count:", torch.cuda.device_count())
    print("GPU Name[0]:", torch.cuda.get_device_name(0))
PY

nvidia-smi || echo "nvidia-smi not available"

# ---- Training config ----
EPOCHS=30
SAMPLING=1.0
LATENT_CH=32
BATCH_SIZE=4

echo "Launching Flow Matching training on H100 (BF16 AMP)..."
# NOTE:
# - train.py 내부 autocast dtype이 torch.bfloat16 로 바뀌어 있어야 BF16 AMP가 적용됨.
# - 아래는 full training 세팅(디버그 옵션 제거)
srun --ntasks=1 python -u -m src.train \
  --yaml_path "${YAML_PATH}" \
  --target_field rho \
  --train_val_split 0.8 \
  --sample_fraction ${SAMPLING} \
  --batch_size ${BATCH_SIZE} \
  --num_workers 0 \
  --epochs ${EPOCHS} \
  --min_lr 1e-4 \
  --max_lr 1e-3 \
  --cycle_length 8 \
  --ckpt_dir "${CKPT_DIR}" \
  --seed 42 \
  --device cuda \
  --amp \
  --input_case both \
  --keep_two_channels \
  --latent_img_channels ${LATENT_CH} \
  --validate_keys False \
  --exclude_list "${PROJECT_ROOT}/etc/filelists/exclude_bad_all.txt" \
  --save_samples \
  --sample_every 5 \
  --n_sampling_steps 10

# ====== ⏱ total elapsed ======
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

H=$((ELAPSED / 3600))
M=$(( (ELAPSED % 3600) / 60 ))
S=$((ELAPSED % 60))

echo "--------------------------------------------------------"
echo "⏱ Total Training Time: ${H}h ${M}m ${S}s"
echo "--------------------------------------------------------"
echo "=== [JOB FINISHED] $(date) ==="
