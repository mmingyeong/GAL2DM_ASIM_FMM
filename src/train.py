"""
train.py (Flow Matching: Conditional CosmoFlow for 3D Voxel Fields, A-SIM 128^3)
Author: Mingyeong Yang (mmingyeong@kasi.re.kr)
Created: 2025-07-30 | Last-Modified: 2025-12-23

Goal:
    condition (ngal, vpec) -> target (DM field) via rectified flow matching.

Patch (2025-12-23):
- Use BF16 autocast for AMP (H100-friendly, fixes FP16 overflow seen in debug)
- Optional: gradient clipping via --clip_grad (AMP-safe: unscale_ then clip)
- Optional: abort early on NaN/Inf loss/grad via --fail_on_nonfinite
- Remove "consume first batch" shape-probe (keeps training data usage clean)

Optuna Patch (2025-12-23):
- Add scheduler choices for Optuna: cosine_warmup vs constant_warmup
- Tune max_lr, warmup_ratio, min_lr_ratio (cosine only)
- Switch scheduler stepping to optimizer-step granularity (accum aware)
- Add --out_metrics JSON for Optuna driver to read (val_loss + optional mae/psnr placeholder)
"""

from __future__ import annotations

import sys
import os
import argparse
import random
import json
import math
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import SequentialLR, LinearLR, ConstantLR, CosineAnnealingLR
from tqdm import tqdm
import pandas as pd
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.data_loader import get_dataloader
from src.logger import get_logger
from src.model import CondCosmoFlow  # ✅ Flow Matching model


# ----------------------------
# Utilities
# ----------------------------
class EarlyStopping:
    def __init__(self, patience: int = 10, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float):
        if val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


def set_seed(seed: int = 42, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def str2bool(v):
    """Utility to parse boolean CLI args (e.g. --validate_keys False)."""
    return str(v).lower() in ("1", "true", "t", "yes", "y")


# ----------------------------
# Input selection helper
# ----------------------------
def select_inputs(x: torch.Tensor, case: str, keep_two: bool) -> torch.Tensor:
    """
    x: [B,2,D,H,W], channels=[ngal, vpec]
    case: "both" | "ch1" | "ch2"
    keep_two=True  -> 항상 2채널 반환(결측 채널은 0으로 패딩)
    keep_two=False -> 단일 채널 반환
    """
    assert x.ndim == 5 and x.size(1) == 2, f"Expected [B,2,D,H,W], got {tuple(x.shape)}"
    if case == "both":
        return x
    if case == "ch1":
        if keep_two:
            ch1 = x[:, 0:1]
            z = torch.zeros_like(ch1)
            return torch.cat([ch1, z], dim=1)
        else:
            return x[:, 0:1]
    if case == "ch2":
        if keep_two:
            ch2 = x[:, 1:2]
            z = torch.zeros_like(ch2)
            return torch.cat([z, ch2], dim=1)
        else:
            return x[:, 1:2]
    raise ValueError(f"Unknown input case: {case}")


# ----------------------------
# Scheduler builders (Optuna)
# ----------------------------
def build_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    total_updates: int,          # number of optimizer.step() calls
    warmup_ratio: float,
    max_lr: float,
    min_lr_ratio: float = 1e-2,  # cosine only (eta_min = max_lr * min_lr_ratio)
):
    """
    Returns a scheduler that should be stepped *per optimizer update* (NOT per epoch).

    - constant_warmup: linear warmup -> constant(max_lr)
    - cosine_warmup  : linear warmup -> cosine decay to eta_min
    """
    total_updates = int(total_updates)
    if total_updates <= 0:
        raise ValueError(f"total_updates must be > 0, got {total_updates}")

    warmup_ratio = float(warmup_ratio)
    warmup_updates = int(total_updates * warmup_ratio)
    warmup_updates = max(0, min(warmup_updates, total_updates))

    # Make optimizer base lr = max_lr, schedule via multipliers
    for pg in optimizer.param_groups:
        pg["lr"] = float(max_lr)

    if warmup_updates == 0:
        if scheduler_type == "constant_warmup":
            return ConstantLR(optimizer, factor=1.0, total_iters=total_updates)
        if scheduler_type == "cosine_warmup":
            eta_min = float(max_lr) * float(min_lr_ratio)
            return CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=eta_min)
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")

    warmup = LinearLR(
        optimizer,
        start_factor=1e-6,  # avoid exactly 0
        end_factor=1.0,
        total_iters=warmup_updates,
    )
    remain = max(1, total_updates - warmup_updates)

    if scheduler_type == "constant_warmup":
        main = ConstantLR(optimizer, factor=1.0, total_iters=remain)
    elif scheduler_type == "cosine_warmup":
        eta_min = float(max_lr) * float(min_lr_ratio)
        main = CosineAnnealingLR(optimizer, T_max=remain, eta_min=eta_min)
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")

    return SequentialLR(optimizer, schedulers=[warmup, main], milestones=[warmup_updates])


def maybe_write_metrics(path: Optional[str], payload: Dict[str, Any], logger):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"🧾 Wrote metrics JSON: {path}")


# ----------------------------
# Train
# ----------------------------
def train(args):
    logger = get_logger("train_fmm")
    set_seed(args.seed, deterministic=args.deterministic)
    logger.info("🚀 Starting Flow Matching training (Conditional CosmoFlow) for 3D voxel fields")
    logger.info(f"Args: {vars(args)}")
    start_time = time.time()
    # ---- Normalization config (same as VDM script) ----
    normalization_cfg = {
        "mode": "custom",
        "normalize_input": True,
        "normalize_target": (args.target_field == "rho"),
        "eps": 1e-12,
    }
    logger.info(f"🧮 Normalization config: {normalization_cfg}")

    # ---- Data ----
    train_loader = get_dataloader(
        yaml_path=args.yaml_path,
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        target_field=args.target_field,
        train_val_split=args.train_val_split,
        sample_fraction=args.sample_fraction,
        dtype=torch.float32,
        seed=args.seed,
        validate_keys=args.validate_keys,
        strict=False,
        exclude_list_path=args.exclude_list,
        include_list_path=args.include_list,
        augmentation=None if not args.use_augmentation else None,
        normalization=normalization_cfg,
    )
    val_loader = get_dataloader(
        yaml_path=args.yaml_path,
        split="val",
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        target_field=args.target_field,
        train_val_split=args.train_val_split,
        sample_fraction=args.sample_fraction,
        dtype=torch.float32,
        seed=args.seed,
        validate_keys=args.validate_keys,
        strict=False,
        exclude_list_path=args.exclude_list,
        include_list_path=args.include_list,
        augmentation=None if not args.use_augmentation else None,
        normalization=normalization_cfg,
    )

    logger.info(f"📊 Train samples (files): {len(train_loader.dataset)}")
    logger.info(f"📊 Validation samples (files): {len(val_loader.dataset)}")

    # ---- Decide conditioning channels ----
    if args.input_case == "both" or args.keep_two_channels:
        cond_channels = 2
    else:
        cond_channels = 1
    dm_channels = 1

    # ---- Model: Conditional Flow Matching ----
    model = CondCosmoFlow(
        cond_channels=cond_channels,
        dm_channels=dm_channels,
        unet_base_channels=args.unet_base_channels,
        latent_img_channels=args.latent_img_channels,
        unet_time_dim=args.unet_time_dim,
        reverse=args.reverse,
    ).to(args.device)

    logger.info(
        "🧱 Model created: CondCosmoFlow(cond_ch=%d, dm_ch=%d, latent_img_channels=%d) | input_case=%s, keep_two=%s",
        cond_channels,
        dm_channels,
        args.latent_img_channels,
        args.input_case,
        args.keep_two_channels,
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"🔢 Trainable params: {num_params/1e6:.2f}M")

    # ✅ (1) param dtype 확인
    try:
        logger.info(f"🔎 dtype check | param dtype: {next(model.parameters()).dtype}")
    except StopIteration:
        logger.warning("🔎 dtype check | model has no parameters? (unexpected)")

    # ---- Optimizer / AMP ----
    use_amp = args.amp and str(args.device).startswith("cuda")
    optimizer = Adam(model.parameters(), lr=args.max_lr)

    clip_grad = args.clip_grad
    fail_on_nonfinite = args.fail_on_nonfinite

    # AMP wrapper
    try:
        import torch.amp as amp
        scaler = amp.GradScaler("cuda") if use_amp else amp.GradScaler(enabled=False)

        def amp_autocast():
            if not use_amp:
                from contextlib import nullcontext
                return nullcontext()
            # ✅ BF16 for stability on H100 (fixes FP16 overflow)
            return amp.autocast("cuda", dtype=torch.bfloat16)

    except Exception:
        from torch.cuda.amp import GradScaler as OldScaler
        from torch.cuda.amp import autocast as old_autocast
        scaler = OldScaler(enabled=use_amp)

        def amp_autocast():
            return old_autocast(enabled=use_amp)

    # ---- Gradient Accumulation ----
    accum = max(1, int(getattr(args, "grad_accum_steps", 1)))
    eff_bs = args.batch_size * accum
    if accum > 1:
        logger.info(
            f"🧮 Using gradient accumulation: grad_accum_steps={accum} "
            f"(effective_batch = {args.batch_size} * {accum} = {eff_bs})"
        )

    # ---- Scheduler (Optuna-friendly) ----
    # We step scheduler per optimizer update (accum-aware), not per epoch.
    updates_per_epoch = math.ceil(len(train_loader) / accum)
    total_updates = updates_per_epoch * args.epochs
    scheduler_type = args.scheduler_type

    if scheduler_type in ("cosine_warmup", "constant_warmup"):
        scheduler = build_warmup_scheduler(
            optimizer=optimizer,
            scheduler_type=scheduler_type,
            total_updates=total_updates,
            warmup_ratio=args.warmup_ratio,
            max_lr=args.max_lr,
            min_lr_ratio=args.min_lr_ratio,
        )
        logger.info(
            f"🗓️ Scheduler: {scheduler_type} | total_updates={total_updates} "
            f"| warmup_ratio={args.warmup_ratio} | max_lr={args.max_lr:.2e} "
            f"| min_lr_ratio={args.min_lr_ratio:.2e}"
        )
    else:
        raise ValueError(
            f"Unsupported scheduler_type={scheduler_type}. "
            f"Use one of: cosine_warmup, constant_warmup"
        )

    early_stopper = EarlyStopping(patience=args.patience, delta=args.es_delta)

    # ---- Paths ----
    os.makedirs(args.ckpt_dir, exist_ok=True)
    sample_percent = int(args.sample_fraction * 100)
    case_tag = f"icase-{args.input_case}{'-keep2' if args.keep_two_channels else ''}"

    sched_tag = f"{scheduler_type}_wu{args.warmup_ratio:.3f}_minr{args.min_lr_ratio:.2e}"
    model_prefix = (
        f"{case_tag}_fmm_tgt-{args.target_field}_"
        f"bs{args.batch_size}_acc{accum}_eff{eff_bs}_"
        f"{sched_tag}_maxlr{args.max_lr:.2e}_"
        f"s{args.seed}_smp{sample_percent}_lat{args.latent_img_channels}"
    )
    best_model_path = os.path.join(args.ckpt_dir, f"{model_prefix}_best.pt")
    final_model_path = os.path.join(args.ckpt_dir, f"{model_prefix}_final.pt")
    log_path = os.path.join(args.ckpt_dir, f"{model_prefix}_log.csv")

    sample_dir = os.path.join(args.ckpt_dir, f"{model_prefix}_samples")
    if args.save_samples:
        os.makedirs(sample_dir, exist_ok=True)

    # ----------------------------
    # FMM loss helper
    # ----------------------------
    def compute_fmm_loss(model, x_cond, y):
        return model.loss(x_cond, y)

    # ---- Loop ----
    log_records = []
    best_val_loss = float("inf")

    global_update = 0  # optimizer update counter

    # ✅ dtype 로그는 너무 많이 찍히면 지저분해서 "첫 배치 1회"만
    printed_batch_dtype = False
    printed_loss_dtype = False

    for epoch in range(args.epochs):
        logger.info(f"🔁 Epoch {epoch + 1}/{args.epochs} started.")
        model.train()
        epoch_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]")

        optimizer.zero_grad(set_to_none=True)

        for step, (x, y) in enumerate(loop):
            x = x.to(args.device, non_blocking=True)
            y = y.to(args.device, non_blocking=True)

            # ✅ (2) batch dtype 확인 (첫 배치 1회만)
            if (not printed_batch_dtype) and epoch == 0 and step == 0:
                logger.info(f"🔎 dtype check | batch x dtype={x.dtype}, y dtype={y.dtype}, device={x.device}")
                printed_batch_dtype = True

            x_cond = select_inputs(x, args.input_case, args.keep_two_channels)

            with amp_autocast():
                loss = compute_fmm_loss(model, x_cond, y)

                # ✅ (3) autocast 내부 loss dtype 확인 (첫 배치 1회만)
                if (not printed_loss_dtype) and epoch == 0 and step == 0:
                    logger.info(f"🔎 dtype check | loss dtype inside autocast: {loss.dtype}")
                    printed_loss_dtype = True

                loss = loss / accum  # ✅ accumulation scale correction

            if fail_on_nonfinite and (not torch.isfinite(loss)):
                logger.error(f"🔥 Non-finite loss at epoch={epoch+1} step={step}: loss={float(loss.item())}")
                raise FloatingPointError("Non-finite loss detected")

            if use_amp:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # ✅ update only on accum boundary
            if (step + 1) % accum == 0:
                if use_amp:
                    if clip_grad is not None and clip_grad > 0:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if clip_grad is not None and clip_grad > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)

                # step scheduler per optimizer update
                scheduler.step()
                global_update += 1

            # accumulate epoch loss in original scale
            epoch_loss += (loss.item() * accum) * x.size(0)

            if step % max(1, args.log_interval) == 0:
                cur_lr = optimizer.param_groups[0]["lr"]
                loop.set_postfix(loss=f"{(loss.item() * accum):.5f}", lr=f"{cur_lr:.2e}")

        # ✅ leftover grads if len(loader) not divisible by accum
        if (step + 1) % accum != 0:
            if use_amp:
                if clip_grad is not None and clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                scaler.step(optimizer)
                scaler.update()
            else:
                if clip_grad is not None and clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            scheduler.step()
            global_update += 1

        avg_train_loss = epoch_loss / len(train_loader.dataset)
        logger.info(f"📊 Avg Train Loss (FMM MSE velocity regression): {avg_train_loss:.6f}")

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(args.device, non_blocking=True)
                y_val = y_val.to(args.device, non_blocking=True)
                x_val_cond = select_inputs(x_val, args.input_case, args.keep_two_channels)

                loss_val = compute_fmm_loss(model, x_val_cond, y_val)
                val_loss += loss_val.item() * x_val.size(0)

        avg_val_loss = val_loss / len(val_loader.dataset)
        current_lr = optimizer.param_groups[0]["lr"]
        logger.info(f"📉 Epoch {epoch + 1:03d} | Val Loss (FMM): {avg_val_loss:.6f} | LR: {current_lr:.2e}")

        log_records.append(
            {
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "val_loss": avg_val_loss,
                "lr": current_lr,
                "global_update": global_update,
            }
        )

        # ---- Save best ----
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"✅ New best FMM model saved (epoch {epoch + 1})")

        # ---- Optional: save a tiny sample volume periodically ----
        if args.save_samples and ((epoch + 1) % args.sample_every == 0):
            try:
                model.eval()
                with torch.no_grad():
                    xb, yb = next(iter(val_loader))
                    xb = xb.to(args.device, non_blocking=True)
                    yb = yb.to(args.device, non_blocking=True)
                    xb_cond = select_inputs(xb, args.input_case, args.keep_two_channels)
                    pred = model.reconstruct(xb_cond[:1], n_sampling_steps=args.n_sampling_steps)

                out = {
                    "cond": xb_cond[:1].detach().cpu(),
                    "target": yb[:1].detach().cpu(),
                    "pred": pred.detach().cpu(),
                    "epoch": epoch + 1,
                }
                torch.save(out, os.path.join(sample_dir, f"sample_ep{epoch+1:03d}.pt"))
                logger.info(f"🧪 Saved sample tensor at epoch {epoch + 1} to {sample_dir}")
            except Exception as e:
                logger.warning(f"⚠️ Sample saving failed at epoch {epoch+1}: {e}")

        early_stopper(avg_val_loss)
        if early_stopper.early_stop:
            logger.warning(f"🛑 Early stopping at epoch {epoch + 1}")
            break

    # ---- Save final ----
    torch.save(model.state_dict(), final_model_path)
    pd.DataFrame(log_records).to_csv(log_path, index=False)
    logger.info(f"📦 Final FMM model saved: {final_model_path}")
    logger.info(f"📝 Training log saved: {log_path}")

    logger.info(f"📝 Training log saved: {log_path}")

    end_time = time.time()     # 추가
    elapsed = end_time - start_time

    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)

    logger.info(f"⏱️ Total training time: {hours:02d}:{minutes:02d}:{seconds:02d}")

    # ---- Optuna metrics JSON (minimal) ----
    # NOTE: We only have val_loss here. If you later add MAE/PSNR evaluation, write them too.
    metrics_payload = {
        "model": "FMM",
        "best_val_loss": float(best_val_loss),
        "final_val_loss": float(log_records[-1]["val_loss"]) if log_records else None,
        "scheduler_type": args.scheduler_type,
        "max_lr": float(args.max_lr),
        "warmup_ratio": float(args.warmup_ratio),
        "min_lr_ratio": float(args.min_lr_ratio),
        "batch_size": int(args.batch_size),
        "grad_accum_steps": int(accum),
        "effective_batch": int(eff_bs),
        "seed": int(args.seed),
        "epochs_ran": int(log_records[-1]["epoch"]) if log_records else 0,
    }
    maybe_write_metrics(args.out_metrics, metrics_payload, logger)


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train conditional Flow Matching model on A-SIM 3D fields.")
    parser.add_argument("--yaml_path", type=str, required=True)
    parser.add_argument("--target_field", type=str, choices=["rho", "tscphi"], default="rho")
    parser.add_argument("--train_val_split", type=float, default=0.8)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pin_memory", type=bool, default=True)
    parser.add_argument("--epochs", type=int, default=200)

    # ---- Optuna LR + Scheduler knobs ----
    parser.add_argument(
        "--scheduler_type",
        type=str,
        choices=["cosine_warmup", "constant_warmup"],
        default="cosine_warmup",
        help="LR schedule family for Optuna: cosine_warmup or constant_warmup",
    )
    parser.add_argument("--max_lr", type=float, default=1e-3)
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.05,
        help="Warmup ratio over total optimizer updates (0.0~0.1 typical).",
    )
    parser.add_argument(
        "--min_lr_ratio",
        type=float,
        default=1e-2,
        help="For cosine_warmup only: eta_min = max_lr * min_lr_ratio",
    )

    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--es_delta", type=float, default=0.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ckpt_dir", type=str, default="results/fmm/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--amp", action="store_true")

    # input channel experiments
    parser.add_argument("--input_case", type=str, choices=["both", "ch1", "ch2"], default="both")
    parser.add_argument("--keep_two_channels", action="store_true")
    parser.add_argument("--use_augmentation", action="store_true")

    # Validation & file filtering
    parser.add_argument("--validate_keys", type=str2bool, default=True)
    parser.add_argument("--exclude_list", type=str, default=None)
    parser.add_argument("--include_list", type=str, default=None)

    # Flow Matching specific
    parser.add_argument("--latent_img_channels", type=int, default=64)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--n_sampling_steps", type=int, default=20)

    # Optional sample saving
    parser.add_argument("--save_samples", action="store_true")
    parser.add_argument("--sample_every", type=int, default=10)

    # Batch control
    parser.add_argument("--grad_accum_steps", type=int, default=4)

    # Minimal stability knobs
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=1.0,
        help="If set (>0), clip global grad norm to this value (AMP-safe via unscale_).",
    )
    parser.add_argument(
        "--fail_on_nonfinite",
        type=str2bool,
        default=True,
        help="If True, abort immediately when loss becomes NaN/Inf.",
    )

    # Optuna driver output
    parser.add_argument(
        "--out_metrics",
        type=str,
        default=None,
        help="If set, write a JSON metrics file for Optuna to consume.",
    )

    parser.add_argument("--unet_base_channels", type=int, default=40)
    parser.add_argument("--unet_time_dim", type=int, default=192)
    
    args = parser.parse_args()

    try:
        train(args)
    except Exception:
        import traceback
        print("🔥 Flow Matching training failed due to exception:")
        traceback.print_exc()
        sys.exit(1)
