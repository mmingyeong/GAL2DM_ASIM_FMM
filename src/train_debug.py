"""
train_debug.py (Flow Matching: Conditional CosmoFlow for 3D Voxel Fields, A-SIM 128^3)
Author: Mingyeong Yang (mmingyeong@kasi.re.kr)
Created: 2025-07-30 | Last-Modified: 2025-12-23

Goal:
    condition (ngal, vpec) -> target (DM field) via rectified flow matching.

DEBUG PATCH (2025-12-22):
- Adds timing for first batch load (dataloader IO hang detection)
- Adds per-step timing (to_gpu / loss / backward / optimizer)
- Optionally exits after first training step (--debug_once)
- Optionally limits validation batches (--debug_val_batches)
- Logs basic tensor stats (mean/std/min/max) for x/y

MINIMAL STABILITY PATCH (2025-12-23):
- Detect non-finite loss/grad early (--fail_on_nonfinite)
- AMP-safe gradient clipping via unscale_ + clip_grad_norm_ (--clip_grad)
- Report first parameter with non-finite gradient for faster diagnosis
"""

from __future__ import annotations

import sys
import os
import argparse
import random
import time
import math
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
import pandas as pd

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


def get_clr_scheduler(optimizer, min_lr: float, max_lr: float, cycle_length: int = 8):
    """Epoch-wise triangular cyclical LR"""
    assert max_lr >= min_lr > 0
    assert cycle_length >= 2

    def triangular_clr(epoch: int):
        mid = cycle_length // 2
        ep = epoch % cycle_length
        scale = ep / max(1, mid) if ep <= mid else (cycle_length - ep) / max(1, mid)
        return (min_lr / max_lr) + (1.0 - (min_lr / max_lr)) * scale

    for pg in optimizer.param_groups:
        pg["lr"] = max_lr
    return LambdaLR(optimizer, lr_lambda=triangular_clr)


def str2bool(v):
    """Utility to parse boolean CLI args (e.g. --validate_keys False)."""
    return str(v).lower() in ("1", "true", "t", "yes", "y")


def _cuda_sync_if_needed(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _tensor_stats(t: torch.Tensor):
    # keep it cheap
    return {
        "shape": tuple(t.shape),
        "dtype": str(t.dtype),
        "mean": float(t.mean().item()),
        "std": float(t.std().item()),
        "min": float(t.min().item()),
        "max": float(t.max().item()),
    }


def _find_first_nonfinite_grad(model) -> str | None:
    """
    Return a short string describing the first parameter that has NaN/Inf grad.
    """
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            g = p.grad
            return f"{name} grad has non-finite (min={float(g.min().item()):.3e}, max={float(g.max().item()):.3e})"
    return None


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
# Train
# ----------------------------
def train(args):
    logger = get_logger("train_fmm")
    set_seed(args.seed, deterministic=args.deterministic)
    logger.info("🚀 Starting Flow Matching training (Conditional CosmoFlow) for 3D voxel fields")
    logger.info(f"Args: {vars(args)}")

    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        try:
            logger.info(f"GPU: {torch.cuda.get_device_name(0)} | torch.cuda.is_available()={torch.cuda.is_available()}")
        except Exception as e:
            logger.warning(f"Could not query GPU name: {e}")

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

    # ---- DEBUG: timing first train batch load (detect IO/hdf5 hang) ----
    logger.info("⏱ DEBUG: timing first train batch load (next(iter(train_loader))) ...")
    t0 = time.time()
    sample_batch = next(iter(train_loader))
    dt = time.time() - t0
    logger.info(f"✅ DEBUG: first train batch loaded in {dt:.2f}s")

    # ---- Infer shapes from one batch ----
    x_sample, y_sample = sample_batch
    assert x_sample.ndim == 5 and x_sample.size(1) == 2, f"Expected x [B,2,D,H,W], got {tuple(x_sample.shape)}"
    assert y_sample.ndim == 5 and y_sample.size(1) == 1, f"Expected y [B,1,D,H,W], got {tuple(y_sample.shape)}"

    # ---- DEBUG: tensor stats on CPU ----
    try:
        xs = _tensor_stats(x_sample)
        ys = _tensor_stats(y_sample)
        logger.info(f"🧪 DEBUG x_sample stats: {xs}")
        logger.info(f"🧪 DEBUG y_sample stats: {ys}")
    except Exception as e:
        logger.warning(f"Could not compute debug stats for sample tensors: {e}")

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
        latent_img_channels=args.latent_img_channels,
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

    # ---- Optimizer / Scheduler / AMP ----
    use_amp = args.amp and str(args.device).startswith("cuda")
    optimizer = Adam(model.parameters(), lr=args.max_lr)
    scheduler = get_clr_scheduler(optimizer, args.min_lr, args.max_lr, args.cycle_length)
    early_stopper = EarlyStopping(patience=args.patience, delta=args.es_delta)

    # ---- NEW: debug-friendly stability knobs ----
    clip_grad = args.clip_grad
    fail_on_nonfinite = args.fail_on_nonfinite

    # AMP wrapper (same style as before)
    try:
        import torch.amp as amp

        scaler = amp.GradScaler("cuda") if use_amp else amp.GradScaler(enabled=False)

        def amp_autocast():
            if not use_amp:
                from contextlib import nullcontext
                return nullcontext()
            return amp.autocast("cuda", dtype=torch.bfloat16)

    except Exception:
        from torch.cuda.amp import GradScaler as OldScaler
        from torch.cuda.amp import autocast as old_autocast

        scaler = OldScaler(enabled=use_amp)

        def amp_autocast():
            return old_autocast(enabled=use_amp)

    # ---- Paths ----
    os.makedirs(args.ckpt_dir, exist_ok=True)
    sample_percent = int(args.sample_fraction * 100)
    case_tag = f"icase-{args.input_case}{'-keep2' if args.keep_two_channels else ''}"
    model_prefix = (
        f"{case_tag}_fmm_tgt-{args.target_field}_"
        f"bs{args.batch_size}_clr[{args.min_lr:.0e}-{args.max_lr:.0e}]_"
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
        """
        x_cond: conditioning fields (ngal, vpec) or subset
        y     : target DM field
        """
        return model.loss(x_cond, y)

    # ---- Loop ----
    log_records = []
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        logger.info(f"🔁 Epoch {epoch + 1}/{args.epochs} started.")
        model.train()
        epoch_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}]")

        for step, (x, y) in enumerate(loop):
            # ---- DEBUG timings ----
            t_step0 = time.time()

            # to GPU
            x = x.to(args.device, non_blocking=True)
            y = y.to(args.device, non_blocking=True)
            _cuda_sync_if_needed(args.device)
            t_to_gpu = time.time()

            # input channel selection
            x_cond = select_inputs(x, args.input_case, args.keep_two_channels)

            # forward(loss)
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast():
                loss = compute_fmm_loss(model, x_cond, y)
            _cuda_sync_if_needed(args.device)
            t_loss = time.time()

            # ---- NEW: non-finite loss guard ----
            if fail_on_nonfinite and (not torch.isfinite(loss)):
                logger.error(f"🔥 Non-finite loss detected at step={step}: loss={float(loss.item())}")
                return

            # backward + step
            if use_amp:
                scaler.scale(loss).backward()
                _cuda_sync_if_needed(args.device)
                t_bwd = time.time()

                # ---- NEW: AMP-safe clipping (unscale -> clip -> step) ----
                try:
                    scaler.unscale_(optimizer)
                except Exception as e:
                    logger.warning(f"Could not unscale gradients: {e}")

                if clip_grad is not None and clip_grad > 0:
                    try:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                    except Exception as e:
                        logger.warning(f"clip_grad_norm_ failed: {e}")

                scaler.step(optimizer)
                scaler.update()
                _cuda_sync_if_needed(args.device)
                t_opt = time.time()
            else:
                loss.backward()
                _cuda_sync_if_needed(args.device)
                t_bwd = time.time()

                if clip_grad is not None and clip_grad > 0:
                    try:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(clip_grad))
                    except Exception as e:
                        logger.warning(f"clip_grad_norm_ failed: {e}")

                optimizer.step()
                _cuda_sync_if_needed(args.device)
                t_opt = time.time()

            # grad sanity
            if args.debug_grad:
                try:
                    gsum = 0.0
                    gcount = 0
                    any_nonfinite = False
                    for p in model.parameters():
                        if p.grad is not None:
                            if not torch.isfinite(p.grad).all():
                                any_nonfinite = True
                            gsum += float(p.grad.data.norm(2).item())
                            gcount += 1

                    if any_nonfinite:
                        msg = _find_first_nonfinite_grad(model)
                        logger.warning(f"🧪 DEBUG grad has non-finite! first={msg}")
                        if fail_on_nonfinite:
                            logger.error("🔥 fail_on_nonfinite=True -> aborting.")
                            return

                    logger.info(
                        f"🧪 DEBUG grad_norm_sum={gsum:.4e} (finite={math.isfinite(gsum)}) params_with_grad={gcount}"
                    )
                except Exception as e:
                    logger.warning(f"Could not compute grad debug metrics: {e}")

            # timings log
            logger.info(
                "⏱ DEBUG step %d | to_gpu %.2fs | loss %.2fs | backward %.2fs | opt %.2fs | total %.2fs | loss=%.6f",
                step,
                (t_to_gpu - t_step0),
                (t_loss - t_to_gpu),
                (t_bwd - t_loss),
                (t_opt - t_bwd),
                (t_opt - t_step0),
                float(loss.item()),
            )

            epoch_loss += loss.item() * x.size(0)

            if step % max(1, args.log_interval) == 0:
                loop.set_postfix(loss=f"{loss.item():.5f}")

            # ---- DEBUG: exit after first step ----
            if args.debug_once:
                logger.warning("🛑 DEBUG: --debug_once enabled. Exiting after first training step.")
                return

        scheduler.step()
        avg_train_loss = epoch_loss / len(train_loader.dataset)
        logger.info(f"📊 Avg Train Loss (FMM MSE velocity regression): {avg_train_loss:.6f}")

        # ---- Validation (no autograd needed) ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i, (x_val, y_val) in enumerate(val_loader):
                if args.debug_val_batches is not None and i >= args.debug_val_batches:
                    logger.warning(f"🛑 DEBUG: stopping validation early at batch {i} (--debug_val_batches).")
                    break

                x_val = x_val.to(args.device, non_blocking=True)
                y_val = y_val.to(args.device, non_blocking=True)
                x_val_cond = select_inputs(x_val, args.input_case, args.keep_two_channels)

                loss_val = compute_fmm_loss(model, x_val_cond, y_val)
                val_loss += loss_val.item() * x_val.size(0)

        denom = (
            (min(len(val_loader.dataset), args.debug_val_batches) if args.debug_val_batches is not None else len(val_loader.dataset))
        )
        denom = max(1, denom)
        avg_val_loss = val_loss / denom

        current_lr = scheduler.get_last_lr()[0]
        logger.info(f"📉 Epoch {epoch + 1:03d} | Val Loss (FMM): {avg_val_loss:.6f} | LR: {current_lr:.2e}")

        log_records.append({"epoch": epoch + 1, "train_loss": avg_train_loss, "val_loss": avg_val_loss, "lr": current_lr})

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
    parser.add_argument("--min_lr", type=float, default=1e-4)
    parser.add_argument("--max_lr", type=float, default=1e-3)
    parser.add_argument("--cycle_length", type=int, default=8)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--es_delta", type=float, default=0.0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ckpt_dir", type=str, default="results/fmm/")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--amp", action="store_true")

    # input channel experiments
    parser.add_argument(
        "--input_case",
        type=str,
        choices=["both", "ch1", "ch2"],
        default="both",
        help="Select which input channels are provided as conditioning (ngal/vpec/both).",
    )
    parser.add_argument(
        "--keep_two_channels",
        action="store_true",
        help="If set, keep in_channels=2 and zero-pad the missing channel for single-channel cases.",
    )

    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        help="If set, enable spatial augmentations configured in data_loader (placeholder).",
    )

    # Validation & file filtering
    parser.add_argument(
        "--validate_keys",
        type=str2bool,
        default=True,
        help="Pre-scan HDF5 to check required keys (input/output_*). Set False to skip (faster).",
    )
    parser.add_argument("--exclude_list", type=str, default=None)
    parser.add_argument("--include_list", type=str, default=None)

    # Flow Matching specific
    parser.add_argument("--latent_img_channels", type=int, default=64)
    parser.add_argument("--reverse", action="store_true", help="If set, reverse the learned ODE direction.")
    parser.add_argument("--n_sampling_steps", type=int, default=20, help="ODE steps for reconstruct() when saving samples.")

    # Optional sample saving
    parser.add_argument("--save_samples", action="store_true", help="Save small recon samples during training.")
    parser.add_argument("--sample_every", type=int, default=10, help="Save samples every N epochs if --save_samples is set.")

    # ----------------------------
    # DEBUG FLAGS
    # ----------------------------
    parser.add_argument(
        "--debug_once",
        action="store_true",
        help="If set, exit after the first successful training step (useful to locate hangs).",
    )
    parser.add_argument(
        "--debug_val_batches",
        type=int,
        default=None,
        help="If set, only run this many validation batches (for quick debugging).",
    )
    parser.add_argument(
        "--debug_grad",
        action="store_true",
        help="If set, log grad norm summaries each step (to check if graph is connected).",
    )

    # ----------------------------
    # NEW (minimal) stability/debug flags
    # ----------------------------
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=None,
        help="If set (>0), clip global grad norm to this value (works with AMP via unscale_).",
    )
    parser.add_argument(
        "--fail_on_nonfinite",
        type=str2bool,
        default=True,
        help="If True, abort immediately when loss/grad becomes NaN/Inf (recommended for debugging).",
    )

    args = parser.parse_args()

    try:
        train(args)
    except Exception:
        import traceback

        print("🔥 Flow Matching training failed due to exception:")
        traceback.print_exc()
        sys.exit(1)
