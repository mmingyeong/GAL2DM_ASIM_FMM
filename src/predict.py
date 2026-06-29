# models/fmm/predict_fmm.py
# -*- coding: utf-8 -*-
"""
Predict with Flow Matching (Conditional CosmoFlow) and save to HDF5.

(A-option) Prediction uses the SAME DataLoader pipeline as training:
- Uses src.data_loader.get_dataloader(split="test") to resolve files, apply key-filtering,
  and apply the same normalization configuration as training.
- Augmentation is always OFF during prediction.

- Model: CondCosmoFlow (encoder(cond) -> latent h, flow matching ODE for DM)
- Conditioning: (ngal, vpec) or channel subsets via:
    --input_case {both,ch1,ch2}
    --keep_two_channels  (keep cond_channels=2 and zero-pad missing channel)
"""

from __future__ import annotations

import os
import sys
import argparse
from contextlib import nullcontext
from typing import List

import numpy as np
import torch
import h5py
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

from src.data_loader import get_dataloader
from src.model import CondCosmoFlow
from src.logger import get_logger

logger = get_logger("predict_fmm")


# ----------------------------
# Helpers
# ----------------------------
def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "t", "yes", "y")


def _load_checkpoint(model_path: str, device: torch.device):
    """Safe checkpoint load: supports plain state_dict or wrapped checkpoint."""
    try:
        ckpt = torch.load(model_path, map_location=device, weights_only=True)  # type: ignore
    except TypeError:
        ckpt = torch.load(model_path, map_location=device)
    except Exception as e:
        logger.warning(f"weights_only load failed with {e}; falling back to standard torch.load")
        ckpt = torch.load(model_path, map_location=device)

    state = ckpt

    if isinstance(ckpt, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in ckpt and isinstance(ckpt[key], dict):
                state = ckpt[key]
                break

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {type(state)}")

    # remove common DDP prefix
    cleaned = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v

    return cleaned


def select_inputs(x: torch.Tensor, case: str, keep_two: bool) -> torch.Tensor:
    """
    x: [B,2,D,H,W]
    case: "both" | "ch1" | "ch2"

    keep_two=True:
        always return 2-ch input.
        ch1 -> [ch1, 0]
        ch2 -> [0, ch2]

    keep_two=False:
        ch1/ch2 return 1-ch tensor.
    """
    assert x.ndim == 5 and x.size(1) == 2, f"Expected [B,2,D,H,W], got {tuple(x.shape)}"

    if case == "both":
        return x

    if case == "ch1":
        ch1 = x[:, 0:1]
        if keep_two:
            z = torch.zeros_like(ch1)
            return torch.cat([ch1, z], dim=1)
        return ch1

    if case == "ch2":
        ch2 = x[:, 1:2]
        if keep_two:
            z = torch.zeros_like(ch2)
            return torch.cat([z, ch2], dim=1)
        return ch2

    raise ValueError(f"Unknown input_case: {case}")


def _get_effective_file_paths_from_loader(loader) -> List[str]:
    """
    Recover file path list aligned with loader iteration order.
    Works for plain dataset and torch.utils.data.Subset.
    """
    ds = loader.dataset

    if hasattr(ds, "dataset") and hasattr(ds, "indices"):
        base = ds.dataset
        indices = list(ds.indices)

        if hasattr(base, "file_paths"):
            base_paths = list(base.file_paths)
            return [base_paths[i] for i in indices]

        for attr in ("files", "paths", "file_list"):
            if hasattr(base, attr):
                base_paths = list(getattr(base, attr))
                return [base_paths[i] for i in indices]

        raise AttributeError("Subset base dataset does not expose file paths.")

    if hasattr(ds, "file_paths"):
        return list(ds.file_paths)

    for attr in ("files", "paths", "file_list"):
        if hasattr(ds, attr):
            return list(getattr(ds, attr))

    raise AttributeError("Dataset does not expose file paths.")


def _build_condcosmoflow(
    cond_channels: int,
    dm_channels: int,
    latent_img_channels: int,
    unet_base_channels: int,
    unet_time_dim: int,
    device: torch.device,
):
    """
    Build CondCosmoFlow with training-compatible arguments.

    This assumes src.model.CondCosmoFlow supports:
        unet_base_channels
        unet_time_dim

    If your model.py uses different argument names, update this wrapper only.
    """
    try:
        model = CondCosmoFlow(
            cond_channels=cond_channels,
            dm_channels=dm_channels,
            latent_img_channels=latent_img_channels,
            unet_base_channels=unet_base_channels,
            unet_time_dim=unet_time_dim,
            reverse=False,
        )
    except TypeError as e:
        raise TypeError(
            "\n[ERROR] CondCosmoFlow constructor does not accept one of these arguments:\n"
            f"  unet_base_channels={unet_base_channels}\n"
            f"  unet_time_dim={unet_time_dim}\n"
            "You also need to update src/model.py CondCosmoFlow.__init__ so that it forwards these values "
            "to the internal UNet / FlowMatching model.\n\n"
            f"Original error:\n{e}"
        )

    return model.to(device)


# ----------------------------
# Inference
# ----------------------------
def run_prediction(
    yaml_path: str,
    output_dir: str,
    model_path: str,
    device: str = "cuda",
    batch_size: int = 1,
    amp: bool = False,
    sample_fraction: float = 1.0,
    sample_seed: int = 42,
    input_case: str = "both",
    keep_two_channels: bool = False,
    # dataloader / filtering
    validate_keys: bool = True,
    target_field: str = "rho",
    exclude_list: str | None = None,
    include_list: str | None = None,
    # normalization
    normalize_input: bool = True,
    normalize_target: bool = False,
    eps: float = 1e-12,
    # Flow matching model options
    latent_img_channels: int = 128,
    unet_base_channels: int = 40,
    unet_time_dim: int = 192,
    n_sampling_steps: int = 20,
    # metadata
    prediction_space: str = "model output space (same as training target normalization)",
):
    if not (0 < sample_fraction <= 1.0):
        raise ValueError(f"--sample_fraction must be in (0,1], got {sample_fraction}")

    if batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {batch_size}")

    case_suffix = f"icase-{input_case}{'-keep2' if keep_two_channels else ''}"
    output_dir = os.path.join(output_dir, case_suffix)
    os.makedirs(output_dir, exist_ok=True)

    dev = torch.device(device)

    if input_case == "both" or keep_two_channels:
        cond_channels = 2
    else:
        cond_channels = 1

    dm_channels = 1

    augmentation_cfg = {"enable": False}
    normalization_cfg = {
        "mode": "custom" if (normalize_input or normalize_target) else "none",
        "normalize_input": bool(normalize_input),
        "normalize_target": bool(normalize_target),
        "eps": float(eps),
    }

    test_loader = get_dataloader(
        yaml_path=yaml_path,
        split="test",
        batch_size=1,
        shuffle=False,
        sample_fraction=sample_fraction,
        num_workers=0,
        pin_memory=True,
        target_field=target_field,
        dtype=torch.float32,
        seed=sample_seed,
        train_val_split=0.8,
        validate_keys=validate_keys,
        strict=False,
        exclude_list_path=exclude_list,
        include_list_path=include_list,
        augmentation=augmentation_cfg,
        normalization=normalization_cfg,
        apply_augmentation_in=(),
    )

    file_paths = _get_effective_file_paths_from_loader(test_loader)
    assert len(file_paths) == len(test_loader.dataset)

    if len(test_loader.dataset) == 0:
        logger.warning("No test samples resolved by DataLoader; nothing to do.")
        return

    x0, _ = test_loader.dataset[0]
    if not (isinstance(x0, torch.Tensor) and x0.ndim == 4 and x0.size(0) == 2):
        raise ValueError(
            f"Expected dataset to yield x=(2,D,H,W), got {type(x0)} {getattr(x0, 'shape', None)}"
        )

    D, H, W = int(x0.shape[1]), int(x0.shape[2]), int(x0.shape[3])

    model = _build_condcosmoflow(
        cond_channels=cond_channels,
        dm_channels=dm_channels,
        latent_img_channels=latent_img_channels,
        unet_base_channels=unet_base_channels,
        unet_time_dim=unet_time_dim,
        device=dev,
    )

    logger.info(
        "🧱 Model: CondCosmoFlow(cond_ch=%d, dm_ch=%d, latent_img_channels=%d, "
        "unet_base_channels=%d, unet_time_dim=%d) | "
        "n_sampling_steps=%d | input_case=%s keep_two=%s | spatial=(%d,%d,%d)",
        cond_channels,
        dm_channels,
        latent_img_channels,
        unet_base_channels,
        unet_time_dim,
        n_sampling_steps,
        input_case,
        keep_two_channels,
        D,
        H,
        W,
    )
    logger.info(f"🧪 Test samples: {len(test_loader.dataset)} (sample_fraction={sample_fraction})")
    logger.info(f"🧮 Normalization config (predict): {normalization_cfg}")

    logger.info(f"📥 Loading checkpoint: {model_path}")
    state = _load_checkpoint(model_path, dev)

    try:
        missing, unexpected = model.load_state_dict(state, strict=False)
    except RuntimeError as e:
        logger.error(
            "\n[LOAD FAILED] checkpoint/model architecture mismatch.\n"
            "Check that predict arguments match training:\n"
            f"  input_case           = {input_case}\n"
            f"  keep_two_channels    = {keep_two_channels}\n"
            f"  latent_img_channels  = {latent_img_channels}\n"
            f"  unet_base_channels   = {unet_base_channels}\n"
            f"  unet_time_dim        = {unet_time_dim}\n"
            f"  n_sampling_steps     = {n_sampling_steps}\n"
        )
        raise e

    if missing:
        logger.warning(f"Missing keys while loading: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys while loading: {unexpected}")

    model.eval()

    try:
        _ = torch.amp
        if amp and dev.type == "cuda":
            autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        elif amp and dev.type == "cpu":
            autocast_ctx = torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
        else:
            autocast_ctx = nullcontext()
    except Exception:
        from torch.cuda.amp import autocast as legacy_autocast
        autocast_ctx = legacy_autocast(enabled=amp)

    saved_files: list[str] = []
    skipped_files: list[str] = []

    torch.set_grad_enabled(False)

    with torch.no_grad():
        for idx, (x, _y_unused) in enumerate(tqdm(test_loader, desc="🚀 Running FMM predictions")):
            src_path = file_paths[idx]
            filename = os.path.basename(src_path)
            output_path = os.path.join(output_dir, filename)

            if os.path.exists(output_path):
                logger.info(f"[SKIP] Already exists: {output_path}")
                skipped_files.append(output_path)
                continue

            x = x.to(dev, non_blocking=True)
            x_cond = select_inputs(x, input_case, keep_two_channels)

            if x_cond.size(1) != cond_channels:
                raise RuntimeError(
                    f"Post-selection cond channels {x_cond.size(1)} != expected {cond_channels} at idx={idx}"
                )

            if tuple(x_cond.shape[-3:]) != (D, H, W):
                raise ValueError(
                    f"Input spatial {tuple(x_cond.shape[-3:])} != expected {(D,H,W)} "
                    f"at idx={idx} ({src_path})"
                )

            preds = []

            for i in range(0, x_cond.shape[0], batch_size):
                c_batch = x_cond[i: i + batch_size]

                with autocast_ctx:
                    y_batch = model.reconstruct(
                        c_batch,
                        n_sampling_steps=n_sampling_steps,
                    )

                preds.append(y_batch.float().cpu().numpy())

            y_pred = np.concatenate(preds, axis=0)

            if y_pred.ndim == 5 and y_pred.shape[1] == 1:
                y_pred = np.squeeze(y_pred, axis=1)

            if y_pred.ndim != 4:
                raise RuntimeError(f"Expected y_pred shape (B,D,H,W), got {y_pred.shape}")

            if y_pred.shape[0] != x_cond.shape[0]:
                raise RuntimeError(
                    f"Prediction batch mismatch: y_pred.shape[0]={y_pred.shape[0]} "
                    f"vs x_cond.shape[0]={x_cond.shape[0]} at idx={idx}"
                )

            pred_i = y_pred[0]

            with h5py.File(output_path, "w") as f_out:
                f_out.create_dataset("prediction", data=pred_i, compression="gzip")

                f_out.attrs["source_file"] = src_path
                f_out.attrs["model_path"] = model_path
                f_out.attrs["model_class"] = model.__class__.__name__
                f_out.attrs["amp"] = bool(amp)

                f_out.attrs["input_case"] = str(input_case)
                f_out.attrs["keep_two_channels"] = bool(keep_two_channels)
                f_out.attrs["cond_channels"] = int(cond_channels)
                f_out.attrs["dm_channels"] = int(dm_channels)

                f_out.attrs["latent_img_channels"] = int(latent_img_channels)
                f_out.attrs["unet_base_channels"] = int(unet_base_channels)
                f_out.attrs["unet_time_dim"] = int(unet_time_dim)
                f_out.attrs["n_sampling_steps"] = int(n_sampling_steps)

                f_out.attrs["sample_fraction_files_only"] = float(sample_fraction)
                f_out.attrs["sample_seed"] = int(sample_seed)

                f_out.attrs["normalization_mode"] = str(normalization_cfg["mode"])
                f_out.attrs["normalize_input"] = bool(normalization_cfg["normalize_input"])
                f_out.attrs["normalize_target"] = bool(normalization_cfg["normalize_target"])
                f_out.attrs["eps"] = float(normalization_cfg["eps"])

                f_out.attrs["prediction_space"] = str(prediction_space)

                f_out.attrs["batch_index"] = int(idx)
                f_out.attrs["batch_pos"] = 0
                f_out.attrs["global_sample_index"] = int(idx)

            saved_files.append(output_path)

    logger.info("====== FMM Inference Summary ======")
    logger.info(f"Saved files   : {len(saved_files)}")
    logger.info(f"Skipped files : {len(skipped_files)}")
    logger.info(f"Output dir    : {output_dir}")

    if saved_files:
        logger.info("Saved first 5: " + ", ".join(os.path.basename(p) for p in saved_files[:5]))


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Flow Matching CondCosmoFlow inference on A-SIM test split."
    )

    parser.add_argument("--yaml_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)

    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--amp", action="store_true")

    parser.add_argument(
        "--sample_fraction",
        type=float,
        default=1.0,
        help="Fraction (0,1] of TEST files to run.",
    )
    parser.add_argument("--sample_seed", type=int, default=42)

    parser.add_argument("--input_case", type=str, choices=["both", "ch1", "ch2"], default="both")
    parser.add_argument("--keep_two_channels", action="store_true")

    parser.add_argument(
        "--validate_keys",
        type=str2bool,
        default=True,
        help="Pre-scan HDF5 files to check required keys. Set False to skip.",
    )
    parser.add_argument("--exclude_list", type=str, default=None)
    parser.add_argument("--include_list", type=str, default=None)
    parser.add_argument("--target_field", type=str, choices=["rho", "tscphi"], default="rho")

    parser.add_argument(
        "--normalize_input",
        type=str2bool,
        default=True,
        help="Apply custom input normalization. Should match training.",
    )
    parser.add_argument(
        "--normalize_target",
        type=str2bool,
        default=False,
        help="Apply custom target normalization. Should match training.",
    )
    parser.add_argument("--eps", type=float, default=1e-12)

    # Flow Matching architecture / sampling options
    parser.add_argument("--latent_img_channels", type=int, default=128)
    parser.add_argument("--unet_base_channels", type=int, default=40)
    parser.add_argument("--unet_time_dim", type=int, default=192)
    parser.add_argument("--n_sampling_steps", type=int, default=20)

    parser.add_argument(
        "--prediction_space",
        type=str,
        default="model output space (same as training target normalization)",
    )

    args = parser.parse_args()

    run_prediction(
        yaml_path=args.yaml_path,
        output_dir=args.output_dir,
        model_path=args.model_path,
        device=args.device,
        batch_size=args.batch_size,
        amp=args.amp,
        sample_fraction=args.sample_fraction,
        sample_seed=args.sample_seed,
        input_case=args.input_case,
        keep_two_channels=args.keep_two_channels,
        validate_keys=args.validate_keys,
        target_field=args.target_field,
        exclude_list=args.exclude_list,
        include_list=args.include_list,
        normalize_input=args.normalize_input,
        normalize_target=args.normalize_target,
        eps=args.eps,
        latent_img_channels=args.latent_img_channels,
        unet_base_channels=args.unet_base_channels,
        unet_time_dim=args.unet_time_dim,
        n_sampling_steps=args.n_sampling_steps,
        prediction_space=args.prediction_space,
    )