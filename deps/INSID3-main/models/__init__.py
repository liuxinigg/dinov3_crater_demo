"""Model construction utilities for INSID3.

Customized for Xin Liu's local INSID3 deployment.

Supported local weights under ``pretrain/``:

  HF-folder checkpoints:
    - pretrain/dinov3-vits16-pretrain-lvd1689m/
    - pretrain/dinov3-vitb16-pretrain-lvd1689m/

  DINOv3 torch-hub .pth checkpoints:
    - pretrain/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth  # default large
    - pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth
    - pretrain/dinov3_vit7b16_pretrain_sat493m-a6675841.pth

Notes:
  1. Folder checkpoints are loaded through Hugging Face Transformers and wrapped
     to expose ``get_intermediate_layers(..., reshape=True)``, which is the API
     expected by INSID3.
  2. .pth checkpoints are loaded through the official DINOv3 torch-hub code.
  3. For offline servers, set DINOV3_REPO to a local clone of
     https://github.com/facebookresearch/dinov3, for example:
       export DINOV3_REPO=/inspur-raid6/data_storage/liuxin/DINOv3-detection/dinov3
"""

from __future__ import annotations

import os
import math
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn

from models.insid3 import INSID3


# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_PRETRAIN_DIR = _PROJECT_ROOT / "pretrain"

# Change this by environment variable if your local DINOv3 repo is elsewhere:
#   export DINOV3_REPO=/path/to/facebookresearch/dinov3
_DEFAULT_DINOV3_REPO = Path("/inspur-raid6/data_storage/liuxin/DINOv3-detection/dinov3")


# -----------------------------------------------------------------------------
# Model aliases and default checkpoints
# -----------------------------------------------------------------------------

_MODEL_ALIASES = {
    "s": "small",
    "small": "small",
    "vits": "small",
    "vits16": "small",
    "vit_s": "small",
    "vit_s16": "small",
    "dinov3_vits16": "small",

    "b": "base",
    "base": "base",
    "vitb": "base",
    "vitb16": "base",
    "vit_b": "base",
    "vit_b16": "base",
    "dinov3_vitb16": "base",

    "l": "large_sat493m",
    "large": "large_sat493m",
    "large_sat": "large_sat493m",
    "large_sat493m": "large_sat493m",
    "vitl": "large_sat493m",
    "vitl16": "large_sat493m",
    "vit_l": "large_sat493m",
    "vit_l16": "large_sat493m",
    "dinov3_vitl16": "large_sat493m",

    "large_lvd": "large_lvd1689m",
    "large_lvd1689m": "large_lvd1689m",
    "vitl16_lvd": "large_lvd1689m",

    "7b": "vit7b_sat493m",
    "vit7b": "vit7b_sat493m",
    "vit7b16": "vit7b_sat493m",
    "giant": "vit7b_sat493m",
    "vit_7b": "vit7b_sat493m",
    "vit_7b16": "vit7b_sat493m",
    "dinov3_vit7b16": "vit7b_sat493m",
}

_HUB_NAMES = {
    "small": "dinov3_vits16",
    "base": "dinov3_vitb16",
    "large_sat493m": "dinov3_vitl16",
    "large_lvd1689m": "dinov3_vitl16",
    "vit7b_sat493m": "dinov3_vit7b16",
}

_DEFAULT_WEIGHTS = {
    # Your current small/base checkpoints are Hugging Face folders.
    "small": _PRETRAIN_DIR / "dinov3-vits16-pretrain-lvd1689m",
    "base": _PRETRAIN_DIR / "dinov3-vitb16-pretrain-lvd1689m",

    # User-requested default large checkpoint: SAT493M .pth.
    "large_sat493m": _PRETRAIN_DIR / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",

    # Optional local Large LVD checkpoint.
    "large_lvd1689m": _PRETRAIN_DIR / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",

    # Optional 7B SAT checkpoint. This is very memory-hungry.
    "vit7b_sat493m": _PRETRAIN_DIR / "dinov3_vit7b16_pretrain_sat493m-a6675841.pth",
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _canonical_model_size(model_size: str) -> str:
    key = str(model_size).lower().strip().replace("-", "_")
    if key not in _MODEL_ALIASES:
        valid = ", ".join(sorted(set(_MODEL_ALIASES)))
        raise ValueError(f"Unsupported model_size={model_size!r}. Valid aliases: {valid}")
    return _MODEL_ALIASES[key]


def _resolve_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (_PROJECT_ROOT / p).resolve()
    return p


def _check_weight_path(path: Path, model_key: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Weight path for model_key={model_key!r} does not exist:\n"
            f"  {path}\n"
            f"Please check your pretrain/ directory or pass weights_path=..."
        )

    if path.is_dir():
        has_hf_files = (path / "config.json").exists() and (
            (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()
        )
        if not has_hf_files:
            raise FileNotFoundError(
                f"Directory checkpoint does not look like a Hugging Face checkpoint:\n"
                f"  {path}\n"
                f"Expected config.json + model.safetensors or pytorch_model.bin."
            )

    elif path.suffix not in {".pth", ".pt", ".safetensors", ".bin"}:
        raise ValueError(
            f"Unsupported checkpoint suffix for {path}. "
            f"Use a HF folder, .pth/.pt, .safetensors, or .bin."
        )


def _get_dinov3_repo(dinov3_repo: str | os.PathLike[str] | None = None) -> str:
    repo = dinov3_repo or os.environ.get("DINOV3_REPO") or str(_DEFAULT_DINOV3_REPO)
    repo_path = Path(repo).expanduser()
    if repo_path.exists():
        return str(repo_path.resolve())

    # Fall back to the online torch-hub repo name. This only works if the server
    # can access GitHub or already has a torch hub cache.
    return "facebookresearch/dinov3"


# -----------------------------------------------------------------------------
# Hugging Face folder wrapper
# -----------------------------------------------------------------------------

class _HFDINOv3ViTEncoder(nn.Module):
    """Wrap a Hugging Face DINOv3 ViT model with DINOv3 torch-hub-like API.

    INSID3 calls:
        encoder.get_intermediate_layers(x, n=1, reshape=True)[0]

    Hugging Face DINOv3 returns sequence tokens:
        [CLS] + register tokens + patch tokens

    This wrapper removes CLS/register tokens and reshapes patch tokens to:
        B, C, H/patch, W/patch
    """

    def __init__(self, checkpoint_dir: str | os.PathLike[str], local_files_only: bool = True):
        super().__init__()
        try:
            from transformers import AutoModel
        except Exception as exc:  # pragma: no cover - runtime environment issue
            raise ImportError(
                "Loading folder checkpoints requires Hugging Face Transformers.\n"
                "Install or upgrade it inside dinov3-detection, for example:\n"
                "  python -m pip install -U transformers safetensors"
            ) from exc

        self.checkpoint_dir = str(Path(checkpoint_dir).expanduser().resolve())
        self.model = AutoModel.from_pretrained(
            self.checkpoint_dir,
            local_files_only=local_files_only,
        )
        self.model.eval()
        self.config = self.model.config

    def forward(self, pixel_values: torch.Tensor) -> Any:
        return self.model(pixel_values=pixel_values, return_dict=True)

    @staticmethod
    def _select_hidden_states(hidden_states: Iterable[torch.Tensor], n: int | Iterable[int]):
        hs = list(hidden_states)
        if isinstance(n, int):
            if n <= 0:
                raise ValueError(f"n must be positive, got {n}")
            return hs[-n:]
        return [hs[i] for i in n]

    def _patch_grid(self, x: torch.Tensor, num_patch_tokens: int) -> tuple[int, int]:
        patch_size = getattr(self.config, "patch_size", 16)
        if isinstance(patch_size, (tuple, list)):
            ph, pw = int(patch_size[0]), int(patch_size[1])
        else:
            ph = pw = int(patch_size)

        h = int(x.shape[-2] // ph)
        w = int(x.shape[-1] // pw)

        if h * w != num_patch_tokens:
            # Fallback for unusual processor/config combinations.
            side = int(math.sqrt(num_patch_tokens))
            if side * side != num_patch_tokens:
                raise RuntimeError(
                    f"Cannot reshape {num_patch_tokens} patch tokens into a grid. "
                    f"Input={tuple(x.shape)}, patch_size={patch_size}."
                )
            h = w = side
        return h, w

    @torch.no_grad()
    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: int | Iterable[int] = 1,
        reshape: bool = True,
        **_: Any,
    ) -> tuple[torch.Tensor, ...]:
        outputs = self.model(
            pixel_values=x,
            output_hidden_states=True,
            return_dict=True,
        )

        if outputs.hidden_states is None:
            raise RuntimeError("Hugging Face DINOv3 did not return hidden_states.")

        selected = self._select_hidden_states(outputs.hidden_states, n)
        out = []

        for hs in selected:
            if hs.ndim == 4:
                # Some backbone variants already return B,C,H,W.
                feat = hs if reshape else hs.flatten(2).transpose(1, 2)
                out.append(feat.contiguous())
                continue

            if hs.ndim != 3:
                raise RuntimeError(f"Unexpected hidden_state shape: {tuple(hs.shape)}")

            # HF DINOv3 ViT token layout:
            #   token 0: CLS
            #   next num_register_tokens: register tokens
            #   remaining: patch tokens
            num_register_tokens = int(getattr(self.config, "num_register_tokens", 0))
            patch_tokens = hs[:, 1 + num_register_tokens :, :]

            if not reshape:
                out.append(patch_tokens.contiguous())
                continue

            h, w = self._patch_grid(x, patch_tokens.shape[1])
            feat = patch_tokens.transpose(1, 2).reshape(x.shape[0], patch_tokens.shape[-1], h, w)
            out.append(feat.contiguous())

        return tuple(out)


# -----------------------------------------------------------------------------
# Encoder builders
# -----------------------------------------------------------------------------

def _build_hf_encoder(
    checkpoint: Path,
    *,
    local_files_only: bool = True,
) -> nn.Module:
    # If the user passes .../model.safetensors, use its parent folder because
    # AutoModel.from_pretrained expects the folder containing config.json.
    if checkpoint.is_file() and checkpoint.name in {"model.safetensors", "pytorch_model.bin"}:
        checkpoint = checkpoint.parent
    return _HFDINOv3ViTEncoder(checkpoint, local_files_only=local_files_only)


def _build_torchhub_encoder(
    model_key: str,
    checkpoint: Path,
    *,
    dinov3_repo: str | os.PathLike[str] | None = None,
) -> nn.Module:
    hub_name = _HUB_NAMES[model_key]
    repo = _get_dinov3_repo(dinov3_repo)

    if Path(repo).expanduser().exists():
        return torch.hub.load(
            repo,
            hub_name,
            source="local",
            weights=str(checkpoint),
        )

    return torch.hub.load(
        repo,
        hub_name,
        weights=str(checkpoint),
    )


def _build_encoder(
    model_size: str = "large",
    *,
    weights_path: str | os.PathLike[str] | None = None,
    dinov3_repo: str | os.PathLike[str] | None = None,
    local_files_only: bool = True,
) -> nn.Module:
    model_key = _canonical_model_size(model_size)
    checkpoint = _resolve_path(weights_path) if weights_path else _DEFAULT_WEIGHTS[model_key]
    _check_weight_path(checkpoint, model_key)

    # HF-folder or explicit HF file.
    if checkpoint.is_dir() or checkpoint.name in {"model.safetensors", "pytorch_model.bin"}:
        return _build_hf_encoder(checkpoint, local_files_only=local_files_only)

    # Official DINOv3 .pth/.pt checkpoint.
    return _build_torchhub_encoder(model_key, checkpoint, dinov3_repo=dinov3_repo)


# -----------------------------------------------------------------------------
# Public INSID3 builders
# -----------------------------------------------------------------------------

def build_insid3(
    *,
    model_size: str = "large",
    image_size: int = 1024,
    svd_components: int = 500,
    tau: float = 0.6,
    merge_threshold: float = 0.2,
    mask_refiner: str = "bilinear",
    resize_to_orig_size: bool = True,
    device: str = "cuda",
    weights_path: str | os.PathLike[str] | None = None,
    dinov3_repo: str | os.PathLike[str] | None = None,
    local_files_only: bool = True,
):
    """Build INSID3 with a local DINOv3 backbone.

    Parameters added relative to the original INSID3:
        weights_path:
            Optional explicit checkpoint path. Can be a HF folder, model.safetensors,
            pytorch_model.bin, .pth, or .pt.
        dinov3_repo:
            Optional local path to facebookresearch/dinov3 for .pth checkpoints.
        local_files_only:
            Used only for HF folder checkpoints.
    """
    encoder = _build_encoder(
        model_size=model_size,
        weights_path=weights_path,
        dinov3_repo=dinov3_repo,
        local_files_only=local_files_only,
    )

    model = INSID3(
        encoder=encoder,
        image_size=image_size,
        svd_components=svd_components,
        tau=tau,
        merge_threshold=merge_threshold,
        mask_refiner=mask_refiner,
        resize_to_orig_size=resize_to_orig_size,
        device=device,
    )

    for param in model.parameters():
        param.requires_grad = False

    return model


def build_insid3_from_args(args):
    return build_insid3(
        model_size=args.model_size,
        image_size=args.image_size,
        svd_components=int(args.svd_comps),
        tau=args.tau,
        merge_threshold=args.merge_thresh,
        mask_refiner="crf" if getattr(args, "crf_mask_refinement", False) else "bilinear",
        resize_to_orig_size=False,
        device=args.device,
        weights_path=getattr(args, "weights_path", None),
        dinov3_repo=getattr(args, "dinov3_repo", None),
        local_files_only=getattr(args, "local_files_only", True),
    )


__all__ = [
    "build_insid3",
    "build_insid3_from_args",
]
