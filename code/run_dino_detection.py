#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run minimal DINOv3 zero-shot detection on an existing 1024 x 1024 tile.

Expected workspace layout
-------------------------
dinov3_crater_demo_workspace2/
├── code/
│   └── this_script.py
├── data/
│   └── original/
│       └── A13_SIVB_center_1024.tif
├── deps/
│   ├── dinov3/
│   └── weights/
│       └── backbones/
│           └── dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
└── results/

The script performs only these operations:
1. Read the existing 1024 x 1024 GeoTIFF tile.
2. Load the fixed DINOv3 ViT-L/16 SAT-493M backbone.
3. Compute the zero-shot feature/brightness anomaly score.
4. Extract and filter candidate boxes.
5. Save candidate_boxes.csv, the red-box overlay, the score map, and run_config.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


# =============================================================================
# Fixed workspace-relative paths
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

INPUT_TIF = WORKSPACE_ROOT / "data" / "original" / "A13_SIVB_center_1024.tif"
DINOV3_REPO = WORKSPACE_ROOT / "deps" / "dinov3"
DINOV3_WEIGHT = (
    WORKSPACE_ROOT
    / "deps"
    / "weights"
    / "backbones"
    / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
)
RESULTS_DIR = WORKSPACE_ROOT / "results"

# Fixed backbone and preprocessing settings.
MODEL_NAME = "dinov3_vitl16"
DINO_INPUT_SIZE = 1024
PATCH_SIZE = 16
DINO_MEAN = (0.430, 0.411, 0.296)
DINO_STD = (0.213, 0.156, 0.143)

# Fixed zero-shot scoring settings.
FEATURE_WEIGHT = 0.5
BRIGHTNESS_WEIGHT = 0.5
PERCENTILE = 90.0
LOCAL_KERNEL_SIZE = 5

# Fixed candidate filtering settings.
MIN_AREA_PATCH = 1
MAX_AREA_PATCH = 480
MIN_BOX_SIZE_PX = 8
MAX_BOX_SIZE_M: Optional[float] = 300.0
MIN_ASPECT_RATIO = 0.25
MAX_ASPECT_RATIO = 4.0

EXPECTED_TILE_SIZE = 1024


@dataclass
class Candidate:
    candidate_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    width_px: int
    height_px: int
    center_x_px: float
    center_y_px: float
    score: float
    area_patch: int
    aspect_ratio: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DINOv3 zero-shot detection on the existing A13 S-IVB tile."
    )
    parser.add_argument(
        "--gpu",
        default="0",
        help="Physical GPU ID exposed through CUDA_VISIBLE_DEVICES, for example 0.",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {label}: {path}")


def robust_uint8(array, p_low: float = 1.0, p_high: float = 99.9):
    import numpy as np

    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)

    if not np.any(finite):
        return np.zeros(array.shape, dtype=np.uint8)

    low, high = np.percentile(array[finite], [p_low, p_high])
    if high <= low:
        high = low + 1.0

    output = np.clip((array - low) / (high - low), 0.0, 1.0)
    output[~finite] = 0.0
    return (output * 255.0).astype(np.uint8)


def raster_array_to_rgb(array):
    """Convert rasterio [bands, height, width] data to an RGB uint8 array."""
    import numpy as np

    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError(f"Expected raster array [bands, height, width], got {array.shape}")

    if array.shape[0] == 1:
        band = robust_uint8(array[0])
        return np.stack([band, band, band], axis=-1)

    channels = [robust_uint8(array[i]) for i in range(min(3, array.shape[0]))]
    while len(channels) < 3:
        channels.append(channels[-1])
    return np.stack(channels[:3], axis=-1)


def normalize_score_map(score, p_low: float, p_high: float):
    import numpy as np

    score = np.asarray(score, dtype=np.float32)
    low, high = np.percentile(score, [p_low, p_high])
    if high <= low:
        high = low + 1.0
    return np.clip((score - low) / (high - low), 0.0, 1.0)


def infer_resolution_m_per_pixel(src) -> Optional[float]:
    """Return projected raster resolution in metres per pixel when available."""
    if src.crs is None or src.transform is None:
        return None

    crs_text = str(src.crs).lower()
    if "degree" in crs_text or "longlat" in crs_text:
        return None

    pixel_x = abs(float(src.transform.a))
    pixel_y = abs(float(src.transform.e))
    if pixel_x <= 0 or pixel_y <= 0:
        return None

    return float((pixel_x + pixel_y) / 2.0)


def run_detection():
    import cv2
    import numpy as np
    import rasterio
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Load input tile")
    print("=" * 80)
    print("Input:", INPUT_TIF)

    with rasterio.open(INPUT_TIF) as src:
        if src.width != EXPECTED_TILE_SIZE or src.height != EXPECTED_TILE_SIZE:
            raise ValueError(
                f"Expected a {EXPECTED_TILE_SIZE} x {EXPECTED_TILE_SIZE} tile, "
                f"but received {src.width} x {src.height}: {INPUT_TIF}"
            )

        raster_array = src.read()
        rgb_array = raster_array_to_rgb(raster_array)
        input_image = Image.fromarray(rgb_array).convert("RGB")
        image_width = int(src.width)
        image_height = int(src.height)
        resolution_m_per_pixel = infer_resolution_m_per_pixel(src)

    print("Size:", f"{image_width} x {image_height}")
    print("Device:", device)

    print("\n" + "=" * 80)
    print("Load fixed DINOv3 backbone")
    print("=" * 80)
    print("Repository:", DINOV3_REPO)
    print("Weight:", DINOV3_WEIGHT)
    print("Model:", MODEL_NAME)

    backbone = torch.hub.load(
        str(DINOV3_REPO),
        MODEL_NAME,
        source="local",
        weights=str(DINOV3_WEIGHT),
    )
    backbone = backbone.to(device).eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((DINO_INPUT_SIZE, DINO_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=DINO_MEAN, std=DINO_STD),
        ]
    )

    model_input = preprocess(input_image).unsqueeze(0).to(device)

    print("\n" + "=" * 80)
    print("Run zero-shot detection")
    print("=" * 80)

    with torch.inference_mode():
        features = backbone.forward_features(model_input)

    if not isinstance(features, dict) or "x_norm_patchtokens" not in features:
        available = list(features.keys()) if isinstance(features, dict) else type(features)
        raise RuntimeError(
            "DINOv3 forward_features did not return x_norm_patchtokens. "
            f"Available output: {available}"
        )

    patch_tokens = features["x_norm_patchtokens"]
    if patch_tokens.ndim != 3:
        raise ValueError(
            f"Expected patch tokens [batch, tokens, channels], got {patch_tokens.shape}"
        )

    _, token_count, channel_count = patch_tokens.shape
    grid_size = int(round(math.sqrt(token_count)))
    if grid_size * grid_size != token_count:
        raise ValueError(f"Cannot reshape {token_count} tokens into a square grid.")

    feature_map = patch_tokens.reshape(1, grid_size, grid_size, channel_count)
    feature_map = F.normalize(feature_map, dim=-1).cpu()

    # Local DINO feature anomaly score.
    local_input = feature_map.permute(0, 3, 1, 2).contiguous()
    local_mean = F.avg_pool2d(
        local_input,
        kernel_size=LOCAL_KERNEL_SIZE,
        stride=1,
        padding=LOCAL_KERNEL_SIZE // 2,
    )
    local_mean = F.normalize(local_mean, dim=1)
    cosine_similarity = (local_input * local_mean).sum(dim=1)
    feature_score = (1.0 - cosine_similarity)[0].numpy()
    feature_score = normalize_score_map(feature_score, 1.0, 99.9)

    # Brightness saliency score.
    gray = np.asarray(input_image.convert("L"), dtype=np.float32) / 255.0
    brightness_score = cv2.resize(
        gray,
        (grid_size, grid_size),
        interpolation=cv2.INTER_AREA,
    )
    brightness_score = normalize_score_map(brightness_score, 5.0, 99.9)

    combined_score = (
        FEATURE_WEIGHT * feature_score + BRIGHTNESS_WEIGHT * brightness_score
    ) / (FEATURE_WEIGHT + BRIGHTNESS_WEIGHT)
    combined_score = np.clip(combined_score, 0.0, 1.0).astype(np.float32)

    threshold = float(np.percentile(combined_score, PERCENTILE))
    patch_mask = (combined_score >= threshold).astype(np.uint8)

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        patch_mask,
        connectivity=8,
    )

    max_box_size_px: Optional[int] = None
    if MAX_BOX_SIZE_M is not None and resolution_m_per_pixel is not None:
        max_box_size_px = int(round(MAX_BOX_SIZE_M / resolution_m_per_pixel))

    candidates: list[Candidate] = []

    for component_id in range(1, component_count):
        patch_x, patch_y, patch_width, patch_height, area_patch = stats[component_id]

        if area_patch < MIN_AREA_PATCH or area_patch > MAX_AREA_PATCH:
            continue

        x1 = int(round(patch_x / grid_size * image_width))
        y1 = int(round(patch_y / grid_size * image_height))
        x2 = int(round((patch_x + patch_width) / grid_size * image_width))
        y2 = int(round((patch_y + patch_height) / grid_size * image_height))

        x1 = max(0, min(x1, image_width))
        y1 = max(0, min(y1, image_height))
        x2 = max(0, min(x2, image_width))
        y2 = max(0, min(y2, image_height))

        width_px = x2 - x1
        height_px = y2 - y1
        if width_px <= 0 or height_px <= 0:
            continue

        box_size = max(width_px, height_px)
        aspect_ratio = width_px / max(height_px, 1)

        if box_size < MIN_BOX_SIZE_PX:
            continue
        if max_box_size_px is not None and box_size > max_box_size_px:
            continue
        if not (MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO):
            continue

        component_mask = labels == component_id
        mean_score = float(combined_score[component_mask].mean())

        candidates.append(
            Candidate(
                candidate_id=len(candidates) + 1,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                width_px=width_px,
                height_px=height_px,
                center_x_px=(x1 + x2) / 2.0,
                center_y_px=(y1 + y2) / 2.0,
                score=mean_score,
                area_patch=int(area_patch),
                aspect_ratio=float(aspect_ratio),
            )
        )

    run_info = {
        "input_tif": str(INPUT_TIF),
        "device": str(device),
        "model_name": MODEL_NAME,
        "dinov3_repo": str(DINOV3_REPO),
        "weight_path": str(DINOV3_WEIGHT),
        "image_width": image_width,
        "image_height": image_height,
        "dino_input_size": DINO_INPUT_SIZE,
        "patch_size": PATCH_SIZE,
        "feature_grid": [grid_size, grid_size],
        "feature_weight": FEATURE_WEIGHT,
        "brightness_weight": BRIGHTNESS_WEIGHT,
        "percentile": PERCENTILE,
        "threshold": threshold,
        "resolution_m_per_pixel": resolution_m_per_pixel,
        "max_box_size_px": max_box_size_px,
        "num_candidates": len(candidates),
    }

    return candidates, input_image, combined_score, run_info


def save_outputs(candidates, input_image, combined_score, run_info) -> None:
    import cv2
    import numpy as np
    import pandas as pd
    from PIL import Image

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    candidate_csv = RESULTS_DIR / "candidate_boxes.csv"
    detection_png = RESULTS_DIR / "detection_result_red_boxes.png"
    score_map_png = RESULTS_DIR / "zero_shot_score_map.png"
    config_json = RESULTS_DIR / "run_config.json"

    rows = [asdict(candidate) for candidate in candidates]
    columns = list(Candidate.__dataclass_fields__.keys())
    pd.DataFrame(rows, columns=columns).to_csv(candidate_csv, index=False)

    overlay = np.asarray(input_image.convert("RGB")).copy()
    for candidate in candidates:
        cv2.rectangle(
            overlay,
            (candidate.x1, candidate.y1),
            (candidate.x2, candidate.y2),
            (255, 0, 0),
            2,
            lineType=cv2.LINE_AA,
        )
    Image.fromarray(overlay).save(detection_png)

    score_map = Image.fromarray(robust_uint8(combined_score, 0.0, 100.0))
    score_map = score_map.resize(input_image.size, Image.Resampling.NEAREST)
    score_map.save(score_map_png)

    run_info["outputs"] = {
        "candidate_csv": str(candidate_csv),
        "detection_overlay": str(detection_png),
        "score_map": str(score_map_png),
    }
    config_json.write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("Outputs")
    print("=" * 80)
    print("Candidates:", len(candidates))
    print("CSV:", candidate_csv)
    print("Red boxes:", detection_png)
    print("Score map:", score_map_png)
    print("Run config:", config_json)


def main() -> None:
    args = parse_args()

    # Set before importing torch in run_detection().
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    require_file(INPUT_TIF, "input tile")
    require_dir(DINOV3_REPO, "local DINOv3 repository")
    require_file(DINOV3_WEIGHT, "fixed DINOv3 SAT-493M weight")

    candidates, input_image, combined_score, run_info = run_detection()
    save_outputs(candidates, input_image, combined_score, run_info)


if __name__ == "__main__":
    main()