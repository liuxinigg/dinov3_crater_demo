#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run fixed INSID3 segmentation and raw-DN brightness-range ranking.

This script is the second step of the standalone crater demo workspace.
It uses fixed workspace-relative inputs and fixed INSID3 settings:

1. Read ``data/original/A13_SIVB_center_1024.tif``.
2. Read DINOv3 candidates from ``results/candidate_boxes.csv``.
3. Expand each candidate box by a fixed factor of 2.
4. Segment each expanded patch with the fixed A13 S-IVB INSID3 reference.
5. Remove boundary-touching and tiny components, then retain only the
   component with the highest mean prediction value.
6. Remove empty or very small final masks.
7. Rank retained masks using one metric only:

       brightness_range = max(raw GeoTIFF DN) - min(raw GeoTIFF DN)

8. Save final CSV files, masks, and visualizations in ``results``.

Only ``--gpu`` is configurable from the command line. Model type, reference,
thresholds, ranking metric, inputs, and output paths are fixed below.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any


# =============================================================================
# Fixed workspace-relative paths
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent

CROP_TIF = WORKSPACE_ROOT / "data" / "original" / "A13_SIVB_center_1024.tif"
CANDIDATE_CSV = WORKSPACE_ROOT / "results" / "candidate_boxes.csv"
RESULTS_DIR = WORKSPACE_ROOT / "results"

INSID3_ROOT = WORKSPACE_ROOT / "deps" / "INSID3-main"
REFERENCE_IMAGE = (
    INSID3_ROOT / "references" / "lunar_crater" / "A13SIVB.png"
)
REFERENCE_MASK = (
    INSID3_ROOT / "references" / "lunar_crater" / "A13SIVB_mask.png"
)


# =============================================================================
# Fixed processing settings
# =============================================================================
EXPAND_FACTOR = 2.0
MIN_PATCH_SIZE_PX = 8

MODEL_SIZE = "large"
IMAGE_SIZE = 768
SVD_COMPONENTS = 256
MASK_THRESHOLD = 0.5
BORDER_MARGIN_PX = 3
MIN_COMPONENT_AREA_MODEL_PX = 3
MIN_FINAL_MASK_PIXELS = 10

TOP_N_MONTAGE = 20

MASK_OVERLAY_RGBA = (255, 0, 0, 125)
BOX_COLOR = (255, 255, 0)
RANK_FIRST_COLOR = (255, 0, 0)
RANK_OTHER_COLOR = (0, 0, 0)
RANK_TEXT_BG_COLOR = (255, 255, 255, 225)
RANK_FONT_SIZE = 36
MONTAGE_RANK_FONT_SIZE = 36
BOX_WIDTH = 2


# =============================================================================
# Output paths
# =============================================================================
PATCH_DIR = RESULTS_DIR / "insid3_candidate_patches"
MASK_DIR = RESULTS_DIR / "insid3_final_masks"
PATCH_OVERLAY_DIR = RESULTS_DIR / "insid3_patch_mask_overlays"

ALL_CANDIDATES_CSV = RESULTS_DIR / "insid3_candidates_all.csv"
RANKED_CANDIDATES_CSV = RESULTS_DIR / "brightness_range_ranked_candidates.csv"
FILTERED_MASKS_OVERLAY = RESULTS_DIR / "insid3_filtered_masks_overlay.png"
RANKING_OVERLAY = RESULTS_DIR / "brightness_range_ranking_overlay.png"
RANKED_MONTAGE = RESULTS_DIR / "brightness_range_ranked_montage.png"
SUMMARY_JSON = RESULTS_DIR / "insid3_brightness_range_summary.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fixed INSID3 segmentation and brightness-range ranking."
    )
    parser.add_argument(
        "--gpu",
        default="0",
        help="Physical GPU ID exposed through CUDA_VISIBLE_DEVICES, e.g. 0",
    )
    return parser.parse_args()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")


def require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {label}: {path}")


def reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def robust_uint8(array, p_low: float = 1.0, p_high: float = 99.0):
    import numpy as np

    arr = np.asarray(array, dtype=np.float32)
    valid = np.isfinite(arr)
    valid &= arr > -1e20
    valid &= arr < 1e20

    if not np.any(valid):
        return np.zeros(arr.shape, dtype=np.uint8)

    low, high = np.percentile(arr[valid], [p_low, p_high])
    if high <= low:
        out = np.zeros(arr.shape, dtype=np.uint8)
        out[valid] = 128
        return out

    out = np.clip((arr - low) / (high - low), 0.0, 1.0)
    out[~valid] = 0.0
    return (out * 255.0).astype(np.uint8)


def json_safe(value: Any) -> Any:
    import numpy as np

    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# =============================================================================
# Candidate boxes and patches
# =============================================================================
def read_candidates():
    import numpy as np
    import pandas as pd

    df = pd.read_csv(CANDIDATE_CSV)
    if df.empty:
        raise RuntimeError(f"Candidate CSV is empty: {CANDIDATE_CSV}")

    required = ["x1", "y1", "x2", "y2"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise KeyError(
            f"Missing candidate columns in {CANDIDATE_CSV}: {missing}"
        )

    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    finite = np.isfinite(df[required].to_numpy(dtype=float)).all(axis=1)
    df = df[finite].copy().reset_index(drop=True)

    if df.empty:
        raise RuntimeError("No valid candidate boxes remain.")

    df["orig_x1"] = df[["x1", "x2"]].min(axis=1)
    df["orig_y1"] = df[["y1", "y2"]].min(axis=1)
    df["orig_x2"] = df[["x1", "x2"]].max(axis=1)
    df["orig_y2"] = df[["y1", "y2"]].max(axis=1)

    valid_area = (
        (df["orig_x2"] > df["orig_x1"])
        & (df["orig_y2"] > df["orig_y1"])
    )
    df = df[valid_area].copy().reset_index(drop=True)

    if df.empty:
        raise RuntimeError("No positive-area candidate boxes remain.")

    if "candidate_id" not in df.columns:
        df.insert(0, "candidate_id", range(1, len(df) + 1))
    else:
        df["candidate_id"] = pd.to_numeric(
            df["candidate_id"], errors="coerce"
        )
        fallback = pd.Series(range(1, len(df) + 1), index=df.index)
        df["candidate_id"] = df["candidate_id"].fillna(fallback).astype(int)

    return df


def expand_and_clip_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    x1, x2 = sorted([float(x1), float(x2)])
    y1, y2 = sorted([float(y1), float(y2)])

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    original_width = x2 - x1
    original_height = y2 - y1

    expanded_width = max(original_width * EXPAND_FACTOR, MIN_PATCH_SIZE_PX)
    expanded_height = max(original_height * EXPAND_FACTOR, MIN_PATCH_SIZE_PX)

    requested_x1 = center_x - expanded_width / 2.0
    requested_y1 = center_y - expanded_height / 2.0
    requested_x2 = center_x + expanded_width / 2.0
    requested_y2 = center_y + expanded_height / 2.0

    clip_x1 = max(0, int(math.floor(requested_x1)))
    clip_y1 = max(0, int(math.floor(requested_y1)))
    clip_x2 = min(image_width, int(math.ceil(requested_x2)))
    clip_y2 = min(image_height, int(math.ceil(requested_y2)))

    if clip_x2 <= clip_x1 or clip_y2 <= clip_y1:
        raise ValueError("Expanded candidate box is outside the image.")

    return {
        "center_x": center_x,
        "center_y": center_y,
        "expanded_x1": requested_x1,
        "expanded_y1": requested_y1,
        "expanded_x2": requested_x2,
        "expanded_y2": requested_y2,
        "clip_x1": clip_x1,
        "clip_y1": clip_y1,
        "clip_x2": clip_x2,
        "clip_y2": clip_y2,
        "clip_width_px": clip_x2 - clip_x1,
        "clip_height_px": clip_y2 - clip_y1,
    }


def save_patch_rgb(raw_patch, output_path: Path) -> None:
    from PIL import Image

    patch_u8 = robust_uint8(raw_patch)
    Image.fromarray(patch_u8, mode="L").convert("RGB").save(output_path)


# =============================================================================
# Fixed INSID3 model and mask filtering
# =============================================================================
def validate_reference_pair() -> None:
    import numpy as np
    from PIL import Image

    require_file(REFERENCE_IMAGE, "INSID3 reference image")
    require_file(REFERENCE_MASK, "INSID3 reference mask")

    with Image.open(REFERENCE_IMAGE) as image:
        image_size = image.size
        image.verify()

    with Image.open(REFERENCE_MASK) as mask_image:
        mask = np.asarray(mask_image.convert("L"))
        mask_size = mask_image.size

    if image_size != mask_size:
        raise ValueError(
            f"Reference image and mask sizes differ: {image_size} vs {mask_size}"
        )

    foreground_pixels = int(np.count_nonzero(mask > 127))
    if foreground_pixels == 0:
        raise ValueError(f"Reference mask has no foreground: {REFERENCE_MASK}")

    print("Reference image:", REFERENCE_IMAGE)
    print("Reference mask :", REFERENCE_MASK)
    print("Reference size :", image_size)
    print("Foreground px  :", foreground_pixels)


def build_model():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("[WARN] CUDA is unavailable; INSID3 will run on CPU.")

    validate_reference_pair()

    if str(INSID3_ROOT) not in sys.path:
        sys.path.insert(0, str(INSID3_ROOT))

    from models import build_insid3

    model = build_insid3(
        model_size=MODEL_SIZE,
        image_size=IMAGE_SIZE,
        svd_components=SVD_COMPONENTS,
        device=device,
    )
    model.eval()

    print("INSID3 model size:", MODEL_SIZE)
    print("INSID3 image size:", IMAGE_SIZE)
    print("SVD components   :", SVD_COMPONENTS)
    print("Device           :", device)
    return model, device


def prediction_to_numpy(prediction):
    import numpy as np

    try:
        import torch

        if isinstance(prediction, torch.Tensor):
            prediction = prediction.detach().float().cpu().numpy()
    except Exception:
        pass

    prediction = np.asarray(prediction, dtype=np.float32).squeeze()
    if prediction.ndim != 2:
        raise ValueError(
            f"Expected a 2-D INSID3 prediction, got {prediction.shape}"
        )
    return prediction


def touches_boundary(component, margin: int) -> bool:
    margin = max(0, int(margin))
    if not component.any():
        return False

    height, width = component.shape
    return bool(
        component[: margin + 1, :].any()
        or component[max(0, height - margin - 1) :, :].any()
        or component[:, : margin + 1].any()
        or component[:, max(0, width - margin - 1) :].any()
    )


def filter_prediction(prediction):
    """Retain the highest-mean valid connected component only."""
    import numpy as np
    from scipy import ndimage as ndi

    raw_mask = np.asarray(prediction, dtype=np.float32) > MASK_THRESHOLD
    labels, component_count = ndi.label(
        raw_mask,
        structure=np.ones((3, 3), dtype=np.uint8),
    )

    accepted: list[tuple[float, int, Any]] = []

    for label_id in range(1, component_count + 1):
        component = labels == label_id
        area = int(component.sum())

        if touches_boundary(component, BORDER_MARGIN_PX):
            continue
        if area < MIN_COMPONENT_AREA_MODEL_PX:
            continue

        values = prediction[component]
        mean_prediction = (
            float(values.mean()) if values.size else float("nan")
        )
        if math.isfinite(mean_prediction):
            accepted.append((mean_prediction, area, component))

    if not accepted:
        return np.zeros_like(raw_mask, dtype=bool), "empty_after_component_filter"

    accepted.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return accepted[0][2], "retained_highest_mean_component"

def resize_mask(mask_model, width: int, height: int):
    import numpy as np
    from PIL import Image

    mask_u8 = np.asarray(mask_model, dtype=np.uint8) * 255
    resized = Image.fromarray(mask_u8, mode="L").resize(
        (int(width), int(height)),
        Image.Resampling.NEAREST,
    )
    return np.asarray(resized) > 127


def save_mask(mask_bool, path: Path) -> None:
    import numpy as np
    from PIL import Image

    Image.fromarray(
        np.asarray(mask_bool, dtype=np.uint8) * 255,
        mode="L",
    ).save(path)


# =============================================================================
# Single ranking metric: raw-DN range
# =============================================================================
def calculate_brightness_range(raw_patch, mask_bool, nodata):
    import numpy as np

    raw = np.asarray(raw_patch, dtype=np.float64)
    valid = np.asarray(mask_bool, dtype=bool).copy()
    valid &= np.isfinite(raw)
    valid &= raw > -1e20
    valid &= raw < 1e20

    if nodata is not None and math.isfinite(float(nodata)):
        valid &= raw != float(nodata)

    values = raw[valid]
    if values.size == 0:
        return 0, float("nan")

    return int(values.size), float(values.max() - values.min())


def project_mask(full_mask, native_mask, clip: dict[str, Any]) -> None:
    import numpy as np

    x1 = int(clip["clip_x1"])
    y1 = int(clip["clip_y1"])
    x2 = int(clip["clip_x2"])
    y2 = int(clip["clip_y2"])

    region = full_mask[y1:y2, x1:x2]
    np.maximum(
        region,
        np.asarray(native_mask, dtype=np.uint8) * 255,
        out=region,
    )


# =============================================================================
# Visualizations
# =============================================================================
def save_patch_overlay(
    patch_path: Path,
    native_mask,
    candidate,
    clip: dict[str, Any],
    output_path: Path,
) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    base = Image.open(patch_path).convert("RGBA")
    mask = np.asarray(native_mask, dtype=bool)

    overlay_array = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay_array[mask] = MASK_OVERLAY_RGBA
    output = Image.alpha_composite(
        base,
        Image.fromarray(overlay_array, mode="RGBA"),
    )

    draw = ImageDraw.Draw(output)
    x1 = float(candidate["orig_x1"]) - int(clip["clip_x1"])
    y1 = float(candidate["orig_y1"]) - int(clip["clip_y1"])
    x2 = float(candidate["orig_x2"]) - int(clip["clip_x1"])
    y2 = float(candidate["orig_y2"]) - int(clip["clip_y1"])
    draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=BOX_WIDTH)

    output.convert("RGB").save(output_path)


def load_rank_font(size: int):
    from PIL import ImageFont

    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for font_path in candidates:
        if font_path.is_file():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def draw_rank_label(
    draw,
    x: int,
    y: int,
    label: str,
    font,
    color,
    background=None,
    bold: bool = False,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), label, font=font)
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top

    if background is not None:
        padding = 4
        draw.rounded_rectangle(
            [
                x - padding,
                y - padding,
                x + width + padding,
                y + height + padding,
            ],
            radius=4,
            fill=background,
        )

    draw_x = x - left
    draw_y = y - top

    offsets = [(0, 0), (1, 0), (0, 1), (1, 1)] if bold else [(0, 0)]
    for dx, dy in offsets:
        draw.text((draw_x + dx, draw_y + dy), label, fill=color, font=font)

    return width, height


def save_full_overlay(crop_raw, full_mask, ranked_df, output_path: Path, ranks: bool):
    import numpy as np
    from PIL import Image, ImageDraw

    base = Image.fromarray(robust_uint8(crop_raw), mode="L").convert("RGBA")
    mask = np.asarray(full_mask) > 0

    overlay_array = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    overlay_array[mask] = MASK_OVERLAY_RGBA
    output = Image.alpha_composite(
        base,
        Image.fromarray(overlay_array, mode="RGBA"),
    )

    draw = ImageDraw.Draw(output)
    font = load_rank_font(RANK_FONT_SIZE)
    total = int(len(ranked_df))

    for _, row in ranked_df.iterrows():
        x1 = float(row["orig_x1"])
        y1 = float(row["orig_y1"])
        x2 = float(row["orig_x2"])
        y2 = float(row["orig_y2"])
        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=BOX_WIDTH)

        if not ranks:
            continue

        rank = int(row["brightness_range_rank"])
        label = f"#{rank}/{total}"
        color = RANK_FIRST_COLOR if rank == 1 else RANK_OTHER_COLOR
        bold = rank == 1

        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        text_x = max(0, min(int(round(x1)), output.width - text_width - 8))
        text_y = int(round(y1)) - text_height - 10
        if text_y < 0:
            text_y = int(round(y2)) + 4
        text_y = max(0, min(text_y, output.height - text_height - 8))

        draw_rank_label(
            draw,
            text_x,
            text_y,
            label,
            font,
            color,
            background=RANK_TEXT_BG_COLOR,
            bold=bold,
        )

    output.convert("RGB").save(output_path)


def save_ranked_montage(ranked_df) -> int:
    from PIL import Image, ImageDraw

    if ranked_df.empty:
        canvas = Image.new("RGB", (720, 180), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (20, 70),
            "No retained INSID3 masks are available.",
            fill=(0, 0, 0),
        )
        canvas.save(RANKED_MONTAGE)
        return 0

    rows = ranked_df.head(TOP_N_MONTAGE)
    count = len(rows)
    columns = min(4, count)
    grid_rows = int(math.ceil(count / columns))

    cell_width = 300
    cell_height = 345
    image_box = 280
    margin = 10

    canvas = Image.new(
        "RGB",
        (columns * cell_width, grid_rows * cell_height),
        (245, 245, 245),
    )
    draw = ImageDraw.Draw(canvas)
    font = load_rank_font(MONTAGE_RANK_FONT_SIZE)
    total = int(len(ranked_df))

    for index, (_, row) in enumerate(rows.iterrows()):
        column = index % columns
        grid_row = index // columns
        left = column * cell_width
        top = grid_row * cell_height

        overlay_path = Path(str(row["patch_mask_overlay_path"]))
        if overlay_path.is_file():
            panel = Image.open(overlay_path).convert("RGB")
            panel.thumbnail((image_box, image_box), Image.Resampling.LANCZOS)
            panel_x = left + (cell_width - panel.width) // 2
            panel_y = top + margin
            canvas.paste(panel, (panel_x, panel_y))

        rank = int(row["brightness_range_rank"])
        label = f"#{rank}/{total}"
        color = RANK_FIRST_COLOR if rank == 1 else RANK_OTHER_COLOR
        bold = rank == 1

        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_x = left + (cell_width - text_width) // 2
        text_y = top + image_box + 18

        draw_rank_label(
            draw,
            text_x,
            text_y,
            label,
            font,
            color,
            bold=bold,
        )

        draw.rectangle(
            [left, top, left + cell_width - 1, top + cell_height - 1],
            outline=(180, 180, 180),
            width=1,
        )

    canvas.save(RANKED_MONTAGE)
    return count


# =============================================================================
# Main processing
# =============================================================================
def run() -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import rasterio
    import torch
    from rasterio.windows import Window

    require_file(CROP_TIF, "example GeoTIFF")
    require_file(CANDIDATE_CSV, "DINOv3 candidate CSV")
    require_dir(INSID3_ROOT, "INSID3 repository")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reset_directory(PATCH_DIR)
    reset_directory(MASK_DIR)
    reset_directory(PATCH_OVERLAY_DIR)

    candidates = read_candidates()

    with rasterio.open(CROP_TIF) as source:
        crop_raw = source.read(1)
        image_width = int(source.width)
        image_height = int(source.height)
        nodata = source.nodata

    model, device = build_model()

    print("=" * 88)
    print("INSID3 segmentation and brightness-range ranking")
    print("=" * 88)
    print("Input image   :", CROP_TIF)
    print("Candidate CSV :", CANDIDATE_CSV)
    print("Candidates    :", len(candidates))
    print("Expand factor :", EXPAND_FACTOR)
    print("Ranking metric: max(raw DN) - min(raw DN)")

    full_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    records: list[dict[str, Any]] = []

    with rasterio.open(CROP_TIF) as source:
        for sequence, (_, candidate) in enumerate(candidates.iterrows(), start=1):
            candidate_id = int(candidate["candidate_id"])
            print(f"[{sequence:04d}/{len(candidates):04d}] candidate {candidate_id}")

            record = {
                "candidate_id": candidate_id,
                "orig_x1": float(candidate["orig_x1"]),
                "orig_y1": float(candidate["orig_y1"]),
                "orig_x2": float(candidate["orig_x2"]),
                "orig_y2": float(candidate["orig_y2"]),
            }

            try:
                clip = expand_and_clip_box(
                    record["orig_x1"],
                    record["orig_y1"],
                    record["orig_x2"],
                    record["orig_y2"],
                    image_width,
                    image_height,
                )
                record.update(clip)

                raw_patch = source.read(
                    1,
                    window=Window(
                        clip["clip_x1"],
                        clip["clip_y1"],
                        clip["clip_width_px"],
                        clip["clip_height_px"],
                    ),
                )

                stem = f"candidate_{candidate_id:04d}"
                patch_path = PATCH_DIR / f"{stem}_expanded.png"
                mask_path = MASK_DIR / f"{stem}_insid3_final_mask.png"
                overlay_path = PATCH_OVERLAY_DIR / f"{stem}_mask_overlay.png"

                save_patch_rgb(raw_patch, patch_path)

                # Set both reference and target for every patch. This is required
                # by the local INSID3 implementation before segment() is called.
                model.set_reference(str(REFERENCE_IMAGE), str(REFERENCE_MASK))
                model.set_target(str(patch_path))
                with torch.no_grad():
                    prediction = model.segment()

                model_mask, mask_filter_status = filter_prediction(
                    prediction_to_numpy(prediction)
                )
                native_mask = resize_mask(
                    model_mask,
                    clip["clip_width_px"],
                    clip["clip_height_px"],
                )

                native_area = int(native_mask.sum())
                if native_area == 0:
                    status = "rejected_empty_mask"
                elif native_area < MIN_FINAL_MASK_PIXELS:
                    native_mask[:] = False
                    status = "rejected_small_mask"
                else:
                    status = "retained"

                valid_pixel_count, brightness_range = calculate_brightness_range(
                    raw_patch,
                    native_mask,
                    nodata,
                )

                if status == "retained" and valid_pixel_count < MIN_FINAL_MASK_PIXELS:
                    native_mask[:] = False
                    valid_pixel_count = 0
                    brightness_range = float("nan")
                    status = "rejected_small_valid_dn_mask"

                save_mask(native_mask, mask_path)
                save_patch_overlay(
                    patch_path,
                    native_mask,
                    candidate,
                    clip,
                    overlay_path,
                )

                if status == "retained":
                    project_mask(full_mask, native_mask, clip)

                record.update(
                    {
                        "mask_filter_status": mask_filter_status,
                        "status": status,
                        "final_mask_area_px": int(native_mask.sum()),
                        "valid_mask_dn_pixels": int(valid_pixel_count),
                        "mask_internal_brightness_range": brightness_range,
                        "expanded_patch_path": str(patch_path),
                        "final_mask_path": str(mask_path),
                        "patch_mask_overlay_path": str(overlay_path),
                        "error": "",
                    }
                )

                range_text = (
                    f"{brightness_range:.6g}"
                    if math.isfinite(brightness_range)
                    else "nan"
                )
                print(
                    f"    status={status} mask_px={int(native_mask.sum())} "
                    f"range={range_text}"
                )

            except Exception as error:
                traceback.print_exc()
                record.update(
                    {
                        "mask_filter_status": "failed",
                        "status": "failed",
                        "final_mask_area_px": 0,
                        "valid_mask_dn_pixels": 0,
                        "mask_internal_brightness_range": float("nan"),
                        "expanded_patch_path": "",
                        "final_mask_path": "",
                        "patch_mask_overlay_path": "",
                        "error": str(error),
                    }
                )
                print("    FAILED:", error)

            records.append(record)

    all_candidates = pd.DataFrame(records)
    all_candidates.to_csv(ALL_CANDIDATES_CSV, index=False)

    ranked = all_candidates[
        (all_candidates["status"] == "retained")
        & pd.to_numeric(
            all_candidates["mask_internal_brightness_range"],
            errors="coerce",
        ).notna()
    ].copy()

    ranked["mask_internal_brightness_range"] = pd.to_numeric(
        ranked["mask_internal_brightness_range"],
        errors="coerce",
    )
    ranked = ranked.sort_values(
        ["mask_internal_brightness_range", "candidate_id"],
        ascending=[False, True],
    ).reset_index(drop=True)
    ranked.insert(0, "brightness_range_rank", range(1, len(ranked) + 1))
    ranked.to_csv(RANKED_CANDIDATES_CSV, index=False)

    save_full_overlay(
        crop_raw,
        full_mask,
        ranked,
        FILTERED_MASKS_OVERLAY,
        ranks=False,
    )
    save_full_overlay(
        crop_raw,
        full_mask,
        ranked,
        RANKING_OVERLAY,
        ranks=True,
    )
    montage_count = save_ranked_montage(ranked)

    summary = {
        "inputs": {
            "crop_tif": CROP_TIF,
            "candidate_csv": CANDIDATE_CSV,
            "insid3_root": INSID3_ROOT,
            "reference_image": REFERENCE_IMAGE,
            "reference_mask": REFERENCE_MASK,
        },
        "fixed_settings": {
            "model_size": MODEL_SIZE,
            "image_size": IMAGE_SIZE,
            "svd_components": SVD_COMPONENTS,
            "device": device,
            "expand_factor": EXPAND_FACTOR,
            "mask_threshold": MASK_THRESHOLD,
            "border_margin_px": BORDER_MARGIN_PX,
            "min_component_area_model_px": MIN_COMPONENT_AREA_MODEL_PX,
            "min_final_mask_pixels": MIN_FINAL_MASK_PIXELS,
            "ranking_metric": "mask_internal_brightness_range",
            "ranking_definition": "max(raw GeoTIFF DN in final mask) - min(raw GeoTIFF DN in final mask)",
        },
        "counts": {
            "input_candidates": int(len(candidates)),
            "retained_candidates": int(len(ranked)),
            "failed_candidates": int((all_candidates["status"] == "failed").sum()),
            "montage_candidates": int(montage_count),
        },
        "outputs": {
            "all_candidates_csv": ALL_CANDIDATES_CSV,
            "ranked_candidates_csv": RANKED_CANDIDATES_CSV,
            "filtered_masks_overlay": FILTERED_MASKS_OVERLAY,
            "ranking_overlay": RANKING_OVERLAY,
            "ranked_montage": RANKED_MONTAGE,
            "patch_directory": PATCH_DIR,
            "mask_directory": MASK_DIR,
            "patch_overlay_directory": PATCH_OVERLAY_DIR,
        },
    }

    SUMMARY_JSON.write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()

    # CUDA visibility must be set before torch is imported in run().
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    summary = run()

    print("\n" + "=" * 88)
    print("Finished")
    print("=" * 88)
    for name, value in summary["counts"].items():
        print(f"{name}: {value}")
    print("\nOutputs")
    for name, value in summary["outputs"].items():
        print(f"{name}: {value}")
    print("summary_json:", SUMMARY_JSON)
    print("=" * 88)


if __name__ == "__main__":
    main()