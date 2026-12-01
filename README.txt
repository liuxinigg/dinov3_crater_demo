DINOv3-Based Lunar Crater Detection

1. Overview

This project provides a two-stage workflow for detecting and ranking
fresh lunar impact craters.

Stage 1 - DINOv3 candidate detection: Generate candidate bounding boxes
using zero-shot feature and brightness anomaly scores.

Stage 2 - INSID3 segmentation and ranking: Segment candidate regions
using reference-guided segmentation, then rank the retained masks using
the brightness range of the original GeoTIFF data.

2. External Dependencies

The DINOv3 and INSID3 source code, as well as the pretrained model
weights, are not included in this project. Download the repositories and
checkpoint from the sources below, and place them in the specified
directories.

2.1 DINOv3

Official repository: https://github.com/facebookresearch/dinov3

Clone the repository into deps/dinov3:

    git clone https://github.com/facebookresearch/dinov3.git deps/dinov3

This project uses the DINOv3 ViT-L/16 backbone pretrained on the
SAT-493M satellite-imagery dataset.

2.2 INSID3

Official repository: https://github.com/visinf/INSID3

Clone the repository into deps/INSID3-main:

    git clone https://github.com/visinf/INSID3.git deps/INSID3-main

INSID3 is used for reference-guided segmentation of the candidate crater
regions. Follow the official repository instructions for any additional
installation requirements.

2.3 Pretrained DINOv3 Weights

Official DINOv3 model access page:
https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/

Request access to the pretrained weights and follow the download
instructions provided by Meta after approval.

Download the following checkpoint:

    dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

Both processing stages use the SAME checkpoint. Download it once and
place a copy in each of the following two locations:

1.  DINOv3 detection:

    deps/weights/backbones/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

2.  INSID3 segmentation:

    deps/INSID3-main/pretrain/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth

The directories can be created and the checkpoint copied using:

    mkdir -p deps/weights/backbones
    mkdir -p deps/INSID3-main/pretrain

    cp dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
       deps/weights/backbones/

    cp dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth \
       deps/INSID3-main/pretrain/

3. Directory Structure

After downloading the dependencies and placing the checkpoint, the
workspace should have the following structure:

    dinov3_crater_demo_workspace2/
    |
    |-- code/
    |   |-- run_dino_detection.py
    |   |-- run_insid3_segmentation_ranking.py
    |
    |-- data/
    |   |-- original/
    |       |-- A13_SIVB_center_1024.tif
    |
    |-- deps/
    |   |-- dinov3/
    |   |-- INSID3-main/
    |   |   |-- pretrain/
    |   |       |-- dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
    |   |
    |   |-- weights/
    |       |-- backbones/
    |           |-- dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth
    |
    |-- results/
    |
    |-- requirements.txt
    |-- README.txt


4. Input Data

The current scripts use the following input image:

    data/original/A13_SIVB_center_1024.tif

The second stage also requires the INSID3 reference image and mask:

    deps/INSID3-main/references/lunar_crater/A13SIVB.png
    deps/INSID3-main/references/lunar_crater/A13SIVB_mask.png

5. Python Environment

Python dependencies are listed in requirements.txt. Install them in the
active Python environment using:

    pip install -r requirements.txt

A CUDA-enabled PyTorch installation and a compatible NVIDIA GPU are
recommended. Make sure that the installed PyTorch, CUDA runtime, and
NVIDIA driver versions are compatible.

6. Running the Workflow

Run the two scripts sequentially from the code directory.

Stage 1 - DINOv3 candidate detection:

    cd code
    python run_dino_detection.py --gpu 0

This stage reads the input GeoTIFF and generates candidate bounding
boxes.

Main outputs:

    results/candidate_boxes.csv
    results/detection_result_red_boxes.png
    results/zero_shot_score_map.png
    results/run_config.json

Stage 2 - INSID3 segmentation and ranking:

    python run_insid3_segmentation_ranking.py --gpu 0

This stage reads candidate_boxes.csv, segments the candidate regions
using INSID3, and ranks the retained masks by their internal raw-DN
brightness range.

Main outputs:

    results/insid3_candidates_all.csv
    results/brightness_range_ranked_candidates.csv
    results/insid3_filtered_masks_overlay.png
    results/brightness_range_ranking_overlay.png
    results/brightness_range_ranked_montage.png
    results/insid3_brightness_range_summary.json

Intermediate patches, masks, and patch overlays are saved in:

    results/insid3_candidate_patches/
    results/insid3_final_masks/
    results/insid3_patch_mask_overlays/
