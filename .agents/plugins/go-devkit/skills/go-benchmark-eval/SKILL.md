---
name: go-benchmark-eval
description: >-
  Use this skill when running official benchmarks, generating RTK-GPS ground-truth
  trajectories, evaluating semantic segmentation (RGB/LWIR), odometry/SLAM,
  off-road captioning, or cross-season place recognition on The Great Outdoors Dataset.
---

# Running Official Benchmarks on The Great Outdoors Dataset

Always use `go-devkit eval` so metrics, alignment conventions, ontology ignore indices, and report schemas match the official GO benchmark protocol.

## Track 1: 2D Semantic Segmentation (RGB, LWIR, Refined LWIR)
1. Save predicted masks as indexed PNGs (contiguous GO IDs `0..22`, or pass `--raw-pred-ids` if using RELLIS-style raw IDs) with filenames matching GT stems.
2. Run evaluation:
   ```bash
   go-devkit eval seg \
     --pred-dir ./preds \
     --gt-dir ~/go_dataset/annotations/go_rgb_segmentation/val/labels \
     --method "MyModel-RGB" \
     -o reports/seg_rgb.json
   ```
3. Report both **23-class mIoU** (`results.metrics.mIoU`) and **5-group traversability IoU** (`results.traversability_metrics.mIoU`).

## Track 2: Odometry & SLAM (LiDAR, Radar, Visual, Multi-Sensor)
1. Generate canonical LiDAR-frame RTK-GPS ground truth (applies calibrated lever arm and time offset `dt`):
   ```bash
   go-devkit export gt-traj 2025-01-24-09-44-24_newcal --format tum -o gt_tum.txt
   ```
2. Export your algorithm's trajectory in TUM format (`timestamp tx ty tz qx qy qz qw` in LiDAR clock) and evaluate:
   ```bash
   go-devkit eval odom \
     --pred est_tum.txt \
     --gt gt_tum.txt \
     --align se3 \
     --method "MySLAM" \
     -o reports/odom_2025_01_24.json
   ```
3. Prefer `clean_winter_full` (`2025-01-24-*`) for standard full-sensor comparisons, and report `spring_degraded_lidar` (`2024`) separately as a sensor-degradation robustness track.

## Track 3: Off-Road Vision-Language Captioning
1. Save predictions as JSON `{ "<sample_id>": "<predicted caption>" }`.
2. Evaluate both `short` and `long` targets:
   ```bash
   go-devkit eval caption \
     --pred-json ./preds_short.json \
     --gt-source ~/go_dataset/annotations/go_rgb_caption \
     --caption-type short \
     --method "MyVLM" \
     -o reports/caption_short.json
   ```
   Check `terrain_concept_f1` alongside BLEU/ROUGE-L to verify grounded off-road terrain & hazard descriptions.

## Track 4: Cross-Season Place Recognition
Use `go_devkit.eval.evaluate_place_recognition(query_xyz, db_xyz, retrieved_indices, retrieved_scores, radius_m=25.0)` to compute `Recall@1/5/10`, `AP`, and `F1_max`.

## Validation Step
Validate every generated JSON report before comparing or submitting:
```bash
go-devkit eval validate reports/odom_2025_01_24.json
```
