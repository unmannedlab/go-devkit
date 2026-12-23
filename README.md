# Great Outdoors Devkit (`great-outdoors-devkit`)

Pure-Python SDK, official benchmark evaluation suite, format exporters, Rerun visualizer, and AI agent tools (Skills + Antigravity Plugin + MCP Server) for **The Great Outdoors (GO) Multimodal Off-Road Dataset**.

- **Website**: https://unmannedlab.github.io/the-great-outdoors-dataset/
- **Repository**: https://github.com/maskjp/go-devkit
- **Paper**: *GO: The Great Outdoors Multimodal Dataset*, 2026 IEEE Intelligent Vehicles Symposium (IV), pp. 1496–1502 ([DOI: 10.1109/IV66570.2026.11623979](https://doi.org/10.1109/IV66570.2026.11623979), [arXiv:2501.19274](https://arxiv.org/abs/2501.19274))
- **Hugging Face Bucket**: `hf://buckets/maskjp/the-great-outdoors-dataset`

## Installation

```bash
# Core SDK (downloader, calibration, ontology, radar decoding, annotations, eval & audit CLI)
pip install git+https://github.com/maskjp/go-devkit.git

# Recommended extras
pip install "great-outdoors-devkit[bag,gdrive] @ git+https://github.com/maskjp/go-devkit.git"  # ROS 1 bag reading (no ROS needed) + Google Drive downloads
pip install "great-outdoors-devkit[torch] @ git+https://github.com/maskjp/go-devkit.git"       # PyTorch Dataset adapters
pip install "great-outdoors-devkit[viz] @ git+https://github.com/maskjp/go-devkit.git"         # Rerun 3D multimodal viewer
pip install "great-outdoors-devkit[mcap] @ git+https://github.com/maskjp/go-devkit.git"        # Patched ROS 2 / Foxglove MCAP export
pip install "great-outdoors-devkit[mcp] @ git+https://github.com/maskjp/go-devkit.git"         # Model Context Protocol (MCP) server for AI agents
pip install "great-outdoors-devkit[all] @ git+https://github.com/maskjp/go-devkit.git"         # Everything
```

## Quickstart CLI

```bash
# 1. Inspect sequences, campaigns (2024 vs 2025), and known sensor health notes
go-devkit info
go-devkit info 2025-01-24-09-44-24_newcal

# 2. Download curated annotations (including refined LWIR masks) or raw sequences
go-devkit download --task rgb-seg --out ~/go_dataset
go-devkit download --task lwir-seg-refined --out ~/go_dataset
go-devkit download -s 2025-01-24-09-44-24_newcal --with-radar --out ~/go_dataset

# 3. Export calibrated RTK-GPS GT, KITTI, Oxford Radar, or patched MCAP
go-devkit export gt-traj 2025-01-24-09-44-24_newcal --format tum -o gt.txt
go-devkit export oxford 2025-01-23-16-57-14 -o ./oxford_seq
go-devkit export kitti 2025-01-24-09-44-24_newcal -o ./kitti_seq --images
go-devkit export mcap 2025-01-24-09-44-24_newcal -o ./seq.mcap

# 4. Run official benchmarks
go-devkit eval seg --pred-dir ./preds --gt-dir ./gt -o seg_report.json
go-devkit eval odom --pred est_tum.txt --gt gt.txt --align se3 -o odom_report.json
go-devkit eval caption --pred-json preds.json --gt-source ~/go_dataset/annotations/go_rgb_caption -o cap_report.json
go-devkit eval validate odom_report.json

# 5. Launch synchronized 3D visualization in Rerun
go-devkit viz 2025-01-24-09-44-24_newcal --start 60 --duration 60
```

## Python SDK

```python
from go_devkit import Calibration, GOSequence, Ontology, deskew_radar_to_lidar

calib = Calibration.for_sequence("2025-01-24-09-44-24_newcal")
T_cam_lidar = calib.get_transform("lester/stereo_left_link", "lester/ouster_center_link")

seq = GOSequence("2025-01-24-09-44-24_newcal", root="~/go_dataset")
gt_traj, ref_lla = seq.load_rtk_gt_trajectory()

for frame in seq.iter_synced(modalities=("lidar", "rgb_left", "lwir", "radar"), stride=5):
    if frame.radar is not None:
        bev = frame.radar.to_cartesian(resolution_m=0.25, size_px=400)
        pts_lidar, intensities = deskew_radar_to_lidar(frame.radar, gt_traj, calib)
```

## AI Agent, Skill & MCP Support

`go-devkit` ships native support for AI coding agents (Antigravity, Claude Code, Codex, Cursor, Gemini CLI):

1. **Install bundled skills & Antigravity plugin into any workspace**:
   ```bash
   go-devkit agent install-skills --target workspace   # installs .agents/skills/* + .agents/plugins/go-devkit
   go-devkit agent install-skills --target claude      # installs .claude/skills/*
   go-devkit agent install-skills --target codex       # installs .codex/skills/*
   go-devkit agent install-skills --target global      # installs into ~/.gemini/config/
   ```
2. **Connect the MCP server** (`pip install "great-outdoors-devkit[mcp]"`):
   ```bash
   go-devkit agent mcp-config   # prints mcp_config.json block
   go-devkit agent mcp          # runs stdio MCP server
   ```
   Exposed MCP tools: `go_list_sequences`, `go_get_sequence_info`, `go_get_calibration`, `go_get_ontology`, `go_list_annotations`, `go_list_benchmark_tracks`, `go_inspect_local_dataset`, `go_evaluate_odometry`, `go_evaluate_segmentation`, `go_evaluate_captioning`, `go_evaluate_place_recognition`, and `go_validate_report`.

## License

- **Devkit code (`go-devkit`)**: [Apache License 2.0](LICENSE).
- **The Great Outdoors Dataset files** (ROS bags, radar archives, imagery, masks, captions): [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode) (see [NOTICE](NOTICE)).

## Citation

```bibtex
@INPROCEEDINGS{11623979,
  author={Jiang, Peng and Viswanath, Kasi and Nagariya, Akhil and Chustz, George and Wigness, Maggie and Osteen, Philip and Overbye, Timothy and Ellis, Christian and Quang, Long and Huang, Jia and Saripalli, Srikanth},
  booktitle={2026 IEEE Intelligent Vehicles Symposium (IV)},
  title={GO: The Great Outdoors Multimodal Dataset},
  year={2026},
  volume={},
  number={},
  pages={1496-1502},
  keywords={Modeling;Roads;Training;Image sensors;Printing;Radar;Testing;Cameras;Conferences;Labeling;Off-road Ground Robotics;Radar;Navigation;Semantic Segmentation},
  doi={10.1109/IV66570.2026.11623979}
}
```
