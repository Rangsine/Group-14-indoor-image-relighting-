# Group 14 Indoor Image Relighting

This project uses paired MIT Multi-Illumination photographs to relight indoor scenes from `dir_0` to `dir_17`. We start with pretrained IAN and compare ways to correct lighting while retaining surface detail.

## Setup and first run

Use Python 3.12 with a CUDA-capable PyTorch and torchvision installation. Follow [PyTorch’s installation instructions](https://pytorch.org/get-started/locally/) for your GPU and install the project requirements.

```powershell
python -m pip install -r requirements.txt
python run_pc.py --smoke
python run_pc.py
```

The launcher obtains the upstream IAN implementation and checkpoint, prepares the MIT scene caches, and runs the original IAN and RGB CNN comparisons. It needs network access for a fresh setup. Run these commands after the crop-refiner code has been merged. The smoke test uses 3 training scenes and 2 evaluation scenes. The full comparison uses 18 training scenes, 30 Everett evaluation scenes, and 600 updates per trained refiner.

The program writes newly generated data and results to `outputs/`. The small score tables and selected comparison panels below document the completed runs.

## Experiments and results

| Workstream | Results and reproduction |
|---|---|
| Data and original IAN baseline | [Baseline summary](results/baseline/summary.json) and [per-scene scores](results/baseline/metrics.csv) |
| Crop-only and whole-image-guided CNNs | [CNN refiners](results/cnn_refiners/README.md) |
| MLP inside IAN | [Integrated MLP](results/integrated_mlp/README.md) |
| Two-branch gate inside IAN | [CNN gate](results/cnn_gate/README.md) |
| Albedo, shading, and learned decomposition | [Albedo and shading](results/albedo_shading/README.md) |

[Individual contributions](docs/contributions/) describe the work and measured results for each member.

## Evaluation

Bright and stable regions are identified from the source-to-target brightness change. Lower bright MAE, stable MAE, stable-edge MAE, and LPIPS are better. Higher PSNR and SSIM are better. The same Everett split informed development decisions, so these results describe performance on that split.

## Sources

- [Original IAN code and pretrained weights](https://github.com/NK-CS-ZZL/IAN)
- Scene imagery is from the [MIT Multi-Illumination dataset](https://projects.csail.mit.edu/illumination/) by Lukas Murmann, Michael Gharbi, Miika Aittala, and Frédo Durand (CC BY). Group 14 masked calibration probes and created the comparison panels.
