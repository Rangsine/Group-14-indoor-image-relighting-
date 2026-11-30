# RGB CNN refiners

The crop-only CNN uses local source and IAN image patches. The whole-image-guided CNN also receives a guide built from the full images. It achieved the lowest average bright-region and stable-region error across the three seeds.

From the repository root, after data preparation:

```powershell
python work/run_crop_experiment.py --device cuda --steps 600 --seed 42 --lpips --output outputs/crop_experiment
python work/run_crop_experiment.py --device cuda --steps 600 --seed 43 --lpips --output outputs/crop_experiment_seed43
python work/run_crop_experiment.py --device cuda --steps 600 --seed 44 --lpips --output outputs/crop_experiment_seed44
```

The root Colab notebook covers the crop-refiner experiment.

![Everett dining 1 comparison](everett_dining1.png)

Scene imagery is from the [MIT Multi-Illumination dataset](https://projects.csail.mit.edu/illumination/) by Lukas Murmann, Michael Gharbi, Miika Aittala, and Frédo Durand (CC BY). Group 14 masked calibration probes and created the comparison panels.
