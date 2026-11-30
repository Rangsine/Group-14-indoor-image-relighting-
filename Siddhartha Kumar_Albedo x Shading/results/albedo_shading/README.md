# Albedo and shading

The residual pilot adds an albedo-scaled lighting correction to IAN’s prediction. The learned decomposition replaces IAN’s last stage, predicts separate surface and shading maps, and multiplies the surface map by predicted target shading. The decomposition results are from a seed-42 pilot.

Run the common setup and the seed-42 RGB CNN comparison first. The residual pilot uses the existing whole-image-guided CNN checkpoint as a comparison.

```powershell
python work/run_albedo_shading.py --device cuda --seed 42 --steps 600 --lpips --rgb-checkpoint outputs/crop_experiment/whole_image_guided.pt
python work/run_ian_decomposition.py --device cuda --seed 42 --steps 600 --lpips
```

[Albedo and shading correction panel](residual_seed42/everett_dining1_comparison.png)

![Learned albedo and shading maps](decomposition_seed42/everett_dining1_decomposition.png)

Scene imagery is from the [MIT Multi-Illumination dataset](https://projects.csail.mit.edu/illumination/) by Lukas Murmann, Michael Gharbi, Miika Aittala, and Frédo Durand (CC BY). Group 14 masked calibration probes and created the comparison panels.
