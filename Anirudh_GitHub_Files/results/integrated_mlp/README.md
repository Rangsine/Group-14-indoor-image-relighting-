# Integrated MLP

The MLP predicts a correction to IAN’s internal features before the original RGB output layer. The two variants compare real image coordinates against coordinates set to zero. Both improved bright and stable regions over original IAN. The effect of explicit coordinates was small.

Run after the common data and baseline setup:

```powershell
python work/run_ian_integrated.py --device cuda --method implicit_coordinates --seed 42 --steps 600 --lpips
python work/run_ian_integrated.py --device cuda --method implicit_no_coordinates --seed 42 --steps 600 --lpips
```

Repeat both commands with seeds 43 and 44 to reproduce all six runs.
