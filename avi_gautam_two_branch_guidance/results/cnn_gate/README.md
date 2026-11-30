# Two-branch CNN gate

The guidance CNN controls how much coarse lighting information enters IAN’s full-resolution decoder. Serial and parallel evaluation use the same architecture. The gate improved average bright-region error over original IAN, while average stable-region error increased slightly.

Run after the common data and baseline setup:

```powershell
python work/run_ian_guided_gate.py --device cuda --serial-guidance --seed 42 --steps 600 --lpips
python work/run_ian_guided_gate.py --device cuda --seed 42 --steps 600 --lpips
```

Repeat the serial command with seeds 43 and 44. To reproduce the separate seed-42 parallel rerun, use the second command with `--output outputs/ian_guided_gate_repro_seed42`.
