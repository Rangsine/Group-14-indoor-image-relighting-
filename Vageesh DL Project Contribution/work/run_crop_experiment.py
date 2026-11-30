"""Train and compare IAN refiners on the same MIT relighting pairs."""

import argparse
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from run_baseline import metrics, uint8


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT.parent / "outputs"
METHODS = ("IAN", "crop_only", "whole_image_guided")
IMPLICIT_METHODS = ("implicit_no_coordinates", "implicit_coordinates")
PANEL_LABELS = {
    "IAN": "Original IAN",
    "crop_only": "Crop only",
    "whole_image_guided": "Whole-image guide",
    "implicit_no_coordinates": "MLP without coordinates",
    "implicit_coordinates": "Implicit coordinates",
}


@lru_cache(maxsize=3)
def load_scene(path):
    with np.load(path) as data:
        source, target, baseline, mask = (torch.from_numpy(data[key]) for key in (
            "source", "target", "baseline", "mask"
        ))
    if source.dtype == torch.uint8:
        source = source.float() / 127.5 - 1
        target = target.float() / 127.5 - 1
    return source, target, baseline.clamp(-1, 1), mask.float()


def scene_files(root):
    manifest = root / "split.json"
    if manifest.is_file():
        return [root / name / "tensors.npz" for name in json.loads(manifest.read_text())["scenes"]]
    return sorted(root.glob("*/tensors.npz"))


def thumbnail(pair):
    h, w = pair.shape[-2:]
    return F.interpolate(pair, size=(max(1, h // 4), max(1, w // 4)), mode="area")


class CropRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse_features = nn.Sequential(
            nn.Conv2d(6, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        )
        self.coarse_map = nn.Conv2d(16, 1, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(7, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, dilation=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 3, 3, padding=1),
        )
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def guide(self, coarse_pair, size):
        features = self.coarse_features(coarse_pair)
        context = features.mean(dim=(-2, -1), keepdim=True).expand_as(features)
        guide = self.coarse_map(torch.cat((features, context), dim=1))
        return F.interpolate(guide, size=size, mode="bilinear", align_corners=False)

    def correction(self, pair, guide, *, origin=None, image_size=None):
        return 0.4 * torch.tanh(self.detail(torch.cat((pair, guide), dim=1)))


class ImplicitCropRefiner(CropRefiner):
    def __init__(self, use_coordinates):
        super().__init__()
        self.detail = self.detail[:-1]
        self.decoder = nn.Sequential(nn.Linear(18, 20), nn.ReLU(), nn.Linear(20, 3))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.use_coordinates = use_coordinates

    def query_correction(self, pair, guide, xy, *, origin, image_size):
        """Query RGB corrections at crop-local (x, y) points in an H x W x 2 grid.

        Integer coordinates denote pixel centers. Origin is (top, left) and
        image_size is (height, width).
        """
        features = self.detail(torch.cat((pair, guide), dim=1))
        height, width = features.shape[-2:]
        local_grid = 2 * (xy + 0.5) / xy.new_tensor((width, height)) - 1
        local_grid = local_grid.unsqueeze(0).expand(features.shape[0], -1, -1, -1)
        sampled = F.grid_sample(
            features, local_grid, mode="bilinear", padding_mode="border", align_corners=False
        ).permute(0, 2, 3, 1)

        if self.use_coordinates:
            top, left = origin
            image_height, image_width = image_size
            image_xy = xy + xy.new_tensor((left, top))
            coordinates = 2 * (image_xy + 0.5) / xy.new_tensor((image_width, image_height)) - 1
        else:
            coordinates = torch.zeros_like(xy)
        coordinates = coordinates.unsqueeze(0).expand(features.shape[0], -1, -1, -1)
        correction = 0.4 * torch.tanh(self.decoder(torch.cat((sampled, coordinates), dim=-1)))
        return correction.permute(0, 3, 1, 2)

    def correction(self, pair, guide, *, origin, image_size):
        height, width = pair.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, dtype=pair.dtype, device=pair.device),
            torch.arange(width, dtype=pair.dtype, device=pair.device),
            indexing="ij",
        )
        xy = torch.stack((xx, yy), dim=-1)
        return self.query_correction(pair, guide, xy, origin=origin, image_size=image_size)


def make_refiner(method):
    if method in IMPLICIT_METHODS:
        return ImplicitCropRefiner(use_coordinates=method == "implicit_coordinates")
    return CropRefiner()


def patch(tensor, y, x, size):
    return tensor[..., y:y + size, x:x + size]


def train_refiner(paths, args, name, device):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = make_refiner(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history = []
    step = 0
    start = time.perf_counter()
    guided = name != "crop_only"
    while step < args.steps:
        order = list(paths)
        rng.shuffle(order)
        for path in order:
            source, target, ian, mask = load_scene(path)
            h, w = source.shape[-2:]
            full_coarse = thumbnail(torch.cat((source, ian), dim=1)).to(device) if guided else None
            for _ in range(min(args.crops_per_scene, args.steps - step)):
                y = rng.randrange(max(0, h - args.crop) + 1)
                x = rng.randrange(max(0, w - args.crop) + 1)
                source_crop, target_crop, ian_crop, valid = [
                    patch(t, y, x, args.crop).to(device) for t in (source, target, ian, mask)
                ]
                pair = torch.cat((source_crop, ian_crop), dim=1)
                if guided:
                    coarse_map = patch(model.guide(full_coarse, (h, w)), y, x, args.crop)
                else:
                    coarse_map = model.guide(thumbnail(pair), pair.shape[-2:])
                correction = model.correction(pair, coarse_map, origin=(y, x), image_size=(h, w))
                result = (ian_crop + correction).clamp(-1, 1)
                loss = ((result - target_crop).abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step += 1
                history.append({"method": name, "step": step, "masked_l1": loss.item()})
                if step == 1 or step % 100 == 0 or step == args.steps:
                    recent = np.mean([row["masked_l1"] for row in history[-100:]])
                    print(f"{name}: {step}/{args.steps} steps, mean L1 {recent:.4f}", flush=True)
            if step == args.steps:
                break
    checkpoint = args.output / f"{name}.pt"
    elapsed = time.perf_counter() - start
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "context": name,
        "crop": args.crop,
        "stride": args.stride,
        "seed": args.seed,
        "steps": args.steps,
        "training_seconds": elapsed,
    }, checkpoint)
    return model.to(device).eval(), history, elapsed


def starts(length, crop, stride):
    end = max(0, length - crop)
    return sorted(set(range(0, end + 1, stride)) | {end})


def blend_axis(length, device):
    # Positive edges keep even the outermost image pixels covered.
    return torch.hann_window(length, periodic=False, device=device).clamp_min(0.08)


@torch.inference_mode()
def refine(model, source, ian, mask, args, guided):
    full_pair = torch.cat((source, ian), dim=1)
    h, w = full_pair.shape[-2:]
    global_guide = model.guide(thumbnail(full_pair), (h, w)) if guided else None
    weight = blend_axis(min(h, args.crop), source.device)[:, None] * blend_axis(
        min(w, args.crop), source.device
    )[None, :]
    corrections = torch.zeros_like(ian)
    coverage = torch.zeros_like(mask)
    for y in starts(h, args.crop, args.stride):
        for x in starts(w, args.crop, args.stride):
            pair = patch(full_pair, y, x, args.crop)
            if guided:
                guide = patch(global_guide, y, x, args.crop)
            else:
                guide = model.guide(thumbnail(pair), pair.shape[-2:])
            correction = model.correction(pair, guide, origin=(y, x), image_size=(h, w))
            patch(corrections, y, x, args.crop).add_(correction * weight)
            patch(coverage, y, x, args.crop).add_(weight)
    if not torch.all(coverage > 0):
        raise RuntimeError("The crop grid left pixels uncovered")
    prediction = (ian + corrections / coverage).clamp(-1, 1)
    return (prediction + 1) * mask - 1


def score_regions(prediction, target, bright, stable):
    difference = (prediction - target) * 0.5
    absolute = difference.abs().mean(dim=1, keepdim=True)
    signed = difference.mean(dim=1, keepdim=True)
    return {
        "bright_mae": absolute[bright].mean().item() if bright.any() else None,
        "bright_bias": signed[bright].mean().item() if bright.any() else None,
        "stable_mae": absolute[stable].mean().item() if stable.any() else None,
        "bright_pixels": int(bright.sum()),
        "stable_pixels": int(stable.sum()),
    }


def write_panel(path, images, methods):
    labels = ["Input", *(PANEL_LABELS[method] for method in methods), "Reference"]
    thumbnails = []
    for tensor in images:
        image = Image.fromarray(uint8(tensor))
        image.thumbnail((320, 232), Image.Resampling.LANCZOS)
        thumbnails.append(image)
    panel = Image.new("RGB", (sum(t.width for t in thumbnails) + 32, max(t.height for t in thumbnails) + 34), "#171b22")
    draw = ImageDraw.Draw(panel)
    x = 6
    for label, image in zip(labels, thumbnails, strict=True):
        draw.text((x, 7), label, fill="white")
        panel.paste(image, (x, 27))
        x += image.width + 5
    panel.save(path)


@torch.inference_mode()
def evaluate(paths, models, args, device, methods):
    perceptual = None
    if args.lpips:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "cache"))
        import lpips
        perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    partial = args.output / "metrics_partial.csv"
    for index, path in enumerate(paths, 1):
        source, target, ian, mask = (tensor.to(device) for tensor in load_scene(path))
        change = ((target - source) * 0.5).mean(dim=1, keepdim=True)
        bright = (change > 0.10) & (mask > 0)
        stable = (change.abs() < 0.03) & (mask > 0)
        predictions = [ian]
        for method, model in zip(methods[1:], models, strict=True):
            predictions.append(refine(model, source, ian, mask, args, method != "crop_only"))
        scene = path.parent.name
        for method, prediction in zip(methods, predictions, strict=True):
            row = {"scene": scene, "method": method}
            row.update(metrics(prediction, target, mask))
            row.update(score_regions(prediction, target, bright, stable))
            if perceptual is not None:
                row["lpips"] = perceptual(prediction, target).item()
            rows.append(row)
        if index <= args.panels:
            write_panel(args.output / f"{scene}.png", [source, *predictions, target], methods)
        write_csv(partial, rows)
        print(f"Evaluated {index}/{len(paths)}: {scene}", flush=True)
    partial.replace(args.output / "metrics.csv")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_metrics(rows, methods):
    names = ["psnr", "ssim", "rmse", "valid_psnr", "bright_mae", "bright_bias", "stable_mae"]
    if "lpips" in rows[0]:
        names.append("lpips")
    averages = {}
    for method in methods:
        averages[method] = {}
        for name in names:
            values = [row[name] for row in rows if row["method"] == method and row[name] is not None]
            averages[method][name] = float(np.mean(values)) if values else None
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUTPUTS / "crop_train_cache")
    parser.add_argument("--eval", type=Path, default=OUTPUTS / "baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--implicit", action="store_true", help="Also compare MLP refiners with and without coordinate inputs"
    )
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--crops-per-scene", type=int, default=5)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--panels", type=int, default=3)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--score-only", action="store_true", help="Score checkpoints already saved in --output")
    args = parser.parse_args()
    methods = METHODS + IMPLICIT_METHODS if args.implicit else METHODS
    if args.output is None:
        folder = "crop_experiment_implicit" if args.implicit else "crop_experiment"
        args.output = OUTPUTS / folder
    if not (1 <= args.stride <= args.crop and args.steps > 0 and args.crops_per_scene > 0):
        parser.error("Use 1 <= stride <= crop and positive steps and crops per scene")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    train = scene_files(args.train)
    evaluation = scene_files(args.eval)[:args.eval_limit]
    if not train or not evaluation or not all(path.is_file() for path in train + evaluation):
        parser.error("Both cache directories must contain complete sets of scene tensors.npz")
    overlap = {path.parent.name for path in train} & {path.parent.name for path in evaluation}
    if overlap:
        parser.error(f"Training and evaluation scenes overlap: {', '.join(sorted(overlap))}")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{len(train)} training scenes, {len(evaluation)} evaluation scenes, {device}", flush=True)
    models, losses, times = [], [], {}
    for name in methods[1:]:
        if args.score_only:
            checkpoint = torch.load(args.output / f"{name}.pt", map_location="cpu", weights_only=True)
            for key in ("crop", "stride", "seed", "steps"):
                if checkpoint[key] != getattr(args, key):
                    parser.error(f"{name} was saved with {key}={checkpoint[key]}; use the same setting")
            model = make_refiner(name)
            model.load_state_dict(checkpoint["state_dict"])
            model = model.to(device).eval()
            elapsed = checkpoint.get("training_seconds")
        else:
            model, history, elapsed = train_refiner(train, args, name, device)
            losses.extend(history)
        models.append(model)
        times[name] = elapsed
    if losses:
        write_csv(args.output / "training_loss.csv", losses)
    load_scene.cache_clear()
    rows = evaluate(evaluation, models, args, device, methods)
    summary = {
        "lighting": "dir_0 to dir_17",
        "training_scenes": [path.parent.name for path in train],
        "evaluation_scenes": [path.parent.name for path in evaluation],
        "crop": args.crop,
        "stride": args.stride,
        "steps_per_model": args.steps,
        "crops_per_scene_visit": args.crops_per_scene,
        "seed": args.seed,
        "learning_rate": args.lr,
        "device": str(device),
        "torch": str(torch.__version__),
        "training_seconds": times,
        "metrics": mean_metrics(rows, methods),
    }
    if args.implicit:
        summary["parameters_by_refiner"] = {
            method: sum(parameter.numel() for parameter in model.parameters())
            for method, model in zip(methods[1:], models, strict=True)
        }
    else:
        summary["parameters_per_refiner"] = sum(parameter.numel() for parameter in models[0].parameters())
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
