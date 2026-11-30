"""Compare RGB and albedo-based shading corrections using frozen IAN predictions."""

import argparse
import json
import os
from pathlib import Path
import random

from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from run_baseline import metrics, uint8
from run_crop_experiment import (
    OUTPUTS,
    ROOT,
    CropRefiner,
    blend_axis,
    load_scene,
    mean_metrics,
    patch,
    scene_files,
    score_regions,
    starts,
    thumbnail,
    write_csv,
)


VARIANTS = ("linear_rgb", "neutral_shading", "albedo_shading", "texture_gated_shading")
METHODS = ("IAN", "whole_image_guided", *VARIANTS)
LABELS = {
    "source": "Source",
    "albedo": "Source albedo estimate (proxy)",
    "target": "Target",
    "IAN": "Original IAN",
    "whole_image_guided": "Previous guided CNN",
    "linear_rgb": "Linear RGB control",
    "neutral_shading": "Neutral shading",
    "albedo_shading": "Albedo shading",
    "texture_gated_shading": "Texture-gated shading",
}


def to_linear(image):
    srgb = (image + 1) * 0.5
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055).pow(2.4))


def to_display(linear):
    linear = linear.clamp(0, 1)
    srgb = torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.clamp_min(0.0031308).pow(1 / 2.4) - 0.055,
    )
    return 2 * srgb - 1


def luminance(rgb):
    return (rgb * rgb.new_tensor((0.2126, 0.7152, 0.0722)).view(1, 3, 1, 1)).sum(1, keepdim=True)


def box_smooth(image, radius):
    size = 2 * radius + 1
    horizontal = F.avg_pool2d(image, (1, size), stride=1, padding=(0, radius))
    return F.avg_pool2d(horizontal, (size, 1), stride=1, padding=(radius, 0))


def estimate_albedo(source, mask):
    """Divide linear source RGB by a smooth, probe-masked luminance estimate."""
    linear = to_linear(source)
    light = luminance(linear)
    small = thumbnail(torch.cat((light * mask, mask), dim=1))
    brightness, support = box_smooth(small, 15).split(1, dim=1)
    smooth = brightness / support.clamp_min(1e-6)
    smooth = F.interpolate(smooth, size=light.shape[-2:], mode="bilinear", align_corners=False)
    albedo = (linear / smooth.clamp_min(0.02)).clamp(0, 2)

    # Trust the source appearance more at textured, well-lit locations.
    high_pass = (light - box_smooth(light, 4)).abs()
    local_texture = box_smooth(high_pass, 4)
    texture_weight = local_texture / (local_texture + 0.02) * light / (light + 0.02)
    return albedo, texture_weight * mask


class ShadingRefiner(CropRefiner):
    def __init__(self, method):
        super().__init__()
        self.method = method
        if method in ("neutral_shading", "albedo_shading"):
            self.detail[-1] = nn.Conv2d(16, 1, 3, padding=1)
            nn.init.zeros_(self.detail[-1].weight)
            nn.init.zeros_(self.detail[-1].bias)

    def linear_adjustment(self, pair, guide, albedo, texture):
        change = 0.20 * torch.tanh(self.detail(torch.cat((pair, guide), dim=1)))
        if self.method == "neutral_shading":
            return change.expand_as(albedo)
        if self.method == "albedo_shading":
            return change * albedo
        if self.method == "texture_gated_shading":
            albedo_light = luminance(albedo)
            shaded = albedo * (luminance(change) / albedo_light.clamp_min(0.05))
            weight = texture * (albedo_light / 0.05).clamp(max=1)
            return torch.lerp(change, shaded, weight)
        return change


def train(paths, args, device):
    models = {}
    for method in VARIANTS:
        torch.manual_seed(args.seed)
        models[method] = ShadingRefiner(method).to(device)
    optimizers = {method: torch.optim.Adam(model.parameters(), lr=args.lr)
                  for method, model in models.items()}
    rng = random.Random(args.seed)
    step = 0
    history = []
    while step < args.steps:
        order = list(paths)
        rng.shuffle(order)
        for path in order:
            source, target, ian, mask = (part.to(device) for part in load_scene(path))
            pair = torch.cat((source, ian), dim=1)
            image_size = pair.shape[-2:]
            height, width = image_size
            whole = thumbnail(pair)
            albedo, texture = estimate_albedo(source, mask)
            base = to_linear(ian)
            for _ in range(min(5, args.steps - step)):
                top = rng.randrange(max(0, height - args.crop) + 1)
                left = rng.randrange(max(0, width - args.crop) + 1)
                local_pair, local_base, local_albedo, local_texture, truth, valid = (
                    patch(tensor, top, left, args.crop)
                    for tensor in (pair, base, albedo, texture, target, mask)
                )
                step += 1
                for method, model in models.items():
                    guide = patch(model.guide(whole, image_size), top, left, args.crop)
                    delta = model.linear_adjustment(local_pair, guide, local_albedo, local_texture)
                    prediction = to_display(local_base + delta)
                    loss = ((prediction - truth).abs() * valid).sum() / (3 * valid.sum()).clamp_min(1)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"{method}: non-finite loss at update {step}")
                    optimizer = optimizers[method]
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    history.append({"method": method, "step": step, "masked_l1": loss.item()})
                if step in (1, args.steps) or step % 100 == 0:
                    print(f"Trained all four variants for {step}/{args.steps} updates", flush=True)
                if step == args.steps:
                    break
            if step == args.steps:
                break
    return models, history


def predict(models, source, ian, mask, args):
    pair = torch.cat((source, ian), dim=1)
    height, width = image_size = pair.shape[-2:]
    whole = thumbnail(pair)
    guides = {name: model.guide(whole, image_size) for name, model in models.items()}
    albedo, texture = estimate_albedo(source, mask)
    base = to_linear(ian)
    coverage = torch.zeros_like(mask)
    residuals = {name: torch.zeros_like(ian) for name in models}
    weight = blend_axis(min(height, args.crop), source.device)[:, None] * blend_axis(
        min(width, args.crop), source.device
    )[None, :]
    for top in starts(height, args.crop, args.stride):
        for left in starts(width, args.crop, args.stride):
            local_pair, local_albedo, local_texture = (
                patch(tensor, top, left, args.crop) for tensor in (pair, albedo, texture)
            )
            for name, model in models.items():
                guide = patch(guides[name], top, left, args.crop)
                if name == "whole_image_guided":
                    delta = model.correction(local_pair, guide)
                else:
                    delta = model.linear_adjustment(local_pair, guide, local_albedo, local_texture)
                patch(residuals[name], top, left, args.crop).add_(delta * weight)
            patch(coverage, top, left, args.crop).add_(weight)
    images = {"IAN": ian}
    for name, delta in residuals.items():
        delta = delta / coverage
        image = (ian + delta).clamp(-1, 1) if name == "whole_image_guided" else to_display(base + delta)
        images[name] = (image + 1) * mask - 1
    return images, to_display(albedo * 0.5)


def stable_edge_mae(prediction, target, stable):
    error = luminance((prediction - target) * 0.5)
    displayed_x = (error[..., :, 1:] - error[..., :, :-1]).abs()
    displayed_y = (error[..., 1:, :] - error[..., :-1, :]).abs()
    valid_x = stable[..., :, 1:] & stable[..., :, :-1]
    valid_y = stable[..., 1:, :] & stable[..., :-1, :]
    count = valid_x.sum() + valid_y.sum()
    if count == 0:
        return None
    return ((displayed_x[valid_x].sum() + displayed_y[valid_y].sum()) / count).item()


def save_preview(path, images):
    width, height = 320, 240
    canvas = Image.new("RGB", (width * 3, height * 3), "#15171b")
    draw = ImageDraw.Draw(canvas)
    for idx, (name, tensor) in enumerate(images.items()):
        x, y = (idx % 3) * width, (idx // 3) * height
        image = Image.fromarray(uint8(tensor))
        image.thumbnail((width - 12, height - 29), Image.Resampling.LANCZOS)
        draw.text((x + 6, y + 5), LABELS[name], fill="white")
        canvas.paste(image, (x + 6, y + 22))
    canvas.save(path)


@torch.inference_mode()
def evaluate(paths, models, args, device):
    perceptual = None
    if args.lpips:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "cache"))
        import lpips

        perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    for idx, path in enumerate(paths):
        source, target, ian, mask = (part.to(device) for part in load_scene(path))
        images, albedo = predict(models, source, ian, mask, args)
        change = ((target - source) * 0.5).mean(dim=1, keepdim=True)
        bright = (change > 0.10) & (mask > 0)
        stable = (change.abs() < 0.03) & (mask > 0)
        for method, image in images.items():
            row = {"scene": path.parent.name, "method": method}
            row.update(metrics(image, target, mask))
            row.update(score_regions(image, target, bright, stable))
            row["stable_edge_mae"] = stable_edge_mae(image, target, stable)
            if perceptual is not None:
                row["lpips"] = perceptual(image, target).item()
            rows.append(row)
        if idx < args.panels:
            save_preview(args.output / f"{path.parent.name}_comparison.png", {
                "source": source, "albedo": albedo, "target": target, **images
            })
        print(f"Scored {idx + 1}/{len(paths)}: {path.parent.name}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUTPUTS / "crop_train_cache")
    parser.add_argument("--eval", type=Path, default=OUTPUTS / "baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rgb-checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--panels", type=int, default=1)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.stride <= args.crop and args.steps > 0):
        parser.error("Use 1 <= stride <= crop and positive steps")
    train_paths = scene_files(args.train)
    eval_paths = scene_files(args.eval)[:args.eval_limit]
    if not train_paths or not eval_paths or not all(path.is_file() for path in train_paths + eval_paths):
        parser.error("Both data sets must contain complete scene tensors")
    if {p.parent.name for p in train_paths} & {p.parent.name for p in eval_paths}:
        parser.error("Training and evaluation scenes must differ")
    args.output = args.output or OUTPUTS / f"albedo_shading_seed{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    rgb = CropRefiner().to(device)
    checkpoint = torch.load(args.rgb_checkpoint, weights_only=True, map_location=device)
    for key in ("seed", "steps", "crop", "stride"):
        if checkpoint[key] != getattr(args, key):
            parser.error(f"The RGB baseline checkpoint has a different {key}")
    rgb.load_state_dict(checkpoint["state_dict"])
    models, history = train(train_paths, args, device)
    for name, model in models.items():
        torch.save({"state_dict": model.state_dict(), "method": name, "seed": args.seed,
                    "crop": args.crop, "stride": args.stride, "steps": args.steps},
                   args.output / f"{name}.pt")
    write_csv(args.output / "training_loss.csv", history)
    load_scene.cache_clear()
    rows = evaluate(eval_paths, {name: model.eval() for name, model in
                                 {"whole_image_guided": rgb, **models}.items()}, args, device)
    write_csv(args.output / "metrics.csv", rows)
    averages = mean_metrics(rows, METHODS)
    for method in METHODS:
        values = [row["stable_edge_mae"] for row in rows if row["method"] == method
                  and row["stable_edge_mae"] is not None]
        averages[method]["stable_edge_mae"] = sum(values) / len(values) if values else None
    summary = {
        "albedo": "Source-only proxy using probe-masked local luminance division in linear RGB.",
        "seed": args.seed, "steps": args.steps, "crop": args.crop, "stride": args.stride, "lr": args.lr,
        "training_scenes": [path.parent.name for path in train_paths],
        "evaluation_scenes": [path.parent.name for path in eval_paths],
        "rgb_checkpoint": str(args.rgb_checkpoint),
        "parameters": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
        "metrics": averages,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(averages, indent=2), flush=True)


if __name__ == "__main__":
    main()
