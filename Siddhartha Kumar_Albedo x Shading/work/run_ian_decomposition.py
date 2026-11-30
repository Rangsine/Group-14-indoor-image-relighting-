"""Replace IAN's final RGB stage with a learned albedo-times-shading decoder."""

import argparse
import json
import os
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

from run_albedo_shading import box_smooth, luminance, stable_edge_mae, to_display, to_linear
from run_baseline import load_ian, metrics, uint8
from run_crop_experiment import (
    OUTPUTS, ROOT, load_scene, mean_metrics, patch, scene_files, score_regions, thumbnail, write_csv,
)


METHODS = ("IAN", "fixed_factorization", "learned_factorization")
CROP = 256


def run_ian_coarse(ian, source, align_corners):
    """Run the two native low-resolution stages of RGB-only IAN."""
    quarter = F.interpolate(source, scale_factor=0.25, mode="bilinear", align_corners=align_corners)
    half = F.interpolate(source, scale_factor=0.5, mode="bilinear", align_corners=align_corners)
    quarter_features = ian.rgb_decoder1(ian.rgb_encoder1(quarter, 2))
    coarse = quarter_features[3] + quarter if ian.short_connection else quarter_features[3]
    upsampled = F.interpolate(coarse, scale_factor=2, mode="bilinear", align_corners=align_corners)
    half_features = ian.rgb_decoder2(
        ian.rgb_encoder2(torch.cat((half, upsampled), dim=1), 2), *quarter_features[:3]
    )
    return half_features[3] + half if ian.short_connection else half_features[3]


def upsample(image, size):
    return F.interpolate(image, size=size, mode="bilinear", align_corners=False)


def smooth_rgb(linear, mask):
    small = thumbnail(torch.cat((linear * mask, mask), dim=1))
    colors, support = box_smooth(small, 12).split((3, 1), dim=1)
    return colors / support.clamp_min(1e-6)


def prepare_source(source, coarse, mask):
    linear = to_linear(source)
    size = source.shape[-2:]
    coarse = upsample(coarse.clamp(-1, 1), size)
    source_smooth = smooth_rgb(linear, mask)
    coarse_smooth = smooth_rgb(to_linear(coarse), mask)
    light = luminance(source_smooth).clamp_min(0.04).sqrt()
    gain = ((coarse_smooth + 0.025) / (source_smooth + 0.025)).clamp(0.35, 2.8)
    return linear, thumbnail(source), thumbnail(torch.cat((source, coarse), dim=1)), light, light * gain


def tower(in_channels, hidden):
    layers = nn.Sequential(
        nn.Conv2d(in_channels, hidden, 3, padding=1), nn.ReLU(),
        nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(),
        nn.Conv2d(hidden, 3, 3, padding=1),
    )
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class IntrinsicDecoder(nn.Module):
    """Predict a shared surface map and separate source and target lighting maps."""

    def __init__(self):
        super().__init__()
        self.albedo = tower(3, 16)
        self.source_shading = tower(3, 12)
        self.target_shading = tower(6, 16)

    def surface(self, image, linear, illumination_prior):
        return linear / illumination_prior * torch.exp(0.8 * self.albedo(image).tanh())

    def source_light(self, small, prior, size):
        return upsample(prior * torch.exp(0.8 * self.source_shading(small).tanh()), size)

    def target_light(self, condition, prior, size):
        return upsample(prior * torch.exp(0.8 * self.target_shading(condition).tanh()), size)

    def forward(self, source, prepared):
        linear, small, condition, source_prior, target_prior = prepared
        size = source.shape[-2:]
        albedo = self.surface(source, linear, upsample(source_prior, size))
        return albedo, self.source_light(small, source_prior, size), self.target_light(condition, target_prior, size)


def masked_mean(value, mask):
    return (value * mask).sum() / (value.shape[1] * mask.sum()).clamp_min(1)


def train(model, paths, get_coarse, args, device):
    rng = random.Random(args.seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    while len(history) < args.steps:
        order = list(paths)
        rng.shuffle(order)
        for path in order:
            source, target, _, mask = (item.to(device) for item in load_scene(path))
            prepared = prepare_source(source, get_coarse(path).to(device), mask)
            linear, small, condition, src_prior, dst_prior = prepared
            target_linear = to_linear(target)
            target_small = thumbnail(target)
            target_prior = luminance(smooth_rgb(target_linear, mask)).clamp_min(0.04).sqrt()
            height, width = size = source.shape[-2:]
            src_prior_full, target_prior_full = (upsample(value, size) for value in (src_prior, target_prior))

            for _ in range(min(5, args.steps - len(history))):
                top = rng.randrange(max(0, height - CROP) + 1)
                left = rng.randrange(max(0, width - CROP) + 1)

                def crop(tensor):
                    return patch(tensor, top, left, CROP)

                src_albedo = model.surface(crop(source), crop(linear), crop(src_prior_full))
                tgt_albedo = model.surface(crop(target), crop(target_linear), crop(target_prior_full))
                src_light = crop(model.source_light(small, src_prior, size))
                tgt_self_light = crop(model.source_light(target_small, target_prior, size))
                relit_light = crop(model.target_light(condition, dst_prior, size))
                valid = crop(mask)
                relit_loss = masked_mean((to_display(src_albedo * relit_light) - crop(target)).abs(), valid)
                source_loss = masked_mean((to_display(src_albedo * src_light) - crop(source)).abs(), valid)
                target_loss = masked_mean((to_display(tgt_albedo * tgt_self_light) - crop(target)).abs(), valid)
                consistency = masked_mean(((src_albedo + 0.03).log() - (tgt_albedo + 0.03).log()).abs(), valid)
                loss = relit_loss + 0.25 * (source_loss + target_loss) + 0.05 * consistency
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at update {len(history) + 1}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                step = len(history) + 1
                history.append({
                    "step": step, "loss": loss.item(), "relit_mae": relit_loss.item(),
                    "source_reconstruction_mae": source_loss.item(), "target_reconstruction_mae": target_loss.item(),
                    "albedo_log_difference": consistency.item(),
                })
                if step in (1, args.steps) or step % 100 == 0:
                    print(f"Update {step}/{args.steps}, relit MAE {relit_loss.item():.5f}", flush=True)
            if len(history) == args.steps:
                break
    return history


def save_preview(path, images):
    canvas = Image.new("RGB", (960, 480), "#15171b")
    draw = ImageDraw.Draw(canvas)
    for idx, (caption, tensor) in enumerate(images):
        x, y = (idx % 3) * 320, (idx // 3) * 240
        image = Image.fromarray(uint8(tensor))
        image.thumbnail((308, 210), Image.Resampling.LANCZOS)
        draw.text((x + 6, y + 5), caption, fill="white")
        canvas.paste(image, (x + 6, y + 22))
    canvas.save(path)


@torch.inference_mode()
def evaluate(model, paths, get_coarse, args, device):
    perceptual = None
    if args.lpips:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "cache"))
        import lpips

        perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    rows, diagnostics = [], []
    for idx, path in enumerate(paths):
        source, target, baseline, mask = (item.to(device) for item in load_scene(path))
        prepared = prepare_source(source, get_coarse(path).to(device), mask)
        albedo, source_light, target_light = model(source, prepared)
        linear, _, _, source_prior, target_prior = prepared
        size = source.shape[-2:]
        fixed = to_display(linear / upsample(source_prior, size) * upsample(target_prior, size))
        learned = to_display(albedo * target_light)
        target_linear = to_linear(target)
        target_prior = upsample(luminance(smooth_rgb(target_linear, mask)).clamp_min(0.04).sqrt(), size)
        other_albedo = model.surface(target, target_linear, target_prior)
        fixed_albedo = linear / upsample(source_prior, size)
        diagnostics.append({
            "source_reconstruction_mae": masked_mean((to_display(albedo * source_light) - source).abs() * 0.5, mask).item(),
            "fixed_albedo_log_difference": masked_mean(
                ((fixed_albedo + 0.03).log() - (target_linear / target_prior + 0.03).log()).abs(), mask
            ).item(),
            "learned_albedo_log_difference": masked_mean(
                ((albedo + 0.03).log() - (other_albedo + 0.03).log()).abs(), mask
            ).item(),
        })
        change = ((target - source) * 0.5).mean(dim=1, keepdim=True)
        bright = (change > 0.10) & (mask > 0)
        stable = (change.abs() < 0.03) & (mask > 0)
        for method, raw in zip(METHODS, (baseline, fixed, learned), strict=True):
            image = (raw + 1) * mask - 1
            row = {"scene": path.parent.name, "method": method}
            row.update(metrics(image, target, mask))
            row.update(score_regions(image, target, bright, stable))
            row["stable_edge_mae"] = stable_edge_mae(image, target, stable)
            if perceptual is not None:
                row["lpips"] = perceptual(image, target).item()
            rows.append(row)
        if idx < args.panels:
            save_preview(args.output / f"{path.parent.name}_decomposition.png", (
                ("Source photo", source), ("Learned albedo", to_display(0.5 * albedo)),
                ("Learned source shading", to_display(source_light)),
                ("Real target", target), ("Albedo x target shading", (learned + 1) * mask - 1),
                ("Predicted target shading", to_display(target_light)),
            ))
        print(f"Scored {idx + 1}/{len(paths)}: {path.parent.name}", flush=True)
    return rows, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUTPUTS / "crop_train_cache")
    parser.add_argument("--eval", type=Path, default=OUTPUTS / "baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--panels", type=int, default=1)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    training, evaluation = scene_files(args.train), scene_files(args.eval)[:args.eval_limit]
    if args.steps < 1 or not training or not evaluation or not all(p.is_file() for p in training + evaluation):
        parser.error("Use a positive update count and complete training and evaluation caches")
    if {p.parent.name for p in training} & {p.parent.name for p in evaluation}:
        parser.error("Training and evaluation scenes must differ")
    args.output = args.output or OUTPUTS / f"ian_decomposition_seed{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ian = load_ian(ROOT / "IAN", ROOT / "IAN/pretrained/MutliIllumination.pth", device)
    ian.requires_grad_(False)
    align = ian.forward.__func__.__globals__["align_corners"]

    @lru_cache(maxsize=48)
    @torch.no_grad()
    def get_coarse(path):
        source = load_scene(path)[0].to(device)
        return run_ian_coarse(ian, source, align).cpu()

    with torch.no_grad():
        sample = load_scene(evaluation[0])[0].to(device)
        torch.testing.assert_close(run_ian_coarse(ian, sample, align), ian([sample])[1], atol=0, rtol=0)
    print("Verified that the first two stages match native IAN exactly.", flush=True)
    torch.manual_seed(args.seed)
    model = IntrinsicDecoder().to(device)
    history = train(model, training, get_coarse, args, device)
    torch.save({"state_dict": model.state_dict(), "seed": args.seed, "steps": args.steps},
               args.output / "intrinsic_decoder.pt")
    write_csv(args.output / "training_loss.csv", history)
    rows, diagnostics = evaluate(model.eval(), evaluation, get_coarse, args, device)
    write_csv(args.output / "metrics.csv", rows)
    averages = mean_metrics(rows, METHODS)
    for method in METHODS:
        values = [r["stable_edge_mae"] for r in rows if r["method"] == method and r["stable_edge_mae"] is not None]
        averages[method]["stable_edge_mae"] = sum(values) / len(values) if values else None
    summary = {
        "seed": args.seed, "steps": args.steps, "training_scenes": [p.parent.name for p in training],
        "evaluation_scenes": [p.parent.name for p in evaluation],
        "trainable_parameters": sum(param.numel() for param in model.parameters()),
        "decomposition_diagnostics": {key: sum(item[key] for item in diagnostics) / len(diagnostics)
                                      for key in diagnostics[0]},
        "metrics": averages,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
