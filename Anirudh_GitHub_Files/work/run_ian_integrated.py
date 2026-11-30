"""Train a whole-image-guided crop adapter inside IAN's final RGB decoder."""

import argparse
import json
import os
from pathlib import Path
import random

import torch
from torch import nn

from run_baseline import load_ian, metrics
from run_crop_experiment import (
    IMPLICIT_METHODS,
    OUTPUTS,
    ROOT,
    blend_axis,
    load_scene,
    make_refiner,
    mean_metrics,
    patch,
    scene_files,
    score_regions,
    starts,
    thumbnail,
    write_csv,
)


GRID_METHOD = "whole_image_guided"


class GuidedRGBHead(nn.Module):
    """Fuse a crop-wise correction into IAN features before its pretrained RGB readout."""

    def __init__(self, readout, method, crop, stride):
        super().__init__()
        self.readout = readout
        self.project = nn.Conv2d(readout.in_channels, 6, 1)
        self.expand = nn.Conv2d(3, readout.in_channels, 1, bias=False)
        self.refiner = make_refiner(method)
        self.crop = crop
        self.stride = stride

    def guide(self, coarse_features, image_size):
        return self.refiner.guide(self.project(coarse_features), image_size)

    def correction(self, features, guide, origin, image_size):
        return self.refiner.correction(
            self.project(features), guide, origin=origin, image_size=image_size
        )

    def predict_patch(self, features, guide, origin, image_size):
        correction = self.correction(features, guide, origin, image_size)
        return self.readout(features + self.expand(correction))

    def forward(self, features):
        height, width = image_size = features.shape[-2:]
        guide = self.guide(thumbnail(features), image_size)
        weight = blend_axis(min(height, self.crop), features.device)[:, None] * blend_axis(
            min(width, self.crop), features.device
        )[None, :]
        correction = features.new_zeros((features.shape[0], 3, height, width))
        coverage = features.new_zeros((1, 1, height, width))
        for top in starts(height, self.crop, self.stride):
            for left in starts(width, self.crop, self.stride):
                update = self.correction(
                    patch(features, top, left, self.crop),
                    patch(guide, top, left, self.crop),
                    (top, left),
                    image_size,
                )
                patch(correction, top, left, self.crop).add_(update * weight)
                patch(coverage, top, left, self.crop).add_(weight)
        return self.readout(features + self.expand(correction / coverage))


@torch.no_grad()
def read_decoder_features(ian, source):
    """Collect the input to the last RGB convolution using IAN's native forward pass."""
    features = []

    def capture(_module, inputs):
        features.append(inputs[0])

    handle = ian.rgb_decoder3.prdct[-1].register_forward_pre_hook(capture)
    try:
        ian([source])
    finally:
        handle.remove()
    return features[0]


def train(ian, head, paths, args, device):
    rng = random.Random(args.seed)
    optimizer = torch.optim.Adam(
        (parameter for parameter in head.parameters() if parameter.requires_grad), lr=args.lr
    )
    history = []
    while len(history) < args.steps:
        order = list(paths)
        rng.shuffle(order)
        for path in order:
            source, target, _, mask = load_scene(path)
            source, target, mask = (tensor.to(device) for tensor in (source, target, mask))
            features = read_decoder_features(ian, source)
            height, width = image_size = features.shape[-2:]
            coarse_features = thumbnail(features)
            for _ in range(min(5, args.steps - len(history))):
                top = rng.randrange(max(0, height - args.crop) + 1)
                left = rng.randrange(max(0, width - args.crop) + 1)
                guide = head.guide(coarse_features, image_size)
                residual = head.predict_patch(
                    patch(features, top, left, args.crop),
                    patch(guide, top, left, args.crop),
                    (top, left),
                    image_size,
                )
                if ian.short_connection:
                    residual = residual + patch(source, top, left, args.crop)
                expected = patch(target, top, left, args.crop)
                valid = patch(mask, top, left, args.crop)[..., 1:-1, 1:-1]
                # The native 3 x 3 readout needs a one-pixel halo at training crop borders.
                error = (residual.clamp(-1, 1) - expected).abs()[..., 1:-1, 1:-1]
                loss = (error * valid).sum() / (3 * valid.sum()).clamp_min(1)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                history.append({"step": len(history) + 1, "masked_l1": loss.item()})
                if len(history) in (1, args.steps) or len(history) % 50 == 0:
                    print(f"Update {len(history)}/{args.steps}, masked L1 = {loss.item():.5f}", flush=True)
            if len(history) == args.steps:
                break
    return history


@torch.inference_mode()
def evaluate(ian, paths, args, device):
    perceptual = None
    if args.lpips:
        os.environ.setdefault("TORCH_HOME", str(ROOT / "cache"))
        import lpips

        perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    rows = []
    method = f"integrated_{args.method}"
    for path in paths:
        source, target, baseline, mask = (tensor.to(device) for tensor in load_scene(path))
        prediction = ian([source])[0].clamp(-1, 1)
        prediction = (prediction + 1) * mask - 1
        change = ((target - source) * 0.5).mean(dim=1, keepdim=True)
        bright = (change > 0.10) & (mask > 0)
        stable = (change.abs() < 0.03) & (mask > 0)
        for name, image in (("IAN", baseline), (method, prediction)):
            row = {"scene": path.parent.name, "method": name}
            row.update(metrics(image, target, mask))
            row.update(score_regions(image, target, bright, stable))
            if perceptual is not None:
                row["lpips"] = perceptual(image, target).item()
            rows.append(row)
        print(f"Scored {path.parent.name}", flush=True)
    return rows, ("IAN", method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUTPUTS / "crop_train_cache")
    parser.add_argument("--eval", type=Path, default=OUTPUTS / "baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--method", choices=(GRID_METHOD, *IMPLICIT_METHODS), default=IMPLICIT_METHODS[1])
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--lpips", action="store_true")
    args = parser.parse_args()
    if not (3 <= args.crop and 1 <= args.stride <= args.crop and args.steps > 0):
        parser.error("Use crop >= 3, 1 <= stride <= crop, and positive steps")
    training = scene_files(args.train)
    evaluation = scene_files(args.eval)[:args.eval_limit]
    if not training or not evaluation or not all(path.is_file() for path in training + evaluation):
        parser.error("Both cache directories must contain complete sets of scene tensors.npz")
    if {path.parent.name for path in training} & {path.parent.name for path in evaluation}:
        parser.error("Training and evaluation scenes must be different")

    if args.output is None:
        args.output = OUTPUTS / f"ian_integrated_{args.method}_seed{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ian = load_ian(ROOT / "IAN", ROOT / "IAN/pretrained/MutliIllumination.pth", device)
    ian.requires_grad_(False)
    torch.manual_seed(args.seed)
    head = GuidedRGBHead(ian.rgb_decoder3.prdct[-1], args.method, args.crop, args.stride).to(device)
    history = train(ian, head, training, args, device)

    # Install the trained adapter at the original readout slot for IAN's own forward pass.
    ian.rgb_decoder3.prdct[-1] = head.eval()
    torch.save({
        "head_state_dict": head.state_dict(),
        "method": args.method,
        "seed": args.seed,
        "steps": args.steps,
        "crop": args.crop,
        "stride": args.stride,
    }, args.output / "integrated_head.pt")
    write_csv(args.output / "training_loss.csv", history)
    load_scene.cache_clear()
    rows, methods = evaluate(ian, evaluation, args, device)
    write_csv(args.output / "metrics.csv", rows)
    summary = {
        "method": args.method,
        "seed": args.seed,
        "steps": args.steps,
        "crop": args.crop,
        "stride": args.stride,
        "training_scenes": [path.parent.name for path in training],
        "evaluation_scenes": [path.parent.name for path in evaluation],
        "trainable_parameters": sum(p.numel() for p in head.parameters() if p.requires_grad),
        "metrics": mean_metrics(rows, methods),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Results saved in {args.output}", flush=True)


if __name__ == "__main__":
    main()
