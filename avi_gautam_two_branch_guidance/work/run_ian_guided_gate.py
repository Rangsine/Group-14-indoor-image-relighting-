"""Train a two-branch IAN model with a CNN gate on its full-resolution decoder."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random

import torch
from torch import nn
from torch.nn import functional as F

from run_baseline import load_ian
from run_crop_experiment import (
    OUTPUTS,
    ROOT,
    CropRefiner,
    blend_axis,
    load_scene,
    mean_metrics,
    patch,
    scene_files,
    starts,
    thumbnail,
    write_csv,
)
from run_ian_integrated import evaluate


METHOD = "guided_gate"


class GuidanceCNN(CropRefiner):
    """Predict a gain on IAN's coarse feature contribution from source and coarse RGB."""

    def __init__(self, crop, stride):
        super().__init__()
        self.crop = crop
        self.stride = stride
        self.detail[-1] = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.zeros_(self.detail[-1].weight)
        nn.init.zeros_(self.detail[-1].bias)

    def gate_delta(self, pair, guide):
        return 0.5 * torch.tanh(self.detail(torch.cat((pair, guide), dim=1)))

    def forward(self, pair):
        height, width = image_size = pair.shape[-2:]
        guide = self.guide(thumbnail(pair), image_size)
        weight = blend_axis(min(height, self.crop), pair.device)[:, None] * blend_axis(
            min(width, self.crop), pair.device
        )[None, :]
        coverage = pair.new_zeros((1, 1, height, width))
        delta = pair.new_zeros((pair.shape[0], 1, height, width))
        for top in starts(height, self.crop, self.stride):
            for left in starts(width, self.crop, self.stride):
                update = self.gate_delta(
                    patch(pair, top, left, self.crop), patch(guide, top, left, self.crop)
                )
                patch(delta, top, left, self.crop).add_(update * weight)
                patch(coverage, top, left, self.crop).add_(weight)
        return delta / coverage


class GatedIAN(nn.Module):
    def __init__(self, ian, guidance, align_corners, *, parallel_guidance=True):
        super().__init__()
        self.ian = ian
        self.guidance = guidance
        self.align_corners = align_corners
        self.parallel_guidance = parallel_guidance
        self.guidance_stream = None

    def _run_ian(self, inputs, at_fusion, *, on_pair=None):
        decoder = self.ian.rgb_decoder3
        pair = None
        coarse = None

        def capture_pair(_module, args):
            nonlocal pair
            # IAN's full-resolution encoder receives source RGB and upsampled half-resolution RGB.
            pair = args[0]
            if on_pair is not None:
                on_pair(pair)

        def capture_coarse(_module, args):
            nonlocal coarse
            coarse = args[3]

        def fuse(_module, args):
            fused = args[0]
            upsampled = F.interpolate(
                coarse, size=fused.shape[-2:], mode="bilinear", align_corners=self.align_corners
            )
            return at_fusion(pair, upsampled, fused)

        with ExitStack() as hooks:
            for module, hook in (
                (self.ian.rgb_encoder3, capture_pair),
                (decoder, capture_coarse),
                (decoder.prdct, fuse),
            ):
                hooks.callback(module.register_forward_pre_hook(hook).remove)
            return self.ian(inputs)

    @torch.no_grad()
    def capture(self, source):
        features = None

        def record(pair, coarse, fused):
            nonlocal features
            # The first activation in the native prediction head is in-place.
            features = pair, coarse, fused.clone()

        self._run_ian([source], record)
        return features

    def forward(self, inputs):
        delta = None
        main_stream = None
        branch_stream = None
        if self.parallel_guidance and inputs[0].is_cuda:
            device = inputs[0].device
            main_stream = torch.cuda.current_stream(device)
            if self.guidance_stream is None or self.guidance_stream.device != device:
                self.guidance_stream = torch.cuda.Stream(device=device)
            branch_stream = self.guidance_stream

        def start_guidance(pair):
            nonlocal delta
            if branch_stream is None:
                delta = self.guidance(pair)
                return
            # The coarse RGB prediction is ready on IAN's stream. From here,
            # the guidance CNN and the full-resolution IAN branch can overlap.
            branch_stream.wait_stream(main_stream)
            pair.record_stream(branch_stream)
            with torch.cuda.stream(branch_stream):
                delta = self.guidance(pair)

        def apply_gate(_pair, coarse, fused):
            if branch_stream is not None:
                main_stream.wait_stream(branch_stream)
                delta.record_stream(main_stream)
            # Native fusion already contains coarse with weight 1.
            return (fused + delta * coarse,)

        try:
            return self._run_ian(inputs, apply_gate, on_pair=start_guidance)
        except BaseException:
            if branch_stream is not None:
                main_stream.wait_stream(branch_stream)
            raise


def train(model, paths, args, device):
    rng = random.Random(args.seed)
    optimizer = torch.optim.Adam(model.guidance.parameters(), lr=args.lr)
    history = []
    while len(history) < args.steps:
        order = list(paths)
        rng.shuffle(order)
        for path in order:
            source, target, _, mask = load_scene(path)
            source, target, mask = (tensor.to(device) for tensor in (source, target, mask))
            pair, coarse, fused = model.capture(source)
            height, width = image_size = pair.shape[-2:]
            coarse_pair = thumbnail(pair)
            for _ in range(min(5, args.steps - len(history))):
                top = rng.randrange(max(0, height - args.crop) + 1)
                left = rng.randrange(max(0, width - args.crop) + 1)
                pair_crop, coarse_crop, fused_crop, source_crop, target_crop, valid = (
                    patch(tensor, top, left, args.crop)
                    for tensor in (pair, coarse, fused, source, target, mask)
                )
                guide = patch(model.guidance.guide(coarse_pair, image_size), top, left, args.crop)
                delta = model.guidance.gate_delta(pair_crop, guide)
                prediction = model.ian.rgb_decoder3.prdct(fused_crop + delta * coarse_crop)
                if model.ian.short_connection:
                    prediction = prediction + source_crop
                # IAN's retained prediction head has two 3 x 3 convolutions.
                interior = (..., slice(2, -2), slice(2, -2))
                error = (prediction.clamp(-1, 1) - target_crop).abs()[interior]
                valid = valid[interior]
                loss = (error * valid).sum() / (3 * valid.sum()).clamp_min(1)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at update {len(history) + 1}")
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
def verify_identity(model, path, device):
    source = load_scene(path)[0].to(device)
    original = model.ian([source])[0]
    torch.testing.assert_close(model([source])[0], original, rtol=0, atol=0)
    print("Verified that the initial gate reproduces original IAN exactly.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=OUTPUTS / "crop_train_cache")
    parser.add_argument("--eval", type=Path, default=OUTPUTS / "baseline")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--stride", type=int, default=192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--score-only", action="store_true", help="Score a trained guidance CNN")
    parser.add_argument("--checkpoint", type=Path, help="Read a checkpoint from this path in --score-only mode")
    parser.add_argument("--serial-guidance", action="store_true", help="Run both branches on the same CUDA stream")
    parser.set_defaults(method=METHOD)
    args = parser.parse_args()
    if not (args.crop >= 5 and 1 <= args.stride <= args.crop and args.steps > 0):
        parser.error("Use crop >= 5, 1 <= stride <= crop, and positive steps")
    if args.eval_limit is not None and args.eval_limit < 1:
        parser.error("--eval-limit must be positive")
    if args.checkpoint is not None and not args.score_only:
        parser.error("--checkpoint requires --score-only")
    training = scene_files(args.train)
    evaluation = scene_files(args.eval)[:args.eval_limit]
    if not training or not evaluation or not all(path.is_file() for path in training + evaluation):
        parser.error("Both cache directories must contain complete sets of scene tensors.npz")
    if {path.parent.name for path in training} & {path.parent.name for path in evaluation}:
        parser.error("Training and evaluation scenes must be different")

    parallel_guidance = args.device == "cuda" and not args.serial_guidance
    execution = "parallel" if parallel_guidance else "serial"
    if args.output is None:
        args.output = OUTPUTS / f"ian_guided_gate_{execution}_seed{args.seed}"
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ian = load_ian(ROOT / "IAN", ROOT / "IAN/pretrained/MutliIllumination.pth", device)
    ian.requires_grad_(False)
    align_corners = ian.rgb_decoder3.forward.__func__.__globals__["align_corners"]
    torch.manual_seed(args.seed)
    model = GatedIAN(
        ian, GuidanceCNN(args.crop, args.stride).to(device), align_corners,
        parallel_guidance=parallel_guidance,
    )
    checkpoint = args.checkpoint or args.output / "guidance_cnn.pt"
    settings = {key: getattr(args, key) for key in ("seed", "steps", "crop", "stride", "lr")}
    train_names = [path.parent.name for path in training]
    if args.score_only:
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        if saved["settings"] != settings or saved["training_scenes"] != train_names:
            parser.error("Checkpoint settings or training scenes differ from this run")
        model.guidance.load_state_dict(saved["state_dict"])
    else:
        verify_identity(model, evaluation[0], device)
        history = train(model, training, args, device)
        torch.save({
            "state_dict": model.guidance.state_dict(),
            "settings": settings,
            "training_scenes": train_names,
        }, checkpoint)
        write_csv(args.output / "training_loss.csv", history)

    load_scene.cache_clear()
    print(f"Scoring with {execution} guidance.", flush=True)
    rows, methods = evaluate(model.eval(), evaluation, args, device)
    write_csv(args.output / "metrics.csv", rows)
    summary = {
        "method": METHOD,
        "guidance_execution": execution,
        **settings,
        "training_scenes": train_names,
        "evaluation_scenes": [path.parent.name for path in evaluation],
        "trainable_parameters": sum(p.numel() for p in model.guidance.parameters()),
        "metrics": mean_metrics(rows, methods),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
