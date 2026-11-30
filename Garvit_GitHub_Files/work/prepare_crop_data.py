"""Prepare full-resolution MIT training pairs for the crop experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import time
import zipfile

import numpy as np
import torch

from fetch_data import RangeReader, fetch_member
from run_baseline import load_ian, load_pair


ROOT = Path(__file__).resolve().parent
FILES = {"dir_0_mip2.jpg", "dir_17_mip2.jpg", "meta.json"}


def choose_scenes(metadata, count, seed):
    entries = json.loads(metadata.read_text())
    rng = random.Random(seed)
    rng.shuffle(entries)
    groups = {}
    used_rooms = set()
    for scene in entries:
        building, room = scene["building"], scene["room"]
        if scene["name"].startswith("everett") or (building, room) in used_rooms:
            continue
        used_rooms.add((building, room))
        groups.setdefault((building, scene["room_type"]), []).append(scene["name"])
    if not 1 <= count <= len(used_rooms):
        raise ValueError(f"Choose between 1 and {len(used_rooms)} training scenes")
    selected = []
    while len(selected) < count:
        for group in groups.values():
            if group:
                selected.append(group.pop())
            if len(selected) == count:
                break
    return selected


def fetch_scene(scene, raw):
    folder = raw / scene
    if all((folder / name).is_file() for name in FILES):
        return folder
    url = f"https://data.csail.mit.edu/multilum/{scene}/{scene}_mip2_jpg.zip"
    for attempt in range(3):
        try:
            with zipfile.ZipFile(RangeReader(url)) as archive:
                members = {
                    Path(info.filename).name: info
                    for info in archive.infolist()
                    if Path(info.filename).parent.name == scene
                }
            for name in sorted(FILES):
                fetch_member(url, members[name], raw)
            return folder
        except (OSError, RuntimeError, ValueError, KeyError, zipfile.BadZipFile):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--local-only", action="store_true", help="Use complete training scenes already on disk")
    parser.add_argument("--metadata", type=Path, default=ROOT / "multi_illumination/scenes.json")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/mit")
    parser.add_argument("--repo", type=Path, default=ROOT / "IAN")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "IAN/pretrained/MutliIllumination.pth")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "outputs/crop_train_cache")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    if args.local_only:
        scenes = sorted(
            folder.name for folder in args.raw.iterdir()
            if folder.is_dir() and not folder.name.startswith("everett")
            and all((folder / name).is_file() for name in FILES)
        )[:args.scenes]
        if not scenes:
            parser.error("--local-only requires at least one complete non-Everett scene")
    else:
        scenes = choose_scenes(args.metadata, args.scenes, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Selected {len(scenes)} training scenes: {', '.join(scenes)}", flush=True)
    model = None
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = {
            scene: pool.submit(fetch_scene, scene, args.raw)
            for scene in scenes
            if not (args.output / scene / "tensors.npz").is_file()
        }
        for index, scene in enumerate(scenes, 1):
            if scene not in pending:
                print(f"{index}/{len(scenes)} {scene}: cached", flush=True)
                continue
            pair = pending[scene].result()
            if model is None:
                model = load_ian(args.repo, args.checkpoint, args.device)
            source, target, mask = load_pair(pair)
            with torch.inference_mode():
                prediction = model([source.to(args.device)])[0].cpu()
                baseline = (prediction + 1) * mask - 1
            dest = args.output / scene
            dest.mkdir(exist_ok=True)
            temp = dest / "tensors.tmp.npz"
            # RGB source and target come from 8-bit JPEG. Store them losslessly as bytes.
            np.savez_compressed(
                temp,
                source=((source + 1) * 127.5).round().byte().numpy(),
                target=((target + 1) * 127.5).round().byte().numpy(),
                baseline=baseline.numpy(),
                mask=mask.byte().numpy(),
            )
            temp.replace(dest / "tensors.npz")
            print(f"{index}/{len(scenes)} {scene}: {source.shape[-2]}x{source.shape[-1]}", flush=True)
    manifest = {"lighting": "dir_0 to dir_17", "seed": args.seed, "scenes": scenes}
    (args.output / "split.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
