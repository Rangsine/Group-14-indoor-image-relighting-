"""Run the Group 14 relighting comparison on a CUDA-equipped PC."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
IAN = WORK / "IAN"
MIT = WORK / "multi_illumination"
CHECKPOINT = IAN / "pretrained" / "MutliIllumination.pth"
CHECKPOINT_SHA256 = "56684590de2547b130ebf4ab49f1ae5e54467f1fc1110842afcc6d3ce9d05d06"
IAN_COMMIT = "3bb1c67250f907d285700164d370b5e349cdeed1"
MIT_COMMIT = "a85aa9253065ff836ea97ba1a04b14259a06b3e0"


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def cuda_check():
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check nvidia-smi and install the CUDA 12.8 "
            "PyTorch build from the README."
        )
    # Execute CUDA kernels to catch architecture mismatches before any downloads.
    convolution = torch.nn.Conv2d(3, 8, 3, device="cuda")
    image = torch.ones(1, 3, 16, 16, device="cuda")
    convolution(image).mean().backward()
    torch.cuda.synchronize()
    print(f"GPU check passed: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"PyTorch {torch.__version__}, torchvision {torchvision.__version__}, CUDA {torch.version.cuda}", flush=True)


def checkout(url, path, revision):
    if (path / ".git").is_dir():
        head = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True,
        )
        if head.returncode == 0:
            if head.stdout.strip() != revision:
                raise RuntimeError(f"{path} is on a different revision. Use a fresh ZIP extraction.")
            return
    elif path.exists():
        raise RuntimeError(f"{path} already exists outside this setup. Use a fresh ZIP extraction.")
    else:
        run("git", "init", path)
    run("git", "-C", path, "fetch", "--depth", "1", url, revision)
    run("git", "-C", path, "checkout", "--detach", "FETCH_HEAD")


def checkpoint():
    if CHECKPOINT.is_file():
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError(f"Unexpected IAN checkpoint at {CHECKPOINT}. Restore the original MIT checkpoint.")
        return

    import gdown

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    temporary = CHECKPOINT.with_suffix(".download")
    downloaded = gdown.download(id="129BkymjyPfqreM6NNZnw4Z8LGM5riuVD", output=str(temporary))
    if not downloaded or hashlib.sha256(temporary.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise RuntimeError("The MIT IAN checkpoint download failed or did not match the expected hash.")
    temporary.replace(CHECKPOINT)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def training_ready(path, count):
    metadata = read_json(path / "split.json")
    scenes = metadata.get("scenes", [])
    return (
        metadata.get("seed") == 42
        and metadata.get("lighting") == "dir_0 to dir_17"
        and len(set(scenes)) == count
        and all((path / scene / "tensors.npz").is_file() for scene in scenes)
    )


def evaluation_ready(path, count):
    metadata = read_json(path / "summary.json")
    return (
        metadata.get("checkpoint_sha256") == CHECKPOINT_SHA256
        and metadata.get("lighting") == "dir_0 to dir_17"
        and metadata.get("max_side") == 0
        and metadata.get("n_scenes") == count
        and len(list(path.glob("everett_*/tensors.npz"))) == count
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check the full pipeline with fewer scenes and steps")
    args = parser.parse_args()
    cuda_check()

    if args.smoke:
        n_train, n_eval, steps = 3, 2, 20
        output_root = ROOT / "outputs" / "pc_smoke"
    else:
        n_train, n_eval, steps = 18, 30, 600
        output_root = ROOT / "outputs"
    train = output_root / "crop_train_cache"
    evaluation = output_root / "baseline"
    results = output_root / "crop_experiment"
    needs_training_pairs = not training_ready(train, n_train)
    needs_evaluation_pairs = not evaluation_ready(evaluation, n_eval)

    if needs_training_pairs or needs_evaluation_pairs:
        checkout("https://github.com/NK-CS-ZZL/IAN.git", IAN, IAN_COMMIT)
        checkpoint()
    if needs_evaluation_pairs:
        run(sys.executable, WORK / "fetch_data.py", "--limit", n_eval)
        run(sys.executable, WORK / "run_baseline.py", "--max-side", 0, "--limit", n_eval,
            "--device", "cuda", "--output", evaluation)
        if not evaluation_ready(evaluation, n_eval):
            raise RuntimeError(f"Expected {n_eval} complete, full-resolution evaluation pairs in {evaluation}.")
    if needs_training_pairs:
        checkout("https://github.com/lmurmann/multi_illumination.git", MIT, MIT_COMMIT)
        run(sys.executable, WORK / "prepare_crop_data.py", "--scenes", n_train,
            "--device", "cuda", "--output", train)
        if not training_ready(train, n_train):
            raise RuntimeError(f"Expected {n_train} complete training pairs in {train}.")

    run(sys.executable, WORK / "run_crop_experiment.py", "--train", train, "--eval", evaluation,
        "--output", results, "--steps", steps, "--eval-limit", n_eval, "--device", "cuda", "--lpips")
    print(f"Results: {results}", flush=True)


if __name__ == "__main__":
    main()
