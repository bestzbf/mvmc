#!/usr/bin/env python3
"""Run the downloaded ModelScope 195500 release on RGB observations."""

import argparse
from pathlib import Path
import sys

from download_default_checkpoint import WEIGHT


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, default=Path("weights/mvmc-default"),
                        help="Output directory used by download_default_checkpoint.py")
    parser.add_argument("--manifest", type=Path, help="RGB observation manifest; defaults to the downloaded demo")
    parser.add_argument("--output", type=Path, default=Path("outputs/default_demo"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--amp-dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    args = parser.parse_args(argv)

    release = args.release_dir.resolve()
    runtime = release / "runtime"
    checkpoint = release / WEIGHT
    if not checkpoint.is_file() or not (runtime / "multicamera4rc" / "infer.py").is_file():
        parser.error("Run python scripts/download_default_checkpoint.py first and use the matching --release-dir.")
    manifest = args.manifest or release / "demo" / "observations.json"
    if not manifest.is_file():
        parser.error(f"RGB manifest does not exist: {manifest}")

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    infer_args = ["--manifest", str(manifest), "--checkpoint", str(checkpoint),
                  "--output", str(args.output), "--device", device]
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment. Use --device cpu or install CUDA PyTorch.")
        # Some CUDA/cuDNN combinations cannot build a plan for this model's
        # attention shapes. Keep PyTorch's other SDPA backends available.
        torch.backends.cuda.enable_cudnn_sdp(False)
        infer_args.extend(("--amp", "--amp-dtype", args.amp_dtype))

    sys.path.insert(0, str(runtime))
    from multicamera4rc.infer import main as infer

    return infer(infer_args)


if __name__ == "__main__":
    main()
