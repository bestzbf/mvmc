#!/usr/bin/env python3
"""Run the downloaded ModelScope 195500 release on RGB observations."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .download_default_checkpoint import WEIGHT
else:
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

    output = args.output
    index_path = output / "inference.json"
    occupied = f"prediction directory already contains a run: {output}; choose a fresh --output"
    if index_path.exists() or any(path.stem[5:].isdigit() for path in output.glob("clip_*.pt")):
        parser.error(occupied)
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
    infer_args = ["--manifest", str(manifest), "--checkpoint", str(checkpoint), "--device", device]
    if device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this PyTorch environment. Use --device cpu or install CUDA PyTorch.")
        # Some CUDA/cuDNN combinations cannot build a plan for this model's
        # attention shapes. Keep PyTorch's other SDPA backends available.
        torch.backends.cuda.enable_cudnn_sdp(False)
        infer_args.extend(("--amp", "--amp-dtype", args.amp_dtype))

    sys.path.insert(0, str(runtime))
    from multicamera4rc.infer import main as infer

    output.mkdir(parents=True, exist_ok=True)
    try:
        with index_path.open("x") as index:
            json.dump({"stage": "running", "prediction_files": []}, index)
    except FileExistsError:
        parser.error(occupied)
    # The released inference runtime writes its index before the predictions.
    # Publish the final index only after it returns and every file is present.
    with TemporaryDirectory(prefix=".inference-", dir=output) as directory:
        staging = Path(directory)
        infer(infer_args + ["--output", str(staging)])
        files = sorted(staging.glob("clip_*.pt"))
        if not files:
            raise RuntimeError("the default-weight runtime returned no predictions")
        report_path = staging / index_path.name
        report = json.loads(report_path.read_text())
        report.update(stage="complete", prediction_files=[file.name for file in files])
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        for file in files:
            file.replace(output / file.name)
        report_path.replace(index_path)
    print(json.dumps({"stage": "complete", "output": str(output), "predictions": len(files)}))
    return output


if __name__ == "__main__":
    main()
