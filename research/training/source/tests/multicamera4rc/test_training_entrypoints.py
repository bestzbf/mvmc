import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from multicamera4rc import evaluate, export, train
from multicamera4rc.demo import make_demo_dataset
from multicamera4rc.distributed import average_microbatch_metrics


def test_manifest_resume_requires_acknowledging_a_changed_stream(tmp_path):
    manifest = make_demo_dataset(tmp_path / "data")
    base = ["--manifest", str(manifest), "--preset", "tiny", "--device", "cpu", "--cpu-threads", "1"]
    first = train.main(base + ["--steps", "1", "--source-count", "1", "--max-source-time-pairs", "3",
                               "--output", str(tmp_path / "first")])
    manifest.write_text(manifest.read_text() + "\n")
    resume = base + ["--resume", str(first), "--steps", "2", "--output", str(tmp_path / "resumed")]
    with pytest.raises(ValueError, match="manifest changed"):
        train.main(resume)
    accepted = train.main(resume + ["--reset-data-cursor"])
    old = torch.load(first, map_location="cpu", weights_only=True)
    new = torch.load(accepted, map_location="cpu", weights_only=True)
    assert old["training_state"]["manifest_sha256"] != new["training_state"]["manifest_sha256"]
    assert new["training_state"]["optimizer_updates"] == 2
    assert new["training_state"]["source_count"] == 1
    assert new["training_state"]["max_source_time_pairs"] == 3


def test_nonfinite_diagnostics_keep_the_accumulated_metrics_json_serializable():
    rows = [{"loss": 2., "depth_abs_rel": 3.}, {"loss": 4., "depth_abs_rel": None}]
    assert json.loads(json.dumps(average_microbatch_metrics(rows), allow_nan=False)) == {
        "loss": 3., "depth_abs_rel": None,
    }


def test_renderer_validation_drops_training_augmentations_and_checks_root(tmp_path, monkeypatch):
    from types import SimpleNamespace

    settings = dict(supervision="dense", augmentation={"probability": .3},
                    photometric_augmentation={"probability": .8})
    train_root, val_root = tmp_path / "train", tmp_path / "heldout"
    train_config, val_config = tmp_path / "train.json", tmp_path / "val.json"
    train_config.write_text(json.dumps({**settings, "sources": [
        dict(root=str(train_root), adapter="syn4d", split="train")]}))
    val_config.write_text(json.dumps({**settings, "sources": [
        dict(root=str(val_root), adapter="syn4d", split="val")]}))
    configs = []

    def create(config):
        configs.append(config)
        return SimpleNamespace(sources=[dict(pool=[("shared_name", 2)], dense_kind="syn4d")])

    monkeypatch.setattr(evaluate, "create_dataset", create)
    _, train_count, val_count = evaluate.renderer_validation_datasets(train_config, val_config)
    assert (train_count, val_count) == (1, 1)
    assert configs[0]["photometric_augmentation"]["probability"] == .8
    assert {"augmentation", "photometric_augmentation"}.isdisjoint(configs[1])
    with pytest.raises(ValueError, match="overlap training"):
        evaluate.renderer_validation_datasets(train_config)


def test_export_rejects_unpublished_inference(tmp_path, capsys):
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "inference.json").write_text(json.dumps(dict(stage="running", prediction_files=[])))
    (pred / "clip_000000.pt").touch()
    with pytest.raises(SystemExit) as error:
        export.main(["--predictions", str(pred), "--output", str(tmp_path / "ply")])
    assert error.value.code == 2
    assert "Inference is incomplete" in capsys.readouterr().err


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires CPU Gloo")
def test_distributed_step_with_frozen_supervision_on_one_rank(tmp_path):
    script = tmp_path / "validate_backward.py"
    script.write_text('''
from datetime import timedelta
from types import SimpleNamespace
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from multicamera4rc.train import _TrainingStep

class Motion(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion = nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(intrinsics_sharing="none")

    def forward(self, images, *args, **kwargs):
        return {"value": self.motion * images}

def criterion(prediction, targets):
    value = prediction["value"]
    return {"loss": value if targets["motion_valid"] else value.detach()}

dist.init_process_group("gloo", timeout=timedelta(seconds=20))
rank = dist.get_rank()
model = Motion()
step = DistributedDataParallel(_TrainingStep(model, criterion, distributed_device=torch.device("cpu")),
                               find_unused_parameters=True)
for valid, expected in ((rank == 0, 0.5), (False, None), (True, 1.)):
    model.zero_grad(set_to_none=True)
    loss, _ = step(torch.ones(()), None, None, None, None, None, {"motion_valid": valid}, False)
    loss.backward()
    grad = model.motion.grad
    assert (grad is None if expected is None else grad.item() == expected)
dist.destroy_process_group()
''')
    source = Path(train.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(source), "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "-m", "torch.distributed.run", "--rdzv-backend=c10d",
               "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
               "--nproc-per-node=2", str(script)]
    result = subprocess.run(command, capture_output=True, text=True, env=env, timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
