"""Model-only distribution, image IO and legacy checkpoint compatibility."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from multid4rt import MultiD4RT, MultiD4RTConfig
from multid4rt.checkpoint import read_checkpoint, save_checkpoint
from multid4rt.demo import make_demo_checkpoint, make_demo_input
from multid4rt.infer import main as infer_main


def test_inference_cli_imports_without_optional_project_components():
    root = Path(__file__).resolve().parents[2]
    script = """
import importlib.abc
import sys
class ModelOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'multicamera4rc':
            raise ImportError('old namespace: ' + fullname)
        if fullname.startswith(('multid4rt.datasets', 'multid4rt.train', 'multid4rt.losses',
                                'multid4rt.benchmarks', 'multid4rt.evaluate')):
            raise ImportError('removed dependency: ' + fullname)
sys.meta_path.insert(0, ModelOnly())
from multid4rt.__main__ import main
for arguments in (['--help'], ['infer', '--help'], ['demo', '--help'], ['visualize', '--help']):
    try:
        main(arguments)
    except SystemExit as exc:
        assert exc.code == 0, (arguments, exc.code)
"""
    result = subprocess.run([sys.executable, '-c', script], cwd=root,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_manifest_inference_keeps_shared_frame_gaps_and_ignores_label_paths(tmp_path):
    torch.set_num_threads(1)
    manifest = make_demo_input(tmp_path / 'images')
    data = json.loads(manifest.read_text())
    data['clips'][0]['targets'] = 'not_available.pt'
    data['clips'][0]['source_obs_idx'] = [1]
    manifest.write_text(json.dumps(data))
    checkpoint = make_demo_checkpoint(tmp_path / 'model.pt')
    output = tmp_path / 'prediction'
    infer_main(['--manifest', str(manifest), '--checkpoint', str(checkpoint), '--output', str(output),
                '--source-obs', '0', '3', '--query-times', '0', '10', '--device', 'cpu', '--cpu-threads', '1'])
    result = torch.load(output / 'clip_000000.pt', weights_only=True)
    assert result['clip_id'] == 'demo'
    assert result['time_idx'].tolist() == [[0, 5, 10, 0, 5, 10]]
    assert result['query_time_idx'].tolist() == [[0, 10]]
    assert result['source_obs_idx'].tolist() == [[0, 3]]
    assert result['trajectory'].shape == (1, 2, 2, 28, 42, 3)
    assert result['visibility'].shape == (1, 2, 2, 2, 28, 42)
    assert not result['displacement'][:, :, 0].any()
    assert torch.isfinite(result['trajectory']).all()
    assert not (manifest.parent / 'targets.pt').exists()


def test_manifest_sources_are_resolved_per_clip(tmp_path):
    manifest = make_demo_input(tmp_path / 'images')
    clip = json.loads(manifest.read_text())['clips'][0]
    manifest.write_text(json.dumps([dict(clip, source_obs_idx=[3, 0]), clip]))
    checkpoint = make_demo_checkpoint(tmp_path / 'tiny.pt')
    output = tmp_path / 'prediction'
    output.mkdir()
    (output / 'notes.txt').write_text('keep')
    (output / 'clip_annotation.pt').write_bytes(b'keep')
    infer_main(['--manifest', str(manifest), '--checkpoint', str(checkpoint), '--output', str(output),
                '--device', 'cpu', '--cpu-threads', '1'])
    first = torch.load(output / 'clip_000000.pt', weights_only=True)
    second = torch.load(output / 'clip_000001.pt', weights_only=True)
    assert first['source_obs_idx'].tolist() == [[3, 0]]
    assert second['source_obs_idx'].tolist() == [list(range(6))]
    report = json.loads((output / 'inference.json').read_text())
    assert report['stage'] == 'complete'
    assert report['prediction_files'] == ['clip_000000.pt', 'clip_000001.pt']
    assert (output / 'notes.txt').read_text() == 'keep'
    assert (output / 'clip_annotation.pt').read_bytes() == b'keep'


@pytest.mark.parametrize('filename', ['inference.json', 'clip_000001.pt'])
def test_inference_preserves_existing_run(tmp_path, filename):
    existing = tmp_path / filename
    existing.write_bytes(b'previous')
    with pytest.raises(SystemExit) as abort:
        infer_main(['--manifest', 'unused', '--checkpoint', 'unused', '--output', str(tmp_path)])
    assert abort.value.code == 2
    assert existing.read_bytes() == b'previous'


def test_interrupted_save_never_publishes_a_partial_prediction(tmp_path, monkeypatch):
    manifest = make_demo_input(tmp_path / 'images')
    checkpoint = make_demo_checkpoint(tmp_path / 'tiny.pt')
    output = tmp_path / 'prediction'
    def fail_after_header(payload, path):
        path.write_bytes(b'partial checkpoint')
        raise OSError('simulated full disk')
    monkeypatch.setattr(torch, 'save', fail_after_header)
    with pytest.raises(OSError, match='full disk'):
        infer_main(['--manifest', str(manifest), '--checkpoint', str(checkpoint), '--output', str(output),
                    '--device', 'cpu', '--cpu-threads', '1'])
    assert list(output.iterdir()) == [output / 'inference.json']
    assert json.loads((output / 'inference.json').read_text())['stage'] == 'running'


@pytest.mark.parametrize('entry', [['scripts/run_default_inference.py'], ['-m', 'scripts.run_default_inference']])
def test_default_weight_launcher_help(entry):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, *entry, '--help'], cwd=root, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '--release-dir' in result.stdout


@pytest.mark.parametrize('interrupted', [False, True])
def test_default_weight_launcher_publishes_complete_runs(tmp_path, interrupted):
    from scripts.download_default_checkpoint import WEIGHT

    release = tmp_path / 'release'
    runtime = release / 'runtime' / 'multicamera4rc'
    runtime.mkdir(parents=True)
    (runtime / '__init__.py').touch()
    (runtime / 'infer.py').write_text(
        "from pathlib import Path\n"
        "def main(argv):\n"
        "    output = Path(argv[argv.index('--output') + 1])\n"
        "    (output / 'inference.json').write_text('{}')\n"
        "    (output / 'clip_000000.pt').write_bytes(b'result')\n"
        f"    if {interrupted}:\n"
        "        raise OSError('simulated interruption')\n"
    )
    (release / WEIGHT).touch()
    manifest = tmp_path / 'input.json'
    manifest.write_text('{}')
    output = tmp_path / 'prediction'
    root = Path(__file__).resolve().parents[2]
    command = [sys.executable, 'scripts/run_default_inference.py', '--release-dir', str(release),
               '--device', 'cpu', '--manifest', str(manifest), '--output', str(output)]
    result = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    report = json.loads((output / 'inference.json').read_text())
    if interrupted:
        assert result.returncode != 0 and 'simulated interruption' in result.stderr
        assert report['stage'] == 'running' and not list(output.glob('clip_*.pt'))
    else:
        assert result.returncode == 0, result.stderr
        assert report['stage'] == 'complete' and report['prediction_files'] == ['clip_000000.pt']
        assert (output / 'clip_000000.pt').read_bytes() == b'result'


def test_old_native_checkpoint_retains_strict_coverage_and_numerical_outputs(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(6)
    config = MultiD4RTConfig.tiny(gradient_checkpointing=False, decoder_memory='target_time', time_origin='absolute')
    model = MultiD4RT(config).eval()
    path = tmp_path / 'old.pt'
    save_checkpoint(path, model)
    data = read_checkpoint(path)
    assert data['architecture'] == 'multid4rt'
    data['architecture'] = 'multicamera4rc'
    torch.save(data, path)
    restored = MultiD4RT.from_checkpoint(path).eval()
    assert restored.config == config
    image = torch.rand(1, 4, 3, 28, 42)
    cameras = torch.tensor([[0, 0, 1, 1]])
    times = torch.tensor([[101, 106, 101, 106]])
    with torch.inference_mode():
        expected = model(image, cameras, times, source_obs_idx=[0, 2])
        actual = restored(image, cameras, times, source_obs_idx=[0, 2])
    for key in ('depth', 'K', 'c2w', 'base_points', 'displacement', 'trajectory', 'visibility'):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    data['model'].pop('target_projection.weight')
    torch.save(data, path)
    with pytest.raises(ValueError, match='native checkpoint must cover the complete model'):
        MultiD4RT.from_checkpoint(path)


def test_readme_python_example_runs_with_documented_shapes():
    import ast

    root = Path(__file__).resolve().parents[2]
    readme = (root / 'README.md').read_text()
    python_section = readme.split('\n## 轻量 Python 接口\n', 1)[1].split('\n## ', 1)[0]
    snippet = python_section.split('```python\n', 1)[1].split('```', 1)[0]
    torch.set_num_threads(1)
    namespace = {}
    exec(compile(ast.parse(snippet), 'README.md example', 'exec'), namespace)
    assert namespace['pred']['trajectory'].shape == (1, 2, 3, 28, 42, 3)
    assert namespace['pred']['visibility'].shape == (1, 2, 3, 2, 28, 42)
