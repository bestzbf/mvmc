"""Real tiny-model CPU training across optimizer/LR migration boundaries."""

import json
from pathlib import Path

import pytest
import torch

from multicamera4rc import launch, train
from multicamera4rc.config import MultiCamera4RCConfig
from multicamera4rc.datasets.demo import make_demo_data
from multicamera4rc.schedule import LearningRatePlan


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    original = MultiCamera4RCConfig.tiny
    monkeypatch.setattr(MultiCamera4RCConfig, 'tiny', classmethod(
        lambda cls, **kwargs: original(refinement_dim=16, refinement_iterations=1,
                                      refinement_levels=1, **kwargs)))
    config = make_demo_data(tmp_path/'data')
    values = json.loads(config.read_text())
    values['epoch_size'] = 12
    config.write_text(json.dumps(values))
    base = ['--data-config', str(config), '--preset', 'tiny', '--device', 'cpu',
            '--cpu-threads', '1', '--source-count', '1',
            '--save-every', '1', '--seed', '71', '--no-checkpointing']

    def run(name, steps, *extra):
        path = train.main(base+['--output', str(tmp_path/name), '--steps', str(steps)]+list(extra))
        return path, torch.load(path, map_location='cpu', weights_only=True)

    return run


def group_rates(payload):
    return {group['name']: group['lr'] for group in payload['optimizer']['param_groups']}


def named_states(payload):
    result = {}
    for group in payload['optimizer']['param_groups']:
        for name, key in zip(group['param_names'], group['params']):
            result[name] = payload['optimizer']['state'].get(key, {})
    return result


def assert_states_equal(first, second):
    assert set(first) == set(second)
    for name, values in first.items():
        assert set(values) == set(second[name])
        for field, value in values.items():
            torch.testing.assert_close(value, second[name][field], rtol=0, atol=0)


def test_motion_stage_resumes_and_protects_newer_output(recipe):
    path, first = recipe('staged', 1, '--motion-only')
    old_numbered = path.with_name('step_00000001.pt')
    _, resumed = recipe('staged', 2, '--resume', str(path))
    assert resumed['training_state']['training_stage']['motion_only']
    assert resumed['training_state']['optimizer_updates'] == 2
    names = set(named_states(resumed))
    assert names and all(not n.startswith(('head.', 'cam_dec.', 'backbone.')) for n in names)
    for name, value in first['model'].items():
        if name.startswith(('head.', 'cam_dec.', 'backbone.')):
            torch.testing.assert_close(value, resumed['model'][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match='output has newer checkpoints'):
        recipe('staged', 3, '--resume', str(old_numbered))
    assert torch.load(path, map_location='cpu', weights_only=True)['step'] == 2


def test_plain_resume_preserves_microbatch_layout_and_update(recipe):
    # Six batches per epoch; the second update spans two epochs.
    layout = ['--batch-size', '2', '--gradient-accumulation', '4', '--amp', '--amp-dtype', 'bfloat16']
    _, continuous = recipe('continuous', 2, *layout)
    first, _ = recipe('split', 1, *layout)
    _, resumed = recipe('split', 2, '--resume', str(first))
    assert continuous['training_state']['data_epoch'] == 1
    for field in ('batch_size', 'gradient_accumulation', 'amp_dtype', 'data_epoch', 'batches_consumed', 'optimizer_updates'):
        assert resumed['training_state'][field] == continuous['training_state'][field], field
    assert_states_equal(named_states(continuous), named_states(resumed))
    for name, value in continuous['model'].items():
        torch.testing.assert_close(resumed['model'][name], value, rtol=0, atol=0)


def test_final_update_saves_without_reading_next_clip(recipe, monkeypatch):
    from multicamera4rc.datasets.mixture import MultiCameraAdapterDataset

    reads = []
    original = MultiCameraAdapterDataset.__getitem__

    def read(self, index):
        reads.append(index)
        if len(reads) > 2:
            raise AssertionError('fetched an unused sample after the requested update')
        return original(self, index)

    monkeypatch.setattr(MultiCameraAdapterDataset, '__getitem__', read)
    path, saved = recipe('bounded', 1, '--gradient-accumulation', '2')
    assert path.is_file() and saved['training_state']['batches_consumed'] == len(reads) == 2


def test_mid_epoch_sampler_change_requires_a_fresh_cursor():
    state = dict(world_size=1, batch_size=1, dataset_size=8, data_epoch=2,
                 batches_consumed=3, sampler_kind='random_v1')
    with pytest.raises(ValueError, match='sampler order changed'):
        train._resume_data_cursor(state, 19, 8, 1, 1, sampler_kind='distributed_v1')
    assert train._resume_data_cursor(state, 19, 8, 1, 1, reset=True, sampler_kind='distributed_v1') == (0, 0)
    state['batches_consumed'] = 4
    assert train._resume_data_cursor(state, 20, 8, 1, 2, sampler_kind='random_v1') == (2, 2)


def test_legacy_cursor_counts_accumulated_microbatches():
    state = dict(world_size=1, batch_size=1, gradient_accumulation=3)
    assert train._resume_data_cursor(state, 3, 8, 1, 1, sampler_kind='distributed_v1') == (1, 1)


def test_launcher_passes_only_explicit_resume_layout(tmp_path):
    parser = launch.build_parser()
    base = ['--resume', 'parent.pt']
    inherited = launch._command(parser.parse_args(base), 'python', 'data.json', 'parent.pt', tmp_path)
    assert '--batch-size' not in inherited and '--gradient-accumulation' not in inherited
    args = parser.parse_args(base + ['--batch-size', '2', '--gradient-accumulation', '3'])
    explicit = launch._command(args, 'python', 'data.json', 'parent.pt', tmp_path)
    assert explicit[explicit.index('--batch-size') + 1] == '2'
    assert explicit[explicit.index('--gradient-accumulation') + 1] == '3'


def test_launcher_preserves_resume_precision_by_default(tmp_path):
    parser = launch.build_parser()
    base = ['--resume', 'parent.pt']
    command = launch._command(parser.parse_args(base), 'python', 'data.json', 'parent.pt', tmp_path)
    assert not {'--amp', '--no-amp', '--amp-dtype'}.intersection(command)

    args = parser.parse_args(base + ['--amp-dtype', 'float16'])
    command = launch._command(args, 'python', 'data.json', 'parent.pt', tmp_path)
    assert '--amp' in command and command[command.index('--amp-dtype') + 1] == 'float16'

    args = parser.parse_args(base + ['--no-amp'])
    command = launch._command(args, 'python', 'data.json', 'parent.pt', tmp_path)
    assert '--no-amp' in command and '--amp' not in command


def test_launcher_forwards_opt_in_experiment_flags(tmp_path):
    args = launch.build_parser().parse_args([
        '--initialize-native', 'parent.pt', '--ablation', 'no_relative_time',
        '--motion-only', '--allow-partial-native-init', '--depth-refiner', 'bilateral',
        '--no-motion-spatial-adaln',
    ])
    command = launch._command(args, 'python', 'data.json', 'parent.pt', tmp_path)
    for name in ('initialize-native', 'motion-only', 'allow-partial-native-init', 'no-motion-spatial-adaln'):
        assert '--' + name in command
    assert command[command.index('--ablation') + 1] == 'no_relative_time'
    assert command[command.index('--depth-refiner') + 1] == 'bilateral'


def test_geometry_stage_uses_geometry_from_a_motion_labelled_mixture(recipe):
    _, checkpoint = recipe('geometry_stage', 2, '--geometry-only')
    assert checkpoint['training_state']['optimizer_updates'] == 2
    assert checkpoint['training_state']['training_stage']['geometry_only']
    names = set(named_states(checkpoint))
    assert any(name.startswith('head.') for name in names)
    assert not any(name.startswith(('motion_decoder.', 'track_head.', 'trajectory_refiner.')) for name in names)


def test_fresh_geometry_then_plain_resume_is_bitwise_equal_and_inherits_nondefault_warmup(recipe):
    run = recipe
    flags = ['--geometry-lr-multiplier', '2', '--geometry-lr-warmup-steps', '4',
             '--lr-schedule', 'cosine', '--lr-end-step', '100']
    checkpoint, partial = run('partial', 2, *flags)
    _, resumed = run('resumed', 3, '--resume', str(checkpoint), '--geometry-lr-multiplier', '2')
    _, direct = run('direct', 3, *flags)
    assert len(resumed['optimizer']['param_groups']) == 4
    assert resumed['training_state']['geometry_lr_options'] == dict(multiplier=2., warmup_steps=4)
    policy = resumed['training_state']['lr_plan']['group_multipliers']['geometry']
    assert policy == dict(start_step=0, multiplier=2., warmup_steps=4)
    assert resumed['training_state'] == direct['training_state']
    for name in direct['model']:
        torch.testing.assert_close(direct['model'][name], resumed['model'][name], rtol=0, atol=0)
    assert_states_equal(named_states(direct), named_states(resumed))
    rates = group_rates(resumed)
    assert rates['geometry']/rates['heads'] == pytest.approx(1.5)


def test_real_three_group_checkpoint_migrates_without_an_update_or_adam_reset(recipe):
    run = recipe
    old_path, old = run('old', 1, '--lr-schedule', 'cosine', '--lr-end-step', '100')
    new_path, migrated = run('migrated', 1, '--resume', str(old_path),
                             '--geometry-lr-multiplier', '2', '--geometry-lr-warmup-steps', '4')
    assert len(old['optimizer']['param_groups']) == 3
    assert len(migrated['optimizer']['param_groups']) == 4
    assert_states_equal(named_states(old), named_states(migrated))
    for name in old['model']:
        torch.testing.assert_close(old['model'][name], migrated['model'][name], rtol=0, atol=0)
    for key in ('data_epoch', 'batches_consumed', 'optimizer_updates'):
        assert old['training_state'][key] == migrated['training_state'][key]
    torch.testing.assert_close(old['rank_rng'][0]['torch'], migrated['rank_rng'][0]['torch'], rtol=0, atol=0)
    assert old['rank_rng'][0]['python'] == migrated['rank_rng'][0]['python']
    assert old['rank_rng'][0]['numpy'] == migrated['rank_rng'][0]['numpy']
    plan = LearningRatePlan(**migrated['training_state']['lr_plan'])
    original = LearningRatePlan(**old['training_state']['lr_plan'])
    assert plan.factor(1) == original.factor(1)
    assert plan.group_multipliers['geometry']['start_step'] == 1
    _, continued = run('continued', 2, '--resume', str(new_path))
    assert continued['training_state']['lr_plan'] == migrated['training_state']['lr_plan']


@pytest.mark.parametrize('override', [False, True])
def test_explicit_global_phase_keeps_geometry_anchor_during_warmup(recipe, override):
    run = recipe
    checkpoint, old = run('partial', 2, '--geometry-lr-multiplier', '2',
                          '--geometry-lr-warmup-steps', '4', '--lr-schedule', 'cosine',
                          '--lr-end-step', '100')
    extra = ['--resume', str(checkpoint), '--lr-schedule', 'cosine', '--lr-end-step', '100']
    if override:
        extra += ['--override-lr', '--lr', '2e-5', '--backbone-lr', '2e-6', '--refinement-lr', '2e-4']
    _, resumed = run('explicit', 3, *extra)
    before = LearningRatePlan(**old['training_state']['lr_plan'])
    after = LearningRatePlan(**resumed['training_state']['lr_plan'])
    assert after.start_step == 2  # The global phase is explicitly new.
    assert after.group_multipliers == before.group_multipliers  # Geometry is not new.
    assert after.group_factor('geometry', 2) == 1.5
    rates = group_rates(resumed)
    assert rates['geometry']/rates['heads'] == pytest.approx(1.5)
    if override:
        assert rates['heads'] == 2e-5
        assert rates['geometry'] == pytest.approx(3e-5)
    else:
        assert rates['heads'] == group_rates(old)['heads']
        assert rates['geometry'] == pytest.approx(group_rates(old)['heads']*1.5)


def test_launcher_passes_geometry_and_explicit_data_migration_options_without_launching():
    args = launch.build_parser().parse_args(['--resume', 'checkpoint.pt',
        '--geometry-lr-multiplier', '2', '--geometry-lr-warmup-steps', '50', '--migrate-data-config'])
    command = launch._command(args, 'python', Path('data.json'), Path('checkpoint.pt'), Path('out'))
    assert command[command.index('--geometry-lr-multiplier')+1] == '2.0'
    assert command[command.index('--geometry-lr-warmup-steps')+1] == '50'
    assert '--migrate-data-config' in command
