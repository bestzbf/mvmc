"""Options shared by the single-process trainer and the GPU launcher."""

import argparse


_STRUCTURAL_OPTIONS = {
    "refinement_version": dict(choices=("v1", "v2")),
    "refinement_stride": dict(type=int, choices=(2, 4)),
    "depth_refiner": dict(choices=("none", "bilateral")),
    "depth_refiner_dim": dict(type=int),
    "depth_refiner_iterations": dict(type=int),
    "motion_spatial_adaln": dict(action=argparse.BooleanOptionalAction),
    "visibility_edge_aware": dict(action=argparse.BooleanOptionalAction),
}
_VALUE_OPTIONS = {
    "ablation": dict(choices=("none", "no_camera_relation", "no_relative_time", "no_refiner")),
    "refinement_iterations": dict(type=int),
    "refinement_max_update": dict(type=float),
    "refinement_radius": dict(type=int),
    "refinement_chunk_size": dict(type=int),
    **_STRUCTURAL_OPTIONS,
}
_FREEZE_OPTIONS = {
    "freeze_backbone": "Freeze the full encoder",
    "freeze_pretrained_backbone": "Freeze pretrained encoder weights and allow camera relation parameters to train",
    "freeze_geometry": "Freeze depth and camera heads, including the optional depth refiner",
}
_STAGES = {
    "motion_only": "Freeze the encoder and geometry, then train motion modules",
    "geometry_only": "Freeze motion modules and skip motion decoding",
}
_STAGE_OPTIONS = (*_FREEZE_OPTIONS, *_STAGES)


def _flag(name):
    return "--" + name.replace("_", "-")


def add_initialization_options(parser, *, required=False):
    weights = parser.add_mutually_exclusive_group(required=required)
    weights.add_argument("--pretrained", help="Original 4RC initialization weights")
    weights.add_argument("--resume", help="Native model and optimizer checkpoint")
    weights.add_argument("--initialize-native", help="Native weights and config with a fresh optimizer and data cursor")


def add_experiment_options(parser):
    for name, help_text in _FREEZE_OPTIONS.items():
        parser.add_argument(_flag(name), action="store_true", help=help_text)
    stage = parser.add_mutually_exclusive_group()
    for name, help_text in _STAGES.items():
        stage.add_argument(_flag(name), action="store_true", help=help_text)
    parser.add_argument("--allow-partial-native-init", action="store_true",
                        help="Permit shape changes confined to supported optional modules with --initialize-native")
    for name, options in _VALUE_OPTIONS.items():
        parser.add_argument(_flag(name), default=None, **options)


def validate_experiment_options(parser, args):
    if args.allow_partial_native_init and not args.initialize_native:
        parser.error("--allow-partial-native-init requires --initialize-native")
    if args.resume:
        if args.ablation is not None:
            parser.error("change ablation with --initialize-native")
        if any(getattr(args, name) is not None for name in _STRUCTURAL_OPTIONS):
            parser.error("structural overrides require fresh training or --initialize-native")


def experiment_argv(args):
    flags = [_flag(name) for name in (*_STAGE_OPTIONS, "allow_partial_native_init") if getattr(args, name)]
    for name in _VALUE_OPTIONS:
        value = getattr(args, name)
        if isinstance(value, bool):
            flags.append(_flag(name) if value else "--no-" + _flag(name)[2:])
        elif value is not None:
            flags.extend((_flag(name), str(value)))
    return flags


def restore_training_stage(args, saved):
    """Restore training flags before constructing the optimizer and DDP reducer."""
    if saved is not None:
        for name in _STAGE_OPTIONS:
            if getattr(args, name) and not saved[name]:
                raise ValueError(f"{_flag(name)} changes the saved training stage; use --initialize-native")
            setattr(args, name, saved[name])
    return {name: getattr(args, name) for name in _STAGE_OPTIONS}
