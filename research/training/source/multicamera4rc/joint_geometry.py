"""Opt-in source anchoring, relative calibration and separated motion objectives.

All translations/depths stay in the existing common training scene scale.
Authoritative GT defines masks. Confidence and predicted visibility cannot
remove a residual. These are candidate objectives, not benchmark protocols.
"""
from dataclasses import asdict, dataclass
import math
import torch
from .metadata import gather_observations
from .geometry import unproject_depth

JOINT_GEOMETRY_METRICS = (
    'joint_source_log_depth', 'joint_source_xyz_epe', 'joint_source_pixels', 'joint_source_delta_px',
    'joint_relative_rotation_chordal', 'joint_rotation_pairs',
    'joint_relative_translation_epe', 'joint_translation_pairs',
    'joint_temporal_relative_rotation_chordal', 'joint_temporal_rotation_pairs',
    'joint_temporal_relative_translation_epe', 'joint_temporal_translation_pairs',
    'joint_temporal_relative_point_epe', 'joint_temporal_relative_point_pairs',
    'joint_temporal_relative_point_pixels',
    'joint_cross_camera_relative_point_epe', 'joint_cross_camera_relative_point_pairs',
    'joint_cross_camera_relative_point_pixels',
    'joint_dynamic_displacement_epe', 'joint_dynamic_point_times',
    'joint_static_displacement_epe', 'joint_static_point_times',
    'joint_baseline_relative', 'joint_baseline_ratio', 'joint_baseline_pairs',
    'joint_depth_baseline_scale', 'joint_depth_scale_log_bias',
    'joint_baseline_scale_log_bias', 'joint_scale_pairs',
)


@dataclass(frozen=True)
class JointGeometryOptions:
    source_anchor_weight: float = 0.
    relative_pose_weight: float = 0.
    dynamic_displacement_weight: float = 0.
    static_displacement_weight: float = 0.
    diagnostics: bool = True
    baseline_relative_weight: float = 0.
    depth_baseline_scale_weight: float = 0.
    baseline_min_normalized: float = 1e-3
    # Opt-in temporal camera-pair objective.  The existing relative-pose
    # objective remains same-time/cross-camera only; these weights are kept
    # separate so enabling temporal pairs cannot silently change a checkpoint.
    temporal_rotation_weight: float = 0.
    temporal_translation_weight: float = 0.
    temporal_relative_point_weight: float = 0.
    temporal_max_pairs_per_bin: int = 32
    temporal_relative_point_max_pixels: int = 4096
    # Opt-in same-time cross-camera relative-point consistency (works on dynamic & static scenes).
    cross_camera_relative_point_weight: float = 0.
    cross_camera_relative_point_max_pixels: int = 4096

    def __post_init__(self):
        for k in ('source_anchor_weight','relative_pose_weight',
                  'dynamic_displacement_weight','static_displacement_weight',
                  'baseline_relative_weight','depth_baseline_scale_weight',
                  'temporal_rotation_weight','temporal_translation_weight',
                  'temporal_relative_point_weight',
                  'cross_camera_relative_point_weight'):
            v=getattr(self,k)
            if isinstance(v,bool) or not math.isfinite(v) or v<0:
                raise ValueError(k+' must be finite and nonnegative')
        if not math.isfinite(self.baseline_min_normalized) or self.baseline_min_normalized <= 0:
            raise ValueError('baseline_min_normalized must be positive and finite')
        if (isinstance(self.temporal_max_pairs_per_bin, bool)
                or not isinstance(self.temporal_max_pairs_per_bin, int)
                or self.temporal_max_pairs_per_bin <= 0):
            raise ValueError('temporal_max_pairs_per_bin must be a positive integer')
        for max_px_key in ('temporal_relative_point_max_pixels', 'cross_camera_relative_point_max_pixels'):
            val = getattr(self, max_px_key)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(max_px_key + ' must be a positive integer')
        if not isinstance(self.diagnostics,bool):raise ValueError('diagnostics must be bool')

    def to_config(self):
        """Serialize without adding disabled experimental keys to old configs."""
        values = asdict(self)
        for key in ('temporal_rotation_weight', 'temporal_translation_weight',
                    'temporal_relative_point_weight', 'cross_camera_relative_point_weight'):
            if values[key] == 0:
                values.pop(key)
        if not any((self.temporal_rotation_weight, self.temporal_translation_weight,
                    self.temporal_relative_point_weight)):
            values.pop('temporal_max_pairs_per_bin', None)
            values.pop('temporal_relative_point_max_pixels', None)
        elif self.temporal_relative_point_weight == 0:
            values.pop('temporal_relative_point_max_pixels', None)
        if self.cross_camera_relative_point_weight == 0:
            values.pop('cross_camera_relative_point_max_pixels', None)
        return values


def _temporal_pairs(valid, camera_id, time_idx, max_pairs_per_bin, source_valid=None):
    """Select chronological same-camera pairs by frame gap, capped per clip/bin."""
    if valid.ndim != 2 or camera_id.shape != valid.shape or time_idx.shape != valid.shape:
        raise ValueError('temporal pair metadata must be [B,S]')
    # Stable lexicographic ordering makes the sample independent of observation
    # packing. The prepared batch contract has unique camera/time observations.
    by_time = time_idx.argsort(dim=1, stable=True)
    order = by_time.gather(1, camera_id.gather(1, by_time).argsort(dim=1, stable=True))
    valid, camera_id, time_idx = (value.gather(1, order) for value in (valid, camera_id, time_idx))
    if source_valid is not None:
        source_valid = source_valid.gather(1, order)
    gaps = time_idx[:, None, :] - time_idx[:, :, None]
    eligible = (valid[:, :, None] & valid[:, None, :]
                & (camera_id[:, :, None] == camera_id[:, None, :]))
    if source_valid is not None:
        eligible &= source_valid[:, :, None]
    bins = torch.stack(((gaps > 0) & (gaps <= 4),
                        (gaps > 4) & (gaps <= 16), gaps > 16), dim=1)
    eligible = (eligible[:, None] & bins).flatten(2)
    count = eligible.sum(dim=-1, keepdim=True)
    denominator = count.clamp_min(1)
    cap = count.clamp_max(max_pairs_per_bin)
    rank = eligible.cumsum(dim=-1)
    # Select evenly spaced pairs by rank without advancing RNG or taking any
    # per-pair data from the accelerator back to the CPU.
    keep = eligible & ((rank * cap // denominator) > ((rank - 1) * cap // denominator))
    b, gap_bin, i, j = keep.reshape(len(valid), 3, valid.shape[1], valid.shape[1]).nonzero(as_tuple=True)
    return b, gap_bin, order[b, i], order[b, j]


def _mean_temporal_bins(error, batch_idx, gap_bin, batch_size):
    """Average nonempty frame-gap bins equally within each clip."""
    ids = batch_idx * 3 + gap_bin
    members = torch.arange(batch_size * 3, device=ids.device)[:, None] == ids
    counts = members.sum(dim=1).reshape(batch_size, 3)
    means = (members * error).sum(dim=1).reshape(batch_size, 3) / counts.clamp_min(1)
    present = (counts > 0).sum(dim=1)
    return (means.sum(dim=1) / present.clamp_min(1))[present > 0].mean()


def _temporal_pose_losses(p, g, pred, target, options):
    device = p.device
    valid = pred['observation_valid'].bool() & torch.isfinite(g[..., :3, :3]).all((-1, -2))
    if 'camera_valid' in target:
        valid &= target['camera_valid'].to(device).bool()
    # Stereo4D's camera-only materializer shares an SfM / pseudo-track gauge.
    # Keep existing supervision on those clips and leave temporal additions
    # for authoritative calibration in this experiment.
    if 'sparse_trajectory_is_pseudo' in target:
        valid &= ~target['sparse_trajectory_is_pseudo'].to(device).bool()[:, None]
    rotation = p[..., :3, :3]
    gt_rotation = g[..., :3, :3]
    total, metrics = p.new_zeros(()), {}
    for component, weight in (('rotation', options.temporal_rotation_weight),
                              ('translation', options.temporal_translation_weight)):
        if weight == 0:
            continue
        use = valid
        if component == 'translation':
            translation_valid = target.get('camera_translation_valid', valid).to(device).bool()
            use = valid & translation_valid & torch.isfinite(g[..., :3, 3]).all(-1)
        b, gap_bin, i, j = _temporal_pairs(
            use, pred['camera_id'], pred['time_idx'], options.temporal_max_pairs_per_bin)
        if not len(b):
            continue
        rj = rotation[b, j].transpose(-1, -2)
        gt_rj = gt_rotation[b, j].transpose(-1, -2)
        if component == 'rotation':
            error = (rj @ rotation[b, i] - gt_rj @ gt_rotation[b, i]).norm(dim=(-1, -2)) / math.sqrt(2)
            metric = 'joint_temporal_relative_rotation_chordal'
        else:
            # T_j^-1 T_i, as in the stereo loss. Both sides already use the
            # same normalized scene units. No fit or baseline division here.
            translation = (rj @ (p[b, i, :3, 3] - p[b, j, :3, 3])[..., None])[..., 0]
            gt_translation = (gt_rj @ (g[b, i, :3, 3] - g[b, j, :3, 3])[..., None])[..., 0]
            error = (translation - gt_translation).norm(dim=-1)
            metric = 'joint_temporal_relative_translation_epe'
        if not torch.isfinite(error).all():
            raise FloatingPointError(f'nonfinite temporal relative {component} prediction on valid GT')
        value = _mean_temporal_bins(error, b, gap_bin, len(valid))
        total = total + weight * value
        metrics[metric] = value
        metrics[f'joint_temporal_{component}_pairs'] = value.new_tensor(len(b))
    return metrics, total


def _transform_local_points_to_camera(points, source_pose, destination_pose):
    # Compose relative pose before applying to points to avoid large world
    # offsets and preserve the common normalized scale used by the trainer.
    destination_rotation = destination_pose[..., :3, :3].transpose(-1, -2)
    relative_rotation = destination_rotation @ source_pose[..., :3, :3]
    relative_translation = (destination_rotation
                            @ (source_pose[..., :3, 3] - destination_pose[..., :3, 3])[..., None])[..., 0]
    return torch.einsum('pij,pmj->pmi', relative_rotation, points) + relative_translation[:, None]


def _pinhole_points(u, v, z, K):
    return torch.stack(((u - K[:, 0, 2, None]) * z / K[:, 0, 0, None],
                        (v - K[:, 1, 2, None]) * z / K[:, 1, 1, None], z), dim=-1)


def _sample_source_pixels(valid_depth, b, i, max_pixels):
    """Select bounded pixel IDs once per unique source, not once per pair."""
    slots = valid_depth.shape[1]
    sources, inverse = (b * slots + i).unique(sorted=True, return_inverse=True)
    ids, counts = [], []
    for source in sources.tolist():
        valid_ids = valid_depth[source // slots, source % slots].flatten().nonzero()[:, 0]
        count = min(len(valid_ids), max_pixels)
        ranks = torch.arange(count, device=b.device) * len(valid_ids) // count
        chosen = valid_ids[ranks]
        ids.append(torch.cat((chosen, chosen[:1].expand(max_pixels - count))))
        counts.append(count)
    padded = torch.stack(ids)
    counts = b.new_tensor(counts)
    mask = torch.arange(max_pixels, device=b.device)[None] < counts[inverse, None]
    return padded[inverse], mask


def _temporal_relative_point_loss(pred, target, options):
    required_pred = {'depth', 'K', 'c2w', 'camera_id', 'time_idx', 'observation_valid'}
    if required_pred - pred.keys():
        raise ValueError('temporal relative-point supervision needs predicted depth/K/pose and camera/time metadata')
    pz = pred['depth'].float()
    gz = target['depth'].to(pz.device).float().detach()
    valid_depth = target['depth_valid'].to(pz.device).bool()
    if pz.ndim != 4 or pz.shape != gz.shape or valid_depth.shape != gz.shape:
        raise ValueError('temporal relative-point supervision requires a common dense depth grid')
    pk = pred['K'].float()
    gk = target['K'].to(pz.device).float().detach()
    pp = pred['c2w'].float()
    gp = target['c2w'].to(pz.device).float().detach()
    if (pk.shape != pz.shape[:2] + (3, 3) or gk.shape != pk.shape
            or pp.shape != pz.shape[:2] + (4, 4) or gp.shape != pp.shape):
        raise ValueError('temporal relative-point K/pose axes must match depth')
    pose_valid = pred['observation_valid'].bool()
    if 'camera_valid' in target:
        pose_valid = pose_valid & target['camera_valid'].to(pz.device).bool()
    if 'sparse_trajectory_is_pseudo' in target:
        pose_valid = pose_valid & ~target['sparse_trajectory_is_pseudo'].to(pz.device).bool()[:, None]
    translation_valid = target.get('camera_translation_valid', pose_valid).to(pz.device).bool()
    gt_camera_valid = torch.isfinite(gp).all((-1, -2))
    valid_depth = valid_depth & torch.isfinite(gz) & (gz > 0)
    source_has_depth = valid_depth.any(dim=(-1, -2))
    source_has_depth &= torch.isfinite(gk).all((-1, -2))
    source_has_depth &= (gk[..., 0, 0] > 0) & (gk[..., 1, 1] > 0)
    pair_valid = pose_valid & translation_valid & gt_camera_valid
    b, gap_bin, i, j = _temporal_pairs(
        pair_valid, pred['camera_id'], pred['time_idx'], options.temporal_max_pairs_per_bin,
        source_valid=source_has_depth)
    if not len(b):
        zero = pz.new_zeros(())
        return {}, zero

    ids, keep = _sample_source_pixels(valid_depth, b, i, options.temporal_relative_point_max_pixels)
    y, x = ids // pz.shape[-1], ids % pz.shape[-1]
    pd, gd = (z[b[:, None], i[:, None], y, x] for z in (pz, gz))
    pk, gk = pk[b, i], gk[b, i]
    # Index before geometry arithmetic: invalid GT cannot mask an error.
    if (not torch.isfinite(pd).all() or (pd <= 0).any()
            or not torch.isfinite(pk).all() or (pk[:, [0, 1], [0, 1]] <= 0).any()):
        raise FloatingPointError('invalid predicted depth or intrinsics on temporal relative-point GT')
    pred_relative = _transform_local_points_to_camera(_pinhole_points(x, y, pd, pk), pp[b, i], pp[b, j])
    gt_relative = _transform_local_points_to_camera(_pinhole_points(x, y, gd, gk), gp[b, i], gp[b, j])
    # The target recipe already normalizes depth and translation together.
    # Keep that gauge: independent per-pair scale fitting could hide camera
    # baseline or depth-scale regression and is not the paper's sequence fit.
    error = (pred_relative - gt_relative).abs().sum(-1)
    if not torch.isfinite(error).all():
        raise FloatingPointError('nonfinite temporal relative-point prediction on valid GT')
    mean_depth = torch.where(keep, gd, 0.).sum(-1) / keep.sum(-1)
    weights = torch.where(keep, (mean_depth[:, None] / gd).clamp(.1, 10.), 0.)
    pair_errors = (error * weights).sum(-1) / weights.sum(-1)
    value = _mean_temporal_bins(pair_errors, b, gap_bin, len(pz))
    metrics = {
        'joint_temporal_relative_point_epe': value,
        'joint_temporal_relative_point_pairs': value.new_tensor(len(b)),
        'joint_temporal_relative_point_pixels': keep.sum().float(),
    }
    return metrics, options.temporal_relative_point_weight * value


def _cross_camera_relative_point_loss(pred, target, options):
    """Same-time cross-camera relative-point L1 loss with bounded inverse-depth weights.

    Valid on both static and dynamic scenes because source i and destination j
    share the same physical timestamp. Directly couples predicted depth, K and
    cross-camera extrinsics to minimize multi-view surface spread.
    """
    required_pred = {'depth', 'K', 'c2w', 'camera_id', 'time_idx', 'observation_valid'}
    if required_pred - pred.keys():
        raise ValueError('cross-camera relative-point supervision needs predicted depth/K/pose and metadata')
    pz = pred['depth'].float()
    gz = target['depth'].to(pz.device).float().detach()
    valid_depth = target['depth_valid'].to(pz.device).bool()
    if pz.ndim != 4 or pz.shape != gz.shape or valid_depth.shape != gz.shape:
        raise ValueError('cross-camera relative-point supervision requires a common dense depth grid')
    pk = pred['K'].float()
    gk = target['K'].to(pz.device).float().detach()
    pp = pred['c2w'].float()
    gp = target['c2w'].to(pz.device).float().detach()
    if (pk.shape != pz.shape[:2] + (3, 3) or gk.shape != pk.shape
            or pp.shape != pz.shape[:2] + (4, 4) or gp.shape != pp.shape):
        raise ValueError('cross-camera relative-point K/pose axes must match depth')
    pose_valid = pred['observation_valid'].bool()
    if 'camera_valid' in target:
        pose_valid = pose_valid & target['camera_valid'].to(pz.device).bool()
    if 'sparse_trajectory_is_pseudo' in target:
        pose_valid = pose_valid & ~target['sparse_trajectory_is_pseudo'].to(pz.device).bool()[:, None]
    translation_valid = target.get('camera_translation_valid', pose_valid).to(pz.device).bool()
    gt_camera_valid = torch.isfinite(gp).all((-1, -2))
    valid_depth = valid_depth & torch.isfinite(gz) & (gz > 0)
    source_has_depth = valid_depth.any(dim=(-1, -2))
    source_has_depth = source_has_depth & torch.isfinite(gk).all((-1, -2))
    source_has_depth = source_has_depth & (gk[..., 0, 0] > 0) & (gk[..., 1, 1] > 0)
    pair_valid = pose_valid & translation_valid & gt_camera_valid

    cam = pred['camera_id']
    times = pred['time_idx']
    pair = (pair_valid[:, :, None] & pair_valid[:, None, :]
            & source_has_depth[:, :, None]
            & (cam[:, :, None] != cam[:, None, :])
            & (times[:, :, None] == times[:, None, :]))
    b, i, j = pair.nonzero(as_tuple=True)
    if not len(b):
        return {}, pz.new_zeros(())

    ids, keep = _sample_source_pixels(valid_depth, b, i, options.cross_camera_relative_point_max_pixels)
    y, x = ids // pz.shape[-1], ids % pz.shape[-1]
    pd, gd = (z[b[:, None], i[:, None], y, x] for z in (pz, gz))
    pk_i, gk_i = pk[b, i], gk[b, i]
    if (not torch.isfinite(pd).all() or (pd <= 0).any()
            or not torch.isfinite(pk_i).all() or (pk_i[:, [0, 1], [0, 1]] <= 0).any()):
        raise FloatingPointError('invalid predicted depth or intrinsics on cross-camera relative-point GT')
    pred_relative = _transform_local_points_to_camera(_pinhole_points(x, y, pd, pk_i), pp[b, i], pp[b, j])
    gt_relative = _transform_local_points_to_camera(_pinhole_points(x, y, gd, gk_i), gp[b, i], gp[b, j])
    error = (pred_relative - gt_relative).abs().sum(-1)
    if not torch.isfinite(error).all():
        raise FloatingPointError('nonfinite cross-camera relative-point prediction on valid GT')
    mean_depth = torch.where(keep, gd, 0.).sum(-1) / keep.sum(-1).clamp_min(1)
    weights = torch.where(keep, (mean_depth[:, None] / gd).clamp(0.2, 5.0), 0.)
    pair_errors = (error * weights).sum(-1) / weights.sum(-1).clamp_min(1e-6)
    value = torch.stack([pair_errors[b == bi].mean() for bi in b.unique()]).mean()
    metrics = {
        'joint_cross_camera_relative_point_epe': value,
        'joint_cross_camera_relative_point_pairs': value.new_tensor(len(b)),
        'joint_cross_camera_relative_point_pixels': keep.sum().float(),
    }
    return metrics, options.cross_camera_relative_point_weight * value


def _mean_maps(error, valid):
    """Each nonempty source/time map has equal weight, then each batch item."""
    count=valid.sum((-2,-1)); present=count>0
    value=torch.where(valid,error,0.).sum((-2,-1))/count.clamp_min(1)
    value=value.flatten(1);present=present.flatten(1)
    per_batch=(value*present).sum(1)/present.sum(1).clamp_min(1)
    return per_batch[present.any(1)].mean()


def _checked(error, valid):
    if not torch.isfinite(error[valid]).all():
        raise FloatingPointError('nonfinite joint geometry prediction on valid GT')
    return _mean_maps(error,valid)


def joint_geometry_losses(pred,target,options):
    tensor=next(x for x in pred.values() if isinstance(x,torch.Tensor) and x.is_floating_point())
    zero=tensor.new_zeros((),dtype=torch.float32);total=zero;metrics={}
    device=tensor.device
    with torch.autocast(device_type=device.type,enabled=False):
        if (options.source_anchor_weight or options.diagnostics) and all(k in target for k in ('depth','depth_valid','K')):
            required={'depth','K','source_obs_idx','observation_valid'}
            if required-set(pred):raise ValueError('source anchor requires source indices and predicted depth/K')
            source=pred['source_obs_idx']; S=pred['depth'].shape[1]
            sv=pred.get('source_valid',torch.ones_like(source,dtype=torch.bool)).bool()
            if (((source<0)|(source>=S))&sv).any():raise ValueError('invalid source index')
            source=source.clamp(0,S-1)
            pz=gather_observations(pred['depth'].float(),source)
            gz=gather_observations(target['depth'].to(device).float().detach(),source)
            if pz.shape!=gz.shape:raise ValueError('joint anchors require a common pixel grid')
            pk=gather_observations(pred['K'].float(),source)
            gk=gather_observations(target['K'].to(device).float().detach(),source)
            cam=pred['observation_valid'].bool()
            if 'camera_valid' in target:cam=cam&target['camera_valid'].to(device).bool()
            sv=sv&gather_observations(cam,source)
            sv=sv&torch.isfinite(gk).all((-1,-2))&(gk[...,[0,1],[0,1]]>0).all(-1)
            valid=gather_observations(target['depth_valid'].to(device).bool(),source)&sv[...,None,None]
            valid=valid&torch.isfinite(gz)&(gz>0)&torch.isfinite(gk).all((-1,-2))[...,None,None]
            if valid.any():
                if (pk[sv][...,[0,1],[0,1]]<=0).any() or not torch.isfinite(pk[sv]).all():
                    raise FloatingPointError('invalid predicted focal length')
                if (pz[valid]<=0).any():raise FloatingPointError('nonpositive source depth')
                # Sanitize invalid observations/pixels BEFORE nonlinear arithmetic.
                eye=torch.eye(3,device=device).expand_as(pk)
                pk=torch.where(sv[...,None,None],pk,eye)
                gk=torch.where(sv[...,None,None],gk,eye)
                pz=torch.where(valid,pz,1.);gz=torch.where(valid,gz,1.)
                identity=torch.eye(4,device=device).expand(*pz.shape[:2],4,4)
                pxyz=unproject_depth(pz,pk,identity);gxyz=unproject_depth(gz,gk,identity)
                epe=(pxyz-gxyz).norm(dim=-1)
                logz=_checked((pz.log()-gz.log()).abs(),valid)
                base=_checked(epe,valid)
                metrics.update(joint_source_log_depth=logz,joint_source_xyz_epe=base,
                    joint_source_pixels=valid.sum().float())
                total=total+options.source_anchor_weight*(logz+base)
                if options.diagnostics:
                    tolerance=gz/gk[...,[0,1],[0,1]].mean(-1)[...,None,None]
                    metrics['joint_source_delta_px']=torch.stack([
                        _mean_maps((epe<r*tolerance).float(),valid) for r in (1,2,4,8,16)]).mean()*100

        if (options.relative_pose_weight or options.diagnostics) and 'c2w' in target:
            needed={'c2w','camera_id','time_idx','observation_valid'}
            if needed-set(pred):raise ValueError('relative pose needs camera/time metadata')
            p=pred['c2w'].float();g=target['c2w'].to(device).float().detach()
            cam=pred['camera_id'];times=pred['time_idx'];valid=pred['observation_valid'].bool()
            valid=valid&torch.isfinite(g).all((-1,-2))
            if 'camera_valid' in target:valid=valid&target['camera_valid'].to(device).bool()
            pair=(valid[:,:,None]&valid[:,None,:]&(cam[:,:,None]!=cam[:,None,:])
                &(times[:,:,None]==times[:,None,:]))
            pair=pair&torch.ones_like(pair).triu(1)
            b,i,j=pair.nonzero(as_tuple=True)
            if len(b):
                pi,pj=p[b,i],p[b,j];gi,gj=g[b,i],g[b,j]
                if not torch.isfinite(torch.stack((pi,pj))).all():raise FloatingPointError('nonfinite relative pose')
                pr=pj[:,:3,:3].transpose(-1,-2)@pi[:,:3,:3]
                gr=gj[:,:3,:3].transpose(-1,-2)@gi[:,:3,:3]
                rot=(pr-gr).norm(dim=(-1,-2))/math.sqrt(2)
                def batch_mean(x,ids):return torch.stack([x[ids==v].mean() for v in ids.unique()]).mean()
                rotation=batch_mean(rot,b)
                metrics.update(joint_relative_rotation_chordal=rotation,joint_rotation_pairs=rot.new_tensor(len(b)))
                total=total+options.relative_pose_weight*rotation
                translation_valid=target.get('camera_translation_valid',valid).to(device).bool()
                known=translation_valid[b,i]&translation_valid[b,j]
                if known.any():
                    # Relative transform j <- i, translation in destination camera.
                    pt=(pj[:,:3,:3].transpose(-1,-2)@(pi[:,:3,3]-pj[:,:3,3])[...,None])[...,0]
                    gt=(gj[:,:3,:3].transpose(-1,-2)@(gi[:,:3,3]-gj[:,:3,3])[...,None])[...,0]
                    te=batch_mean((pt-gt).norm(dim=-1)[known],b[known])
                    metrics.update(joint_relative_translation_epe=te,joint_translation_pairs=known.sum().float())
                    total=total+options.relative_pose_weight*te

        if (options.temporal_rotation_weight or options.temporal_translation_weight) and 'c2w' in target:
            needed = {'c2w', 'camera_id', 'time_idx', 'observation_valid'}
            if needed - pred.keys():
                raise ValueError('temporal relative pose needs camera/time metadata')
            p = pred['c2w'].float()
            g = target['c2w'].to(device).float().detach()
            if p.shape != g.shape or p.ndim != 4 or p.shape[-2:] != (4, 4):
                raise ValueError('temporal relative pose needs matching [B,S,4,4] c2w tensors')
            temporal_terms, temporal_total = _temporal_pose_losses(p, g, pred, target, options)
            metrics.update(temporal_terms)
            total = total + temporal_total

        if options.temporal_relative_point_weight and {'depth', 'depth_valid', 'K', 'c2w'} <= target.keys():
            point_terms, point_total = _temporal_relative_point_loss(pred, target, options)
            metrics.update(point_terms)
            total = total + point_total

        if options.cross_camera_relative_point_weight and {'depth', 'depth_valid', 'K', 'c2w'} <= target.keys():
            cc_terms, cc_total = _cross_camera_relative_point_loss(pred, target, options)
            metrics.update(cc_terms)
            total = total + cc_total

        if (options.dynamic_displacement_weight or options.static_displacement_weight or options.diagnostics) and 'displacement' in target:
            if 'displacement_valid' not in target:raise ValueError('motion objective requires authoritative displacement validity')
            p=pred['displacement'].float();g=target['displacement'].to(device).float().detach()
            valid=target['displacement_valid'].to(device).bool()&torch.isfinite(g).all(-1)
            valid=valid&pred['source_valid'][...,None,None,None]
            temporal=pred['source_time_idx'][:,:,None]!=pred['query_time_idx'][:,None]
            valid=valid&temporal[...,None,None]
            g=torch.where(valid[...,None],g,0.);p=torch.where(valid[...,None],p,0.)
            error=(p-g).norm(dim=-1)
            # Foreground flags alone are not evidence of motion: require nonzero GT displacement.
            dynamic=(valid&(g.norm(dim=-1)>1e-5))
            if 'trajectory_foreground' in target:dynamic=dynamic&target['trajectory_foreground'].to(device).bool()
            static=torch.zeros_like(valid)
            if 'static_mask' in target:
                sm=target['static_mask'].to(device).bool()
                if sm.ndim==4:sm=sm[:,:,None]
                static=valid&sm&(g.norm(dim=-1)<=1e-5)
            for name,mask,weight in (('dynamic',dynamic,options.dynamic_displacement_weight),
                                     ('static',static,options.static_displacement_weight)):
                if mask.any():
                    # Static targets retain their tiny GT displacement rather than replacing labels.
                    value=_checked(error,mask);total=total+weight*value
                    metrics['joint_'+name+'_displacement_epe']=value
                    metrics['joint_'+name+'_point_times']=mask.sum().float()
        if options.baseline_relative_weight or options.depth_baseline_scale_weight:
            scale_metrics, scale_loss = depth_baseline_losses(pred, target, options)
            metrics.update(scale_metrics)
            total = total + scale_loss
    return metrics,total


def depth_baseline_losses(pred, target, options):
    """GT-anchored scale calibration; no predicted-confidence/visibility masking.

    Same-time different-camera pairs only. Baselines use camera centers in the
    common gauge, avoiding a rotation gradient in the scale objective. A vector
    residual also recovers a collapsed predicted baseline. Dense log-depth
    means use every valid pixel in each observation, not sampled queries.
    No GT-metric translation (e.g. camera-only Panoptic) means no scale loss.
    """
    p = pred['c2w'].float()
    zero = p.new_zeros(())
    if 'c2w' not in target:
        return {}, zero
    g = target['c2w'].to(p.device).float().detach()
    valid = pred['observation_valid'].bool() & torch.isfinite(g).all((-1, -2))
    for key in ('camera_valid', 'camera_translation_valid'):
        if key in target:
            valid = valid & torch.broadcast_to(target[key].to(p.device).bool(), valid.shape)
    cam, time = pred['camera_id'], pred['time_idx']
    pair = (valid[:, :, None] & valid[:, None, :]
            & (cam[:, :, None] != cam[:, None, :])
            & (time[:, :, None] == time[:, None, :])).triu(1)
    b, i, j = pair.nonzero(as_tuple=True)
    if not len(b):
        return {}, zero
    gt = g[b, i, :3, 3] - g[b, j, :3, 3]
    length = gt.norm(dim=-1)
    keep = length >= options.baseline_min_normalized
    b, i, j, gt, length = b[keep], i[keep], j[keep], gt[keep], length[keep]
    if not len(b):
        return {}, zero
    pt = p[b, i, :3, 3] - p[b, j, :3, 3]
    if not torch.isfinite(pt).all():
        raise FloatingPointError('nonfinite predicted baseline on valid GT')
    def mean(x, ids=b):
        return torch.stack([x[ids == k].mean() for k in ids.unique()]).mean()
    def robust(x):
        return torch.nn.functional.smooth_l1_loss(x, torch.zeros_like(x), beta=.1, reduction='none')
    relative = mean(robust(((pt-gt)/length[:, None]).norm(dim=-1)))
    # Symmetric smoothing: exact GT yields zero, collapsed baselines stay finite.
    eps = 1e-6
    log_ratio = .5 * ((pt.square().sum(-1)+eps**2).log()
                      - (length.square()+eps**2).log())
    metrics = dict(joint_baseline_relative=relative,
                   joint_baseline_ratio=mean(pt.norm(dim=-1)/length),
                   joint_baseline_pairs=zero.new_tensor(len(b)))
    loss = options.baseline_relative_weight * relative
    if options.depth_baseline_scale_weight and all(k in target for k in ('depth','depth_valid')):
        pz, gz = pred['depth'].float(), target['depth'].to(p.device).float().detach()
        if pz.shape != gz.shape:
            raise ValueError('depth/baseline scale requires common dense pixel grid')
        mask = target['depth_valid'].to(p.device).bool() & valid[...,None,None]
        mask = mask & torch.isfinite(gz) & (gz > 0)
        if not torch.isfinite(pz[mask]).all() or (pz[mask] <= 0).any():
            raise FloatingPointError('invalid predicted depth on valid scale GT')
        safe_p = torch.where(mask,pz,1.)
        safe_g = torch.where(mask,gz,1.)
        counts = mask.sum((-1,-2))
        bias = (safe_p.log()-safe_g.log()).sum((-1,-2))/counts.clamp_min(1)
        both = (counts[b,i]>0) & (counts[b,j]>0)
        if both.any():
            a, c, r = bias[b,i][both], bias[b,j][both], log_ratio[both]
            # Anchors are essential: consistency alone admits both at half scale.
            value = .5*(robust(a)+robust(c)) + robust(r)
            value = value + .25*(robust(a-r)+robust(c-r))
            joint = mean(value,b[both])
            loss = loss + options.depth_baseline_scale_weight*joint
            metrics.update(joint_depth_baseline_scale=joint,
                joint_depth_scale_log_bias=mean((a+c)/2,b[both]),
                joint_baseline_scale_log_bias=mean(r,b[both]),
                joint_scale_pairs=zero.new_tensor(int(both.sum())))
    return metrics, loss
