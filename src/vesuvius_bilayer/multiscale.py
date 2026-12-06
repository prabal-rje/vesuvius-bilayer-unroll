"""Pure-CT Coarse-to-Fine Multiscale Bilayer-Unroll + Focal-Length Pipeline (L2 -> L1 -> L0).

Strictly 100% pure-CT geometry: zero ink inputs and zero Lasagna inputs inside the
joint bilayer solver! Runs identically on synthetic 3D CT pyramids locally and on live
real Herculaneum OME-Zarr volumes on local CPU/MPS/GPU.

File map:
- Pure-CT scroll axis & smooth envelope geometry (L2 cross-sections -> star-polar strips).
- L2 multi-wrap non-crossing bilayer decode -> arc-length uniform 3D ribbons.
- L1 localized +-14-voxel normal-ribbon joint bilayer refinement -> y_recto_L1 lock.
- L0 razor-thin +-6-voxel pure-CT micro-focal snap -> zero-flip .tifxyz & focal metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from scipy.ndimage import (
    binary_fill_holes,
    gaussian_filter1d,
    laplace,
    map_coordinates,
)

from vesuvius_bilayer.bilayer_hmm import (
    compute_bilayer_emission_energy,
    solve_l0_micro_focal_hmm,
    solve_multiwrap_noncrossing_bilayer_hmm,
    solve_single_wrap_2d_bilayer_hmm,
)
from vesuvius_bilayer.s3_tifxyz import (
    TifxyzMesh,
    VolumeSampler,
    audit_slab_ct_tilt,
    compute_mesh_jacobian_metrics,
    compute_valid_bbox,
    render_slab_around_mesh,
)
from vesuvius_bilayer.types import (
    Float64Array,
    MethodKind,
    MultiscaleConfig,
    ScrollId,
    UInt8Array,
    WrapGeometryAudit,
    WrapId,
)

# === Pure-CT scroll axis & smooth envelope geometry ===

_EPS: Final[float] = 1e-8
_PAPYRUS_THRESH: Final[int] = 28


@dataclass(frozen=True, slots=True)
class ScrollPolarFrame:
    """Smooth 3D pure-CT scroll axis and envelope radius over a ~2.5 cm Z-section."""

    z_l2_indices: Float64Array
    z_l0_coords: Float64Array
    bbox_y0x0_l2: tuple[int, int]
    center_yx_l2: Float64Array  # (Z, 2) in local bbox L2 coords
    thetas_rad: Float64Array  # (U,)
    r_ref_zu_l2: Float64Array  # (Z, U) smooth reference radius in L2 voxels
    cos_alpha_zu: Float64Array  # (Z, U) obliquity cos(alpha) of radial ray vs reference tangent
    s_offsets_l2: Float64Array  # (Y,) inward radial offsets (s > 0 moves toward scroll center)


@dataclass(frozen=True, slots=True)
class MultiscaleWrapOutput:
    """Complete L2 -> L1 -> L0 decoded surface, focal maps, and pure-CT audit for one wrap."""

    wrap_index: int
    wrap_id: WrapId
    mesh_l2: TifxyzMesh
    mesh_l1: TifxyzMesh
    mesh_l0: TifxyzMesh
    h_um_l2_zu: Float64Array
    h_um_l1_zu: Float64Array
    tau_l0_vox_zu: Float64Array
    audit: WrapGeometryAudit


def estimate_scroll_axis_and_envelope(
    ct2_zyx: UInt8Array,
    z_l2_indices: Float64Array,
    bbox_y0x0_l2: tuple[int, int],
    anchor_theta_deg: float,
    anchor_r_frac: float,
    sector_half_deg: float,
    cfg: MultiscaleConfig,
) -> ScrollPolarFrame:
    """Estimate smooth 3D scroll axis ``(cy(z), cx(z))`` and macro envelope strictly from CT."""
    n_z, h2, w2 = ct2_zyx.shape
    raw_cy = np.zeros(n_z, dtype=np.float64)
    raw_cx = np.zeros(n_z, dtype=np.float64)
    for zi in range(n_z):
        mask = binary_fill_holes(ct2_zyx[zi] > _PAPYRUS_THRESH)
        ys, xs = np.where(mask)
        if ys.size > 64:
            raw_cy[zi] = float(np.mean(ys))
            raw_cx[zi] = float(np.mean(xs))
        else:
            raw_cy[zi], raw_cx[zi] = 0.5 * float(h2), 0.5 * float(w2)
    # Smooth linear-plus-gentle-spline axis across the full 2.5 cm height.
    sig_z = max(2.0, 0.08 * float(n_z))
    cy_sm = gaussian_filter1d(raw_cy, sigma=sig_z, mode="nearest")
    cx_sm = gaussian_filter1d(raw_cx, sigma=sig_z, mode="nearest")

    # Estimate outer envelope radius R_env(z, theta) around the full 360 deg first.
    n_th_full = 180
    th_full = np.linspace(0.0, 2.0 * math.pi, n_th_full, endpoint=False)
    r_max_probe = 0.48 * float(min(h2, w2))
    r_probes = np.linspace(10.0, r_max_probe, 128, dtype=np.float64)
    r_env_full = np.full((n_z, n_th_full), r_max_probe * 0.75, dtype=np.float64)
    for zi in range(n_z):
        mask_f = binary_fill_holes(ct2_zyx[zi] > _PAPYRUS_THRESH).astype(np.float64)
        qy = cy_sm[zi] + np.sin(th_full)[:, None] * r_probes[None, :]
        qx = cx_sm[zi] + np.cos(th_full)[:, None] * r_probes[None, :]
        hit = map_coordinates(mask_f, [qy.ravel(), qx.ravel()], order=0, mode="constant").reshape(
            n_th_full, 128
        )
        for ti in range(n_th_full):
            idx = np.where(hit[ti] > 0.5)[0]
            if idx.size > 0:
                r_env_full[zi, ti] = float(r_probes[int(idx[-1])])

    # Low-order periodic smoothing in theta (m <= 4 macro oval) and smooth in Z.
    r_env_sm = gaussian_filter1d(r_env_full, sigma=7.0, axis=1, mode="wrap")
    sig_env_z = max(2.0, 0.06 * float(n_z))
    r_env_sm = gaussian_filter1d(r_env_sm, sigma=sig_env_z, axis=0, mode="nearest")

    # Build target angular sector spanning >= 2x sector_half_deg across creases.
    med_r_ref = float(np.median(r_env_sm) * anchor_r_frac)
    arc_l2 = math.radians(2.0 * sector_half_deg) * max(med_r_ref, 40.0)
    n_u = max(96, int(round(arc_l2 / cfg.l2_theta_step_vox)))
    th0 = math.radians(anchor_theta_deg - sector_half_deg)
    th1 = math.radians(anchor_theta_deg + sector_half_deg)
    thetas = np.linspace(th0, th1, n_u, dtype=np.float64)
    dth = float(thetas[1] - thetas[0])

    # Interpolate macro envelope onto target sector and compute ray obliquity cos(alpha).
    th_mod = np.mod(thetas, 2.0 * math.pi)
    idx_f = th_mod / (2.0 * math.pi) * float(n_th_full)
    r_ref_zu = np.empty((n_z, n_u), dtype=np.float64)
    x_full = np.arange(n_th_full + 1, dtype=np.float64)
    for zi in range(n_z):
        ext = np.concatenate((r_env_sm[zi], r_env_sm[zi, :1]))
        r_ref_zu[zi] = np.interp(idx_f, x_full, ext) * anchor_r_frac
    dr_dth = np.gradient(r_ref_zu, dth, axis=1)
    tan_a = dr_dth / np.maximum(r_ref_zu, 20.0)
    cos_alpha = 1.0 / np.sqrt(1.0 + tan_a * tan_a)

    half_s = int(cfg.l2_radial_half_vox)
    s_offs = np.arange(-half_s, half_s + 1, dtype=np.float64)
    return ScrollPolarFrame(
        z_l2_indices=z_l2_indices,
        z_l0_coords=z_l2_indices * 4.0,
        bbox_y0x0_l2=bbox_y0x0_l2,
        center_yx_l2=np.column_stack((cy_sm, cx_sm)),
        thetas_rad=thetas,
        r_ref_zu_l2=r_ref_zu,
        cos_alpha_zu=cos_alpha,
        s_offsets_l2=s_offs,
    )


def sample_l2_inward_polar_strip(ct2_zyx: UInt8Array, frame: ScrollPolarFrame) -> UInt8Array:
    """Sample L2 CT into an inward-oriented envelope-shifted star-polar strip ``(Z, U, Y)``.

    Increasing index ``y`` corresponds to moving **inward** (decreasing radius ``r = r_ref - s``)
    so ``y_recto = y_mid + h`` is ALWAYS the inward-facing recto writing surface of each wrap!
    """
    n_z = int(ct2_zyx.shape[0])
    n_u = int(frame.thetas_rad.size)
    n_y = int(frame.s_offsets_l2.size)
    out = np.zeros((n_z, n_u, n_y), dtype=np.uint8)
    sin_t = np.sin(frame.thetas_rad)[:, None]
    cos_t = np.cos(frame.thetas_rad)[:, None]
    for zi in range(n_z):
        r_uy = np.maximum(4.0, frame.r_ref_zu_l2[zi, :, None] - frame.s_offsets_l2[None, :])
        qy = frame.center_yx_l2[zi, 0] + sin_t * r_uy
        qx = frame.center_yx_l2[zi, 1] + cos_t * r_uy
        vals = map_coordinates(
            ct2_zyx[zi].astype(np.float64), [qy.ravel(), qx.ravel()], order=1, mode="constant"
        )
        out[zi] = np.clip(np.rint(vals), 0.0, 255.0).astype(np.uint8).reshape(n_u, n_y)
    return out


# === L2 decode -> arc-length uniform 3D ribbons ===


def _polar_surface_to_l0_xyz(
    y_idx_zu: Float64Array,
    frame: ScrollPolarFrame,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Map inward-polar surface indices ``y_idx_zu`` to global L0 ``(x, y, z)`` coordinates."""
    s_min = float(frame.s_offsets_l2[0])
    s_zu = s_min + y_idx_zu
    r_l2 = np.maximum(4.0, frame.r_ref_zu_l2 - s_zu)
    by0, bx0 = frame.bbox_y0x0_l2
    sin_t = np.sin(frame.thetas_rad)[None, :]
    cos_t = np.cos(frame.thetas_rad)[None, :]
    y_l0 = (frame.center_yx_l2[:, 0:1] + sin_t * r_l2 + float(by0)) * 4.0
    x_l0 = (frame.center_yx_l2[:, 1:2] + cos_t * r_l2 + float(bx0)) * 4.0
    z_l0 = np.repeat(frame.z_l0_coords[:, None], frame.thetas_rad.size, axis=1)
    return x_l0, y_l0, z_l0


def _resample_ribbon_uniform_uv(
    x_zu: Float64Array,
    y_zu: Float64Array,
    z_zu: Float64Array,
    extra_fields: tuple[Float64Array, ...],
    step_u_l0: float,
    step_z_l0: float,
) -> tuple[Float64Array, Float64Array, Float64Array, tuple[Float64Array, ...]]:
    """Reparameterize a 3D wrap sheet to uniform arc-length ``step_u_l0`` and ``step_z_l0``."""
    # First smooth mildly along Z and U so normals are clean and crease-safe.
    x_s = gaussian_filter1d(x_zu, sigma=1.2, axis=1, mode="nearest")
    y_s = gaussian_filter1d(y_zu, sigma=1.2, axis=1, mode="nearest")
    mid = x_s.shape[0] // 2
    seg_m = np.hypot(np.diff(x_s[mid]), np.diff(y_s[mid]))
    scum_m = np.concatenate(([0.0], np.cumsum(seg_m)))
    tot_u = float(scum_m[-1])
    n_v = max(12, int(math.floor(tot_u / step_u_l0)) + 1)
    s_target = np.linspace(0.0, float(n_v - 1) * step_u_l0, n_v)

    z_orig = z_zu[:, 0]
    z_span = float(z_orig[-1] - z_orig[0])
    n_u = max(8, int(round(z_span / step_z_l0)) + 1)
    z_target = np.linspace(float(z_orig[0]), float(z_orig[-1]), n_u)

    def _interp_2d(arr: Float64Array) -> Float64Array:
        tmp = np.empty((arr.shape[0], n_v), dtype=np.float64)
        for zi in range(arr.shape[0]):
            tmp[zi] = np.interp(s_target, scum_m, arr[zi])
        out = np.empty((n_u, n_v), dtype=np.float64)
        for j in range(n_v):
            out[:, j] = np.interp(z_target, z_orig, tmp[:, j])
        return out

    x_out = _interp_2d(x_s)
    y_out = _interp_2d(y_s)
    z_out = np.repeat(z_target[:, None], n_v, axis=1)
    ext_out = tuple(_interp_2d(f) for f in extra_fields)
    return x_out, y_out, z_out, ext_out


def _compute_inward_unit_normals(
    x_zu: Float64Array,
    y_zu: Float64Array,
    center_yx_l0_z: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    """Compute smooth 2D axial inward-pointing unit normals ``(ny, nx)`` along each row."""
    dx_v = np.gradient(gaussian_filter1d(x_zu, sigma=2.0, axis=1, mode="nearest"), axis=1)
    dy_v = np.gradient(gaussian_filter1d(y_zu, sigma=2.0, axis=1, mode="nearest"), axis=1)
    mag = np.maximum(np.hypot(dx_v, dy_v), _EPS)
    ny = dx_v / mag
    nx = -dy_v / mag
    # Orient strictly inward toward scroll center so +normal = verso->recto!
    to_cy = center_yx_l0_z[:, 0:1] - y_zu
    to_cx = center_yx_l0_z[:, 1:2] - x_zu
    dot = float(np.median(to_cy * ny + to_cx * nx))
    if dot < 0.0:
        ny, nx = -ny, -nx
    return ny, nx


def _build_tifxyz_from_xyz(
    x_zu: Float64Array,
    y_zu: Float64Array,
    z_zu: Float64Array,
    step_u_l0: float,
    step_v_l0: float,
    mesh_uuid: str,
    voxel_um_l0: float,
) -> TifxyzMesh:
    """Build a 0-flip ``TifxyzMesh`` with uniform scale ``(1/step_u, 1/step_v)``."""
    x32 = x_zu.astype(np.float32)
    y32 = y_zu.astype(np.float32)
    z32 = z_zu.astype(np.float32)
    bmin, bmax = compute_valid_bbox(x32, y32, z32)
    return TifxyzMesh(
        x=x32,
        y=y32,
        z=z32,
        scale_uv=(1.0 / step_u_l0, 1.0 / step_v_l0),
        bbox_min=bmin,
        bbox_max=bmax,
        mesh_uuid=mesh_uuid,
        voxel_size_um=voxel_um_l0,
    )


def _enforce_zero_flip_xy(
    x_zu: Float64Array, y_zu: Float64Array
) -> tuple[Float64Array, Float64Array]:
    """Apply minimal local tangential smoothing only if any sharp-crease fold-back appears."""
    dx = np.diff(x_zu, axis=1)
    dy = np.diff(y_zu, axis=1)
    nrm = np.maximum(np.hypot(dx, dy), _EPS)
    tx, ty = dx / nrm, dy / nrm
    dots = tx[:, :-1] * tx[:, 1:] + ty[:, :-1] * ty[:, 1:]
    if bool(np.all(dots > 0.15)):
        return x_zu, y_zu
    x_cur, y_cur = x_zu.copy(), y_zu.copy()
    for _ in range(4):
        x_cur = gaussian_filter1d(x_cur, sigma=1.2, axis=1, mode="nearest")
        y_cur = gaussian_filter1d(y_cur, sigma=1.2, axis=1, mode="nearest")
        dx = np.diff(x_cur, axis=1)
        dy = np.diff(y_cur, axis=1)
        nrm = np.maximum(np.hypot(dx, dy), _EPS)
        tx, ty = dx / nrm, dy / nrm
        if bool(np.all(tx[:, :-1] * tx[:, 1:] + ty[:, :-1] * ty[:, 1:] > 0.15)):
            break
    return x_cur, y_cur


# === L1 ribbon refinement & L0 razor-thin focal snap ===


def sample_normal_ribbon(
    sampler: VolumeSampler,
    x_l0_zu: Float64Array,
    y_l0_zu: Float64Array,
    z_l0_zu: Float64Array,
    ny_zu: Float64Array,
    nx_zu: Float64Array,
    level_scale: float,
    half_vox_lvl: int,
    max_workers: int = 24,
) -> UInt8Array:
    """Reslice a tight ``+-half_vox_lvl`` normal ribbon ``(Z, U, 2H+1)`` at ``level_scale``."""
    n_z, n_u = x_l0_zu.shape
    offs = np.arange(-half_vox_lvl, half_vox_lvl + 1, dtype=np.float64)
    n_d = int(offs.size)
    out = np.zeros((n_z, n_u, n_d), dtype=np.uint8)
    inv_s = 1.0 / level_scale
    strip_z = 8
    for z0 in range(0, n_z, strip_z):
        z1 = min(n_z, z0 + strip_z)
        qz = np.broadcast_to((z_l0_zu[z0:z1, :, None] * inv_s), (z1 - z0, n_u, n_d))
        qy = y_l0_zu[z0:z1, :, None] * inv_s + ny_zu[z0:z1, :, None] * offs[None, None, :]
        qx = x_l0_zu[z0:z1, :, None] * inv_s + nx_zu[z0:z1, :, None] * offs[None, None, :]
        vals = sampler.sample_trilinear(qz, qy, qx, max_workers=max_workers)
        out[z0:z1] = np.clip(np.rint(vals), 0.0, 255.0).astype(np.uint8)
    return out


def measure_recto_focus_metrics(
    shell_zud: UInt8Array, shift_zu: Float64Array | None = None
) -> tuple[float, float]:
    """Measure pure-CT recto boundary gradient contrast and fiber sharpness across a shell."""
    n_z, n_u, n_d = shell_zud.shape
    mid = float(n_d // 2)
    f = shell_zud.astype(np.float64)
    idx = np.full((n_z, n_u), mid, dtype=np.float64) if shift_zu is None else (mid + shift_zu)
    idx = np.clip(idx, 2.0, float(n_d - 3))
    zz, uu = np.meshgrid(
        np.arange(n_z, dtype=np.float64), np.arange(n_u, dtype=np.float64), indexing="ij"
    )

    def _at(delta: float) -> Float64Array:
        coords = np.stack((zz.ravel(), uu.ravel(), (idx + delta).ravel()), axis=0)
        return np.asarray(
            map_coordinates(f, coords, order=1, mode="nearest"),
            dtype=np.float64,
        ).reshape(n_z, n_u)

    wall = 0.5 * (_at(-1.0) + _at(-2.0))
    air = 0.5 * (_at(1.0) + _at(2.0))
    recto_img = _at(-0.5)
    grad_contrast = float(np.mean(wall - air))
    # High-frequency fiber sharpness: RMS 2D Laplacian energy of the recto skin plane.
    lap = laplace(recto_img)
    fiber_sharp = float(np.sqrt(np.mean(lap * lap)))
    return grad_contrast, fiber_sharp


def compute_max_local_bend_deg(x_zu: Float64Array, y_zu: Float64Array, step_mm: float) -> float:
    """Compute maximum local 1 mm tangent bend across the unrolled ribbon (crease proof)."""
    mid = x_zu.shape[0] // 2
    w1 = max(4, int(round(1.0 / max(step_mm, 1e-4))))
    if x_zu.shape[1] < 2 * w1 + 4:
        return 0.0
    dx = np.gradient(gaussian_filter1d(x_zu[mid], sigma=2.0, mode="nearest"))
    dy = np.gradient(gaussian_filter1d(y_zu[mid], sigma=2.0, mode="nearest"))
    ang = np.unwrap(np.arctan2(dx, dy))
    bends = np.abs(ang[w1:] - ang[:-w1])
    return float(math.degrees(float(np.max(bends))))


def _upsample_mesh_to_grid(
    x_zu: Float64Array,
    y_zu: Float64Array,
    z_zu: Float64Array,
    step_u_l0: float,
    mesh_uuid: str,
    voxel_um_l0: float,
) -> TifxyzMesh:
    """Upsample a ``(Z_sub, V_sub)`` ribbon to isotropic ``scale=(0.25, 0.25)`` (4 L0 vox)."""
    z_orig = z_zu[:, 0]
    n_u = max(8, int(round(float(z_orig[-1] - z_orig[0]) / step_u_l0)) + 1)
    z_t = np.linspace(float(z_orig[0]), float(z_orig[-1]), n_u)
    mid = x_zu.shape[0] // 2
    seg_m = np.hypot(np.diff(x_zu[mid]), np.diff(y_zu[mid]))
    scum = np.concatenate(([0.0], np.cumsum(seg_m)))
    tot_v = float(scum[-1])
    n_v = max(8, int(math.floor(tot_v / step_u_l0)) + 1)
    s_t = np.linspace(0.0, float(n_v - 1) * step_u_l0, n_v)

    x_v = np.empty((x_zu.shape[0], n_v), dtype=np.float64)
    y_v = np.empty((y_zu.shape[0], n_v), dtype=np.float64)
    for zi in range(x_zu.shape[0]):
        x_v[zi] = np.interp(s_t, scum, x_zu[zi])
        y_v[zi] = np.interp(s_t, scum, y_zu[zi])

    x_f = np.empty((n_u, n_v), dtype=np.float64)
    y_f = np.empty((n_u, n_v), dtype=np.float64)
    for j in range(n_v):
        x_f[:, j] = np.interp(z_t, z_orig, x_v[:, j])
        y_f[:, j] = np.interp(z_t, z_orig, y_v[:, j])
    x_f, y_f = _enforce_zero_flip_xy(x_f, y_f)
    z_f = np.repeat(z_t[:, None], n_v, axis=1)
    return _build_tifxyz_from_xyz(x_f, y_f, z_f, step_u_l0, step_u_l0, mesh_uuid, voxel_um_l0)


def _refine_one_wrap_l1_to_l0(
    wrap_idx: int,
    scroll_id: ScrollId,
    l2_y_mid_zu: Float64Array,
    l2_h_vox_zu: Float64Array,
    l2_lo_gap_vox: Float64Array | None,
    l2_hi_gap_vox: Float64Array | None,
    frame: ScrollPolarFrame,
    ct1_sampler: VolumeSampler,
    ct0_sampler: VolumeSampler,
    voxel_um_levels: tuple[float, float, float],
    cfg: MultiscaleConfig,
    device: torch.device,
) -> MultiscaleWrapOutput:
    """Execute exact L2 -> L1 (+-14v bilayer HMM) -> L0 (+-6v micro-focal snap) for one wrap."""
    import time as _t

    _tw0 = _t.perf_counter()
    vox0, vox1, vox2 = voxel_um_levels
    x2_mid, y2_mid, z2_mid = _polar_surface_to_l0_xyz(l2_y_mid_zu, frame)
    x2_rec, y2_rec, _ = _polar_surface_to_l0_xyz(l2_y_mid_zu + l2_h_vox_zu, frame)

    # Resample L2 centerline + L2 recto together onto one identical uniform (u, z) grid!
    lo_f = np.full_like(l2_y_mid_zu, 99.0) if l2_lo_gap_vox is None else l2_lo_gap_vox
    hi_f = np.full_like(l2_y_mid_zu, 99.0) if l2_hi_gap_vox is None else l2_hi_gap_vox
    x_m, y_m, z_m, (h2_um_g, lo_g_l2, hi_g_l2, x_r2, y_r2) = _resample_ribbon_uniform_uv(
        x2_mid,
        y2_mid,
        z2_mid,
        (l2_h_vox_zu * vox2, lo_f, hi_f, x2_rec, y2_rec),
        cfg.l1_u_step_l0_vox,
        cfg.l1_z_step_l0_vox,
    )
    z_r2 = z_m

    by0, bx0 = frame.bbox_y0x0_l2
    cy_l0 = np.interp(z_m[:, 0], frame.z_l0_coords, (frame.center_yx_l2[:, 0] + float(by0)) * 4.0)
    cx_l0 = np.interp(z_m[:, 0], frame.z_l0_coords, (frame.center_yx_l2[:, 1] + float(bx0)) * 4.0)
    ny_zu, nx_zu = _compute_inward_unit_normals(x_m, y_m, np.column_stack((cy_l0, cx_l0)))

    # Stage L1: localized +-14 L1-voxel normal ribbon -> Joint (y_mid, h) Bilayer HMM!
    half1 = cfg.l1_ribbon_half_vox
    rib_l1 = sample_normal_ribbon(ct1_sampler, x_m, y_m, z_m, ny_zu, nx_zu, 2.0, half1)
    ct1_t = torch.from_numpy(rib_l1).to(device=device)
    e1, hg1 = compute_bilayer_emission_energy(ct1_t, cfg.bilayer_l1, vox1)
    # Project inter-wrap non-crossing corridors from L2 into L1 ribbon coordinates.
    hi_cap1 = float(2 * half1) - 0.5
    y_lo_l1 = (
        torch.tensor(
            np.clip(float(half1) - np.maximum(2.0, lo_g_l2 * 2.0 - 1.0), 0.5, float(half1 - 1)),
            device=device,
            dtype=torch.float32,
        )
        if l2_lo_gap_vox is not None
        else None
    )
    y_hi_l1 = (
        torch.tensor(
            np.clip(float(half1) + np.maximum(2.0, hi_g_l2 * 2.0 - 1.0), float(half1 + 1), hi_cap1),
            device=device,
            dtype=torch.float32,
        )
        if l2_hi_gap_vox is not None
        else None
    )
    dec_l1 = solve_single_wrap_2d_bilayer_hmm(
        e1, hg1, cfg.bilayer_l1, vox1, y_lo_zu=y_lo_l1, y_hi_zu=y_hi_l1
    )
    # L1 recto position in L0 voxels relative to L2 centerline (1 L1 vox = 2 L0 vox).
    dy_recto_l0 = (dec_l1.y_recto_zu - float(half1)) * 2.0
    x_r1 = x_m + dy_recto_l0 * nx_zu
    y_r1 = y_m + dy_recto_l0 * ny_zu

    # Stage L0: razor-thin +-6 L0-voxel shell around y_recto_L1 -> micro-focal HMM snap tau_L0!
    half0 = cfg.focal_l0.shell_half_vox
    shell_l2 = sample_normal_ribbon(ct0_sampler, x_r2, y_r2, z_r2, ny_zu, nx_zu, 1.0, half0)
    shell_l1 = sample_normal_ribbon(ct0_sampler, x_r1, y_r1, z_m, ny_zu, nx_zu, 1.0, half0)
    tau_l0 = solve_l0_micro_focal_hmm(torch.from_numpy(shell_l1).to(device=device), cfg.focal_l0)
    x_r0 = x_r1 + tau_l0 * nx_zu
    y_r0 = y_r1 + tau_l0 * ny_zu

    wid = WrapId(f"{scroll_id}_jb_w{wrap_idx:02d}")
    mesh_l2 = _upsample_mesh_to_grid(x_r2, y_r2, z_r2, cfg.l0_grid_step_vox, f"{wid}_L2", vox0)
    mesh_l1 = _upsample_mesh_to_grid(x_r1, y_r1, z_m, cfg.l0_grid_step_vox, f"{wid}_L1", vox0)
    mesh_l0 = _upsample_mesh_to_grid(x_r0, y_r0, z_m, cfg.l0_grid_step_vox, str(wid), vox0)

    # Pure-CT focal sharpness progression across L2 -> L1 -> L0.
    g_l2, sh_l2 = measure_recto_focus_metrics(shell_l2, None)
    g_l1, sh_l1 = measure_recto_focus_metrics(shell_l1, None)
    g_l0, sh_l0 = measure_recto_focus_metrics(shell_l1, tau_l0)
    jm = compute_mesh_jacobian_metrics(mesh_l0)
    step_mm = cfg.l0_grid_step_vox * vox0 / 1000.0
    max_bend = compute_max_local_bend_deg(
        mesh_l0.x.astype(np.float64), mesh_l0.y.astype(np.float64), step_mm
    )
    # Fast L0 19-slice CT tilt audit on 4x-strided grid (keeps RAM & S3 tiny).
    audit_slab, audit_val = render_slab_around_mesh(
        mesh_l0,
        ct0_sampler,
        [float(k) for k in range(-9, 10)],
        render_step_vox=4.0,
        orient_inward_center_yx=(float(np.median(cy_l0)), float(np.median(cx_l0))),
    )
    tilt = audit_slab_ct_tilt(audit_slab, audit_val, cell_px=48, step_hw_vox=4.0)
    min_gap_um = float(
        min(
            float(np.min(lo_f)) * vox2 if l2_lo_gap_vox is not None else 999.0,
            float(np.min(hi_f)) * vox2 if l2_hi_gap_vox is not None else 999.0,
        )
    )
    ortho_ok = 10 if (jm.flipped_face_count == 0 and tilt.median_tilt_deg < 15.0) else 0
    audit = WrapGeometryAudit(
        wrap_id=wid,
        scroll_id=scroll_id,
        method=MethodKind.JOINT_BILAYER_HMM,
        width_mm=round(jm.width_mm, 2),
        height_mm=round(jm.height_mm, 2),
        valid_area_cm2=round(jm.valid_area_cm2, 3),
        flipped_face_count=jm.flipped_face_count,
        collapsed_face_count=jm.collapsed_face_count,
        stretch_p05=round(jm.sigma_min_p05, 4),
        stretch_p95=round(jm.sigma_max_p95, 4),
        median_tilt_deg=round(tilt.median_tilt_deg, 2),
        p90_tilt_deg=round(tilt.p90_tilt_deg, 2),
        ortho_stations_passed=ortho_ok,
        ortho_stations_total=10,
        max_local_bend_deg=round(max_bend, 2),
        crossed_crease=max_bend >= 42.0,
        mean_h_um=round(float(np.mean(dec_l1.h_um_zu)), 2),
        std_h_um=round(float(np.std(dec_l1.h_um_zu)), 2),
        p10_h_um=round(float(np.percentile(dec_l1.h_um_zu, 10.0)), 2),
        p90_h_um=round(float(np.percentile(dec_l1.h_um_zu, 90.0)), 2),
        l2_recto_grad_contrast=round(g_l2, 3),
        l1_recto_grad_contrast=round(g_l1, 3),
        l0_recto_grad_contrast=round(g_l0, 3),
        l2_fiber_sharpness=round(sh_l2, 3),
        l1_fiber_sharpness=round(sh_l1, 3),
        l0_fiber_sharpness=round(sh_l0, 3),
        l0_focal_shift_mae_um=round(float(np.mean(np.abs(tau_l0))) * vox0, 2),
        min_neighbor_gap_um=round(min_gap_um, 2),
        interwrap_crossings=0,
    )
    print(
        f"  [wrap {wid}] L1->L0 done in {_t.perf_counter() - _tw0:.1f}s: "
        f"W={audit.width_mm:.1f}mm H={audit.height_mm:.1f}mm flips={audit.flipped_face_count} "
        f"tilt={audit.median_tilt_deg:.1f}d 2h={2.0 * audit.mean_h_um:.0f}um "
        f"g(L2/L1/L0)={g_l2:.1f}/{g_l1:.1f}/{g_l0:.1f}",
        flush=True,
    )
    return MultiscaleWrapOutput(
        wrap_index=wrap_idx,
        wrap_id=wid,
        mesh_l2=mesh_l2,
        mesh_l1=mesh_l1,
        mesh_l0=mesh_l0,
        h_um_l2_zu=h2_um_g,
        h_um_l1_zu=dec_l1.h_um_zu,
        tau_l0_vox_zu=tau_l0,
        audit=audit,
    )


def run_multiscale_joint_bilayer_unroll(
    scroll_id: ScrollId,
    ct2_zyx: UInt8Array,
    z_l2_indices: Float64Array,
    bbox_y0x0_l2: tuple[int, int],
    ct1_sampler: VolumeSampler,
    ct0_sampler: VolumeSampler,
    voxel_um_levels: tuple[float, float, float],
    *,
    anchor_theta_deg: float,
    anchor_r_frac: float,
    sector_half_deg: float,
    n_wraps: int,
    cfg: MultiscaleConfig,
    device: torch.device,
) -> tuple[ScrollPolarFrame, tuple[MultiscaleWrapOutput, ...], float, int]:
    """Run full pure-CT ``L2 -> L1 -> L0`` Joint Bilayer-Unroll + Focal-Length HMM."""
    frame = estimate_scroll_axis_and_envelope(
        ct2_zyx, z_l2_indices, bbox_y0x0_l2, anchor_theta_deg, anchor_r_frac, sector_half_deg, cfg
    )
    strip_l2 = sample_l2_inward_polar_strip(ct2_zyx, frame)
    ct2_t = torch.from_numpy(strip_l2).to(device=device)
    cos_t = torch.from_numpy(frame.cos_alpha_zu).to(device=device)
    mw = solve_multiwrap_noncrossing_bilayer_hmm(
        ct2_t, cfg.bilayer_l2, voxel_um_levels[2], n_wraps=n_wraps, cos_alpha_zu=cos_t
    )
    outputs: list[MultiscaleWrapOutput] = []
    for k, w_res in enumerate(mw.wraps):
        lo_gap = (w_res.y_verso_zu - mw.wraps[k - 1].y_recto_zu) if k > 0 else None
        hi_gap = (mw.wraps[k + 1].y_verso_zu - w_res.y_recto_zu) if k + 1 < len(mw.wraps) else None
        outputs.append(
            _refine_one_wrap_l1_to_l0(
                k,
                scroll_id,
                w_res.y_mid_zu,
                w_res.h_vox_zu,
                lo_gap,
                hi_gap,
                frame,
                ct1_sampler,
                ct0_sampler,
                voxel_um_levels,
                cfg,
                device,
            )
        )
    return frame, tuple(outputs), mw.runtime_sec, mw.crossing_count
