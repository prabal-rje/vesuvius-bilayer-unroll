"""Synthetic 3D bent/creased multi-wrap papyrus CT generator for $0.00 local verification.

Generates realistic multi-wrap CT stacks with:
- Ground-truth bilayer centerlines y_mid(z, u) and varying half-thickness h(z, u),
- Localized internal delamination bubbles (outer walls stay bright while midline dips!),
- Sharp creases / oval bends and axial Z-drift across the full Z-section,
- Double-thick sheet-merging traps (two adjacent sheets separated by a narrow gap),
- Exact L0 -> L1 -> L2 downsampled 3D CT pyramids for coarse-to-fine focal-error collapse tests.

File map:
- Synthetic data records: SyntheticStripCase, SyntheticPyramidCase.
- 2D/3D strip generators: double-sheet merge trap and delamination-bubble multi-wrap strip.
- Full 3D curved/creased scroll pyramid generator (L0, L1, L2) with exact ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from vesuvius_bilayer.types import Float64Array, UInt8Array

# === Synthetic data records ===


@dataclass(frozen=True, slots=True)
class SyntheticStripCase:
    """Synthetic (Z, U, Y) CT strip with exact bilayer ground truth."""

    ct_zuy: UInt8Array
    y_mid_gt_kzu: Float64Array  # (K, Z, U)
    h_vox_gt_kzu: Float64Array  # (K, Z, U)
    y_recto_gt_kzu: Float64Array  # (K, Z, U)
    y_verso_gt_kzu: Float64Array  # (K, Z, U)
    voxel_um: float


@dataclass(frozen=True, slots=True)
class SyntheticPyramidCase:
    """Synthetic 3D curved/creased multi-wrap scroll CT pyramid (L0, L1, L2) with exact GT."""

    ct0_zyx: UInt8Array
    ct1_zyx: UInt8Array
    ct2_zyx: UInt8Array
    center_yx_l0: tuple[float, float]
    thetas_rad: Float64Array
    r_mid_gt_kzu_l0: Float64Array
    h_gt_kzu_l0: Float64Array
    r_recto_gt_kzu_l0: Float64Array
    voxel_um_levels: tuple[float, float, float]


# === 2D/3D strip generators ===


def _render_bilayer_sheet_profile(
    y_grid: Float64Array,
    y_mid: Float64Array,
    h_vox: Float64Array,
    bubble_strength: Float64Array,
    wall_amp: float = 135.0,
) -> Float64Array:
    """Render a realistic carbonized papyrus bilayer with optional internal delamination bubble."""
    dist = np.abs(y_grid - y_mid[:, :, None])
    hw = h_vox[:, :, None]
    # Smooth top-hat bilayer with sharp outer faces (sigma ~ 0.45 vox).
    sheet = 0.5 * (1.0 - np.tanh((dist - hw) / 0.42))
    # Outer walls slightly denser + internal bubble carves only the core inside |y - y_mid| < 0.55h.
    core = np.exp(-0.5 * (dist / np.maximum(0.32 * hw, 0.35)) ** 2)
    dip = bubble_strength[:, :, None] * 0.72 * core
    return wall_amp * np.clip(sheet - dip, 0.0, 1.0)


def make_double_sheet_merge_trap_strip(
    rng: np.random.Generator,
    n_z: int = 8,
    n_u: int = 48,
    n_y: int = 56,
    voxel_um: float = 18.0,
) -> SyntheticStripCase:
    """Build a synthetic double-thick sheet-merging trap with two closely spaced sheets.

    Sheet 0 (2h ~ 180 um) and Sheet 1 (2h ~ 180 um) pinch close together across a crease
    (gap ~ 45 um) so a naive wide box / centerline-only tracker merges them into one ~405 um
    double sheet, while the calibrated bilayer thickness prior keeps each sheet separated.
    """
    uu = np.linspace(0.0, 1.0, n_u, dtype=np.float64)[None, :]
    zz = np.linspace(0.0, 1.0, n_z, dtype=np.float64)[:, None]
    # Sharp V-crease bend at u = 0.50 with slight Z drift.
    crease = 4.2 * np.exp(-(((uu - 0.50) / 0.14) ** 2))
    z_drift = 1.6 * (zz - 0.5)
    h0 = 5.0 + 0.5 * np.sin(2.0 * np.pi * uu)  # ~180 um full thickness at 18 um/vox
    h1 = 4.8 + 0.4 * np.cos(2.0 * np.pi * uu)
    # Gap pinches down to 2.5 vox (45 um) right across the crease!
    gap = 4.2 - 1.7 * np.exp(-(((uu - 0.50) / 0.18) ** 2))
    y0 = 17.5 + crease + z_drift
    y1 = y0 + h0 + gap + h1

    # Add a genuine internal delamination bubble on Sheet 0 away from the merge trap.
    bub0 = np.broadcast_to(0.85 * np.exp(-(((uu - 0.28) / 0.08) ** 2)), (n_z, n_u))
    bub1 = np.zeros((n_z, n_u), dtype=np.float64)

    y_grid = np.arange(n_y, dtype=np.float64)[None, None, :]
    vol = np.full((n_z, n_u, n_y), 32.0, dtype=np.float64)
    vol += _render_bilayer_sheet_profile(y_grid, y0, np.broadcast_to(h0, (n_z, n_u)), bub0, 138.0)
    vol += _render_bilayer_sheet_profile(y_grid, y1, np.broadcast_to(h1, (n_z, n_u)), bub1, 135.0)
    vol += rng.normal(0.0, 6.5, size=vol.shape)
    ct = np.clip(np.rint(vol), 0.0, 255.0).astype(np.uint8)

    y_mid_gt = np.stack((y0, y1), axis=0)
    h_gt = np.stack((np.broadcast_to(h0, (n_z, n_u)), np.broadcast_to(h1, (n_z, n_u))), axis=0)
    return SyntheticStripCase(
        ct_zuy=ct,
        y_mid_gt_kzu=y_mid_gt,
        h_vox_gt_kzu=h_gt,
        y_recto_gt_kzu=y_mid_gt + h_gt,
        y_verso_gt_kzu=y_mid_gt - h_gt,
        voxel_um=voxel_um,
    )


def make_creased_multiscale_pyramid(
    rng: np.random.Generator,
    n_z_l0: int = 64,
    xy_l0: int = 288,
    n_wraps: int = 3,
    voxel_um_l0: float = 10.0,
) -> SyntheticPyramidCase:
    """Generate a synthetic 3D curved/creased multi-wrap scroll pyramid ``(L0, L1, L2)``.

    Includes varying thickness (150-220 um), a sharp crease bend, axial Z-drift, and a
    localized delamination bubble on the middle wrap so coarse-to-fine ``L2 -> L1 -> L0``
    focal recovery can be measured exactly against known ground truth.
    """
    cy, cx = 0.5 * float(xy_l0), 0.5 * float(xy_l0)
    yy, xx = np.mgrid[0:xy_l0, 0:xy_l0].astype(np.float64)
    dy, dx = yy - cy, xx - cx
    rr = np.hypot(dy, dx)
    th = np.arctan2(dy, dx)  # [-pi, pi]

    # Oval eccentricity + sharp crease bump near theta = 0 rad.
    oval = 1.0 + 0.12 * np.cos(2.0 * th)
    crease = 9.0 * np.exp(-((th / 0.24) ** 2))
    # Sheet radii (in L0 vox) spaced by ~26 vox (260 um), sheet full thickness 2h ~ 160-210 um.
    base_radii = [108.0, 80.0, 54.0][:n_wraps]
    vol0 = np.full((n_z_l0, xy_l0, xy_l0), 26.0, dtype=np.float64)
    # Add low-density scroll silhouette background so pure-CT envelope matches real scrolls.
    vol0[:, rr < 126.0 * oval] = 34.0

    thetas_eval = np.linspace(-0.75, 0.75, 64, dtype=np.float64)
    r_mid_gt = np.zeros((n_wraps, n_z_l0, thetas_eval.size), dtype=np.float64)
    h_gt = np.zeros((n_wraps, n_z_l0, thetas_eval.size), dtype=np.float64)

    for zi in range(n_z_l0):
        z_frac = (float(zi) / max(float(n_z_l0 - 1), 1.0)) - 0.5
        z_shift = 4.0 * z_frac
        for k, r0 in enumerate(base_radii):
            r_mid_2d = r0 * oval + crease + z_shift
            # Varying physical half-thickness 8.0 .. 10.5 L0 vox (160..210 um full sheet).
            h_2d = 8.5 + 1.4 * np.sin(2.5 * th + 0.8 * k)
            # Delamination bubble on wrap 1 around theta = +0.25, z_frac = 0.0.
            bub_2d = (
                0.78 * np.exp(-(((th - 0.25) / 0.14) ** 2)) * np.exp(-((z_frac / 0.22) ** 2))
                if k == 1
                else np.zeros_like(th)
            )
            dist = np.abs(rr - r_mid_2d)
            sheet = 0.5 * (1.0 - np.tanh((dist - h_2d) / 0.65))
            core = np.exp(-0.5 * (dist / np.maximum(0.32 * h_2d, 0.8)) ** 2)
            # Add fine fibrous texture strictly on the inward recto skin (rr ~ r_mid - h).
            recto_band = np.exp(-0.5 * ((rr - (r_mid_2d - h_2d + 0.8)) / 0.9) ** 2)
            fibers = 14.0 * np.sin(0.85 * th * r0 + 0.4 * zi) * recto_band
            vol0[zi] += 135.0 * np.clip(sheet - 0.70 * bub_2d * core, 0.0, 1.0) + fibers

            oval_e = 1.0 + 0.12 * np.cos(2.0 * thetas_eval)
            cr_e = 9.0 * np.exp(-((thetas_eval / 0.24) ** 2))
            r_mid_gt[k, zi] = r0 * oval_e + cr_e + z_shift
            h_gt[k, zi] = 8.5 + 1.4 * np.sin(2.5 * thetas_eval + 0.8 * k)

    vol0 = gaussian_filter(vol0, sigma=(0.4, 0.5, 0.5)) + rng.normal(0.0, 5.5, size=vol0.shape)
    ct0 = np.clip(np.rint(vol0), 0.0, 255.0).astype(np.uint8)
    # Exact 2x2x2 and 4x4x4 box-average downsampling matching OME-Zarr L1 and L2 pyramids.
    ct1 = (
        ct0.reshape(n_z_l0 // 2, 2, xy_l0 // 2, 2, xy_l0 // 2, 2)
        .mean(axis=(1, 3, 5))
        .round()
        .astype(np.uint8)
    )
    ct2 = (
        ct1.reshape(n_z_l0 // 4, 2, xy_l0 // 4, 2, xy_l0 // 4, 2)
        .mean(axis=(1, 3, 5))
        .round()
        .astype(np.uint8)
    )
    # Inward recto face sits at r_mid - h (smaller radius = closer to scroll center).
    return SyntheticPyramidCase(
        ct0_zyx=ct0,
        ct1_zyx=ct1,
        ct2_zyx=ct2,
        center_yx_l0=(cy, cx),
        thetas_rad=thetas_eval,
        r_mid_gt_kzu_l0=r_mid_gt,
        h_gt_kzu_l0=h_gt,
        r_recto_gt_kzu_l0=r_mid_gt - h_gt,
        voxel_um_levels=(voxel_um_l0, 2.0 * voxel_um_l0, 4.0 * voxel_um_l0),
    )
