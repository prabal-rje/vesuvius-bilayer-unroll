"""Immutable domain records, public non-prize S3 OME-Zarr scroll specs, and bilayer HMM configs.

File map:
- Typed identifiers and closed enums: ScrollId, VolumeId, WrapId, ScrollName, PyramidLevel.
- Public non-prize scroll OME-Zarr registry: PHerc1447 and PHerc0139 (~2.5 cm sections).
- Bilayer HMM and multiscale configs: BilayerHmmConfig, FocalSnapConfig, MultiscaleConfig.
- Output and evaluation records: BilayerDecodeResult, MultiWrapDecodeResult, WrapGeometryAudit.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final, NewType

import numpy as np
from numpy.typing import NDArray

# === Typed identifiers and closed enums ===

ScrollId = NewType("ScrollId", str)
VolumeId = NewType("VolumeId", str)
WrapId = NewType("WrapId", str)

Float64Array = NDArray[np.float64]
Float32Array = NDArray[np.float32]
Int64Array = NDArray[np.int64]
UInt8Array = NDArray[np.uint8]
BoolArray = NDArray[np.bool_]


class ScrollName(Enum):
    """Public non-prize Herculaneum synchrotron CT scrolls included as reproducible demos."""

    PHERC1447 = "PHerc1447"
    PHERC0139 = "PHerc0139"


class PyramidLevel(Enum):
    """Coarse-to-fine pyramid levels in the pure-CT multiscale bilayer unroller."""

    L2 = "L2"
    L1 = "L1"
    L0 = "L0"


class MethodKind(Enum):
    """Unrolling methods compared on matched scroll sections."""

    JOINT_BILAYER_HMM = "joint_bilayer_hmm"
    LASAGNA_BASELINE = "lasagna_baseline"


# === Public non-prize S3 OME-Zarr registry ===


@dataclass(frozen=True, slots=True)
class ScrollSectionSpec:
    """Verified public S3 OME-Zarr coordinates and Z-section plan for one demo scroll."""

    name: ScrollName
    scroll_id: ScrollId
    volume_id: VolumeId
    ct_zarr_prefix: str
    ct_level_keys: tuple[str, str, str]
    voxel_um_levels: tuple[float, float, float]
    ct_l0_shape_zyx: tuple[int, int, int]
    lasagna_prefix: str
    lasagna_stem: str
    lasagna_level_keys: tuple[str, str]
    z_min_l0: int
    z_max_l0: int
    anchor_z_l0: int
    anchor_theta_deg: float
    anchor_r_frac: float
    sector_half_deg: float
    n_target_wraps: int
    role_note: str

    @property
    def z_span_mm(self) -> float:
        """Return physical axial height of the target Z-section in millimeters."""
        return float(self.z_max_l0 - self.z_min_l0) * self.voxel_um_levels[0] / 1000.0


SCROLL_SPECS: Final[tuple[ScrollSectionSpec, ...]] = (
    ScrollSectionSpec(
        name=ScrollName.PHERC1447,
        scroll_id=ScrollId("PHerc1447"),
        volume_id=VolumeId("20250521151220"),
        ct_zarr_prefix="PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
        ct_level_keys=("0", "1", "2"),
        voxel_um_levels=(8.640, 17.280, 34.560),
        ct_l0_shape_zyx=(24297, 8343, 8343),
        lasagna_prefix=(
            "PHerc1447/representations/predictions/lasagna/20250521151220-lasagna-20260419180421"
        ),
        lasagna_stem="PHerc1447",
        lasagna_level_keys=("1", "2"),
        z_min_l0=8660,
        z_max_l0=11550,
        anchor_z_l0=10105,
        anchor_theta_deg=145.0,
        anchor_r_frac=0.620,
        sector_half_deg=78.0,
        n_target_wraps=4,
        role_note=(
            "Public synchrotron CT tight-fold oval benchmark centered on Z_L0=10105 "
            "(Z_L2=2526) crossing sharp 90-deg corner creases."
        ),
    ),
    ScrollSectionSpec(
        name=ScrollName.PHERC0139,
        scroll_id=ScrollId("PHerc0139"),
        volume_id=VolumeId("20260102150214"),
        ct_zarr_prefix="PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr",
        ct_level_keys=("2", "3", "4"),
        voxel_um_levels=(9.596, 19.192, 38.384),
        ct_l0_shape_zyx=(19239, 6628, 6628),
        lasagna_prefix=(
            "PHerc0139/representations/predictions/lasagna/20260102150214-lasagna-20260419180421-L2"
        ),
        lasagna_stem="PHerc0139-20260102150214-lasagna-20260724",
        lasagna_level_keys=("3", "4"),
        z_min_l0=3900,
        z_max_l0=6505,
        anchor_z_l0=5200,
        anchor_theta_deg=90.0,
        anchor_r_frac=0.560,
        sector_half_deg=78.0,
        n_target_wraps=4,
        role_note=(
            "Public scroll with aligned 9.596/19.192/38.384 um CT pyramid (levels 2/3/4)."
        ),
    ),
)


def get_scroll_spec(name: ScrollName) -> ScrollSectionSpec:
    """Return the verified ``ScrollSectionSpec`` for a public demo scroll.

    Examples:
        >>> round(get_scroll_spec(ScrollName.PHERC1447).z_span_mm, 1)
        25.0
        >>> get_scroll_spec(ScrollName.PHERC0139).ct_level_keys
        ('2', '3', '4')
    """
    for spec in SCROLL_SPECS:
        if spec.name is name:
            return spec
    raise KeyError(f"Unknown scroll name: {name}")


# === Bilayer HMM and multiscale configs ===


@dataclass(frozen=True, slots=True)
class BilayerHmmConfig:
    """Physical and variational weights for the coupled ``(y_mid, h)`` bilayer HMM."""

    h_min_um: float = 45.0
    h_max_um: float = 175.0
    n_h_states: int = 9
    nominal_thick_lo_um: float = 135.0
    nominal_thick_hi_um: float = 240.0
    merge_barrier_um: float = 295.0
    hard_double_thick_um: float = 320.0
    w_wall: float = 1.35
    w_interior: float = 0.55
    w_grad: float = 1.85
    w_trough: float = 1.45
    w_internal_trough_merge: float = 2.60
    w_thick_lo: float = 2.20
    w_thick_hi: float = 3.20
    w_thick_merge: float = 14.0
    lambda_yu: float = 0.75
    lambda_yz: float = 1.15
    lambda_hu: float = 1.10
    lambda_hz: float = 1.60
    huber_h_delta: float = 1.5
    max_dy_u: int = 3
    max_dy_z: int = 2
    max_dh_u: int = 2
    max_dh_z: int = 2
    gap_min_vox: float = 1.25
    n_mp_rounds: int = 4
    n_multiwrap_sweeps: int = 3
    mp_damping: float = 0.50


@dataclass(frozen=True, slots=True)
class FocalSnapConfig:
    """Pure-CT L0 razor-thin shell micro-focal HMM parameters (strictly <= +-2.5 L0 vox)."""

    shell_half_vox: int = 6
    max_snap_vox: int = 2
    w_grad: float = 2.00
    w_wall: float = 1.10
    w_air: float = 1.10
    w_anchor: float = 0.03
    lambda_u: float = 1.40
    lambda_z: float = 1.80
    n_mp_rounds: int = 3


@dataclass(frozen=True, slots=True)
class MultiscaleConfig:
    """Coarse-to-fine L2 -> L1 -> L0 coordinate and sampling settings."""

    l2_z_stride: int = 10
    l2_radial_half_vox: int = 56
    l2_theta_step_vox: float = 3.0
    l1_ribbon_half_vox: int = 14
    l1_u_step_l0_vox: float = 12.0
    l1_z_step_l0_vox: float = 48.0
    l0_grid_step_vox: float = 4.0
    bilayer_l2: BilayerHmmConfig = BilayerHmmConfig(
        h_min_um=40.0,
        h_max_um=175.0,
        n_h_states=7,
        nominal_thick_lo_um=115.0,
        nominal_thick_hi_um=235.0,
        max_dy_u=3,
        max_dy_z=2,
        gap_min_vox=1.0,
        n_mp_rounds=3,
        n_multiwrap_sweeps=2,
    )
    bilayer_l1: BilayerHmmConfig = BilayerHmmConfig(
        h_min_um=40.0,
        h_max_um=175.0,
        n_h_states=9,
        nominal_thick_lo_um=115.0,
        nominal_thick_hi_um=235.0,
        max_dy_u=2,
        max_dy_z=2,
        gap_min_vox=1.5,
        n_mp_rounds=3,
        n_multiwrap_sweeps=1,
    )
    focal_l0: FocalSnapConfig = FocalSnapConfig(n_mp_rounds=2)


# === Output and evaluation records ===


@dataclass(frozen=True, slots=True)
class BilayerDecodeResult:
    """Decoded coupled centerline ``y_mid`` and half-thickness ``h`` for one wrap."""

    y_mid_zu: Float64Array
    h_vox_zu: Float64Array
    y_recto_zu: Float64Array
    y_verso_zu: Float64Array
    h_um_zu: Float64Array
    total_energy: float
    mean_emit_energy: float


@dataclass(frozen=True, slots=True)
class MultiWrapDecodeResult:
    """Decoded non-crossing multi-wrap stack ordered strictly along the normal axis."""

    wraps: tuple[BilayerDecodeResult, ...]
    min_interwrap_gap_vox: float
    crossing_count: int
    runtime_sec: float


@dataclass(frozen=True, slots=True)
class WrapGeometryAudit:
    """Pure-CT geometric, Jacobian, crease-crossing, and focal-sharpness audit of one wrap."""

    wrap_id: WrapId
    scroll_id: ScrollId
    method: MethodKind
    width_mm: float
    height_mm: float
    valid_area_cm2: float
    flipped_face_count: int
    collapsed_face_count: int
    stretch_p05: float
    stretch_p95: float
    median_tilt_deg: float
    p90_tilt_deg: float
    ortho_stations_passed: int
    ortho_stations_total: int
    max_local_bend_deg: float
    crossed_crease: bool
    mean_h_um: float
    std_h_um: float
    p10_h_um: float
    p90_h_um: float
    l2_recto_grad_contrast: float
    l1_recto_grad_contrast: float
    l0_recto_grad_contrast: float
    l2_fiber_sharpness: float
    l1_fiber_sharpness: float
    l0_fiber_sharpness: float
    l0_focal_shift_mae_um: float
    min_neighbor_gap_um: float
    interwrap_crossings: int
