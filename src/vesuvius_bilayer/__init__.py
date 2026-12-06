"""Pure-CT multiscale Joint Bilayer HMM unroller for rolled Herculaneum papyrus.

Tracks coupled sheet centerline and half-thickness from L2 to L1 to L0 directly on
raw CT volumes without pretrained surface-prediction models, emitting VC3D ``.tifxyz``
meshes with exact non-crossing barriers and FP64 Jacobian audits.
"""

from __future__ import annotations

from vesuvius_bilayer.bilayer_hmm import (
    build_h_grid_vox,
    compute_bilayer_emission_energy,
    solve_l0_micro_focal_hmm,
    solve_multiwrap_noncrossing_bilayer_hmm,
    solve_single_wrap_2d_bilayer_hmm,
)
from vesuvius_bilayer.multiscale import (
    MultiscaleWrapOutput,
    ScrollPolarFrame,
    estimate_scroll_axis_and_envelope,
    run_multiscale_joint_bilayer_unroll,
)
from vesuvius_bilayer.s3_tifxyz import (
    InMemoryVolumeSampler,
    MeshJacobianMetrics,
    ParallelS3ZarrReader,
    TifxyzMesh,
    VolumeSampler,
    audit_slab_ct_tilt,
    compute_mesh_jacobian_metrics,
    compute_mesh_unit_normals_zyx,
    load_tifxyz_from_dir,
    render_slab_around_mesh,
    save_tifxyz_to_dir,
)
from vesuvius_bilayer.synthetic import (
    make_creased_multiscale_pyramid,
    make_double_sheet_merge_trap_strip,
)
from vesuvius_bilayer.types import (
    BilayerDecodeResult,
    BilayerHmmConfig,
    FocalSnapConfig,
    MethodKind,
    MultiscaleConfig,
    MultiWrapDecodeResult,
    PyramidLevel,
    ScrollId,
    ScrollName,
    ScrollSectionSpec,
    VolumeId,
    WrapGeometryAudit,
    WrapId,
    get_scroll_spec,
)

__all__ = [
    "BilayerDecodeResult",
    "BilayerHmmConfig",
    "FocalSnapConfig",
    "InMemoryVolumeSampler",
    "MeshJacobianMetrics",
    "MethodKind",
    "MultiWrapDecodeResult",
    "MultiscaleConfig",
    "MultiscaleWrapOutput",
    "ParallelS3ZarrReader",
    "PyramidLevel",
    "ScrollId",
    "ScrollName",
    "ScrollSectionSpec",
    "ScrollPolarFrame",
    "TifxyzMesh",
    "VolumeId",
    "VolumeSampler",
    "WrapGeometryAudit",
    "WrapId",
    "audit_slab_ct_tilt",
    "build_h_grid_vox",
    "compute_bilayer_emission_energy",
    "compute_mesh_jacobian_metrics",
    "compute_mesh_unit_normals_zyx",
    "estimate_scroll_axis_and_envelope",
    "get_scroll_spec",
    "load_tifxyz_from_dir",
    "make_creased_multiscale_pyramid",
    "make_double_sheet_merge_trap_strip",
    "render_slab_around_mesh",
    "run_multiscale_joint_bilayer_unroll",
    "save_tifxyz_to_dir",
    "solve_l0_micro_focal_hmm",
    "solve_multiwrap_noncrossing_bilayer_hmm",
    "solve_single_wrap_2d_bilayer_hmm",
]
