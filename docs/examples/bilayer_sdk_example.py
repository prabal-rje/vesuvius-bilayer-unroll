"""Minimal Python SDK example for pure-CT multiscale Joint Bilayer HMM unrolling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from vesuvius_bilayer import (
    BilayerHmmConfig,
    InMemoryVolumeSampler,
    MultiscaleConfig,
    ScrollId,
    make_creased_multiscale_pyramid,
    run_multiscale_joint_bilayer_unroll,
    save_tifxyz_to_dir,
)


def main() -> None:
    """Run an offline 3-wrap pure-CT unroll on a synthetic pyramid and export .tifxyz meshes."""
    pyr = make_creased_multiscale_pyramid(
        np.random.default_rng(77), n_z_l0=64, xy_l0=288, n_wraps=3
    )
    cfg = MultiscaleConfig(
        l2_z_stride=1,
        l2_radial_half_vox=14,
        l2_theta_step_vox=1.0,
        l1_ribbon_half_vox=12,
        l1_u_step_l0_vox=4.0,
        l1_z_step_l0_vox=8.0,
        l0_grid_step_vox=4.0,
        bilayer_l2=BilayerHmmConfig(
            h_min_um=55.0, h_max_um=155.0, n_h_states=7, gap_min_vox=0.75, n_mp_rounds=3
        ),
        bilayer_l1=BilayerHmmConfig(
            h_min_um=55.0, h_max_um=155.0, n_h_states=9, gap_min_vox=1.0, n_mp_rounds=3
        ),
    )
    _, wraps, _, crossings = run_multiscale_joint_bilayer_unroll(
        scroll_id=ScrollId("SDK_DEMO"),
        ct2_zyx=pyr.ct2_zyx,
        z_l2_indices=np.arange(pyr.ct2_zyx.shape[0], dtype=np.float64),
        bbox_y0x0_l2=(0, 0),
        ct1_sampler=InMemoryVolumeSampler(pyr.ct1_zyx),
        ct0_sampler=InMemoryVolumeSampler(pyr.ct0_zyx),
        voxel_um_levels=pyr.voxel_um_levels,
        anchor_theta_deg=0.0,
        anchor_r_frac=0.64,
        sector_half_deg=42.0,
        n_wraps=3,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    out_dir = Path("outputs/sdk_example")
    for w in wraps:
        save_tifxyz_to_dir(w.mesh_l0, out_dir / f"{w.wrap_id}.tifxyz")
        print(
            f"{w.wrap_id}: area={w.audit.valid_area_cm2:.2f} cm^2, "
            f"flips={w.audit.flipped_face_count}, mean_h={w.audit.mean_h_um:.1f} um"
        )
    print(f"Total inter-wrap crossings: {crossings}")


if __name__ == "__main__":
    main()
