"""Hypothesis property tests and synthetic physics tests for vesuvius-bilayer-unroll."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from vesuvius_bilayer.bilayer_hmm import (
    compute_bilayer_emission_energy,
    solve_l0_micro_focal_hmm,
    solve_multiwrap_noncrossing_bilayer_hmm,
    solve_naive_single_centerline_dp,
)
from vesuvius_bilayer.cli import main as cli_main
from vesuvius_bilayer.multiscale import run_multiscale_joint_bilayer_unroll
from vesuvius_bilayer.s3_tifxyz import (
    InMemoryVolumeSampler,
    TifxyzMesh,
    compute_mesh_jacobian_metrics,
    load_tifxyz_from_dir,
    save_tifxyz_to_dir,
)
from vesuvius_bilayer.synthetic import (
    make_creased_multiscale_pyramid,
    make_double_sheet_merge_trap_strip,
)
from vesuvius_bilayer.types import (
    BilayerHmmConfig,
    Float64Array,
    FocalSnapConfig,
    MultiscaleConfig,
    ScrollId,
)


@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_wraps=st.integers(min_value=2, max_value=4),
    gap_min=st.floats(min_value=0.75, max_value=2.0),
)
@settings(max_examples=12, deadline=None)
def test_multiwrap_exact_noncrossing_invariant(seed: int, n_wraps: int, gap_min: float) -> None:
    """For any noisy multi-wrap CT strip, y_verso[k+1] >= y_recto[k] + gap_min everywhere."""
    rng = np.random.default_rng(seed)
    n_z, n_u, n_y = 4, 14, 56
    vol = np.full((n_z, n_u, n_y), 30.0, dtype=np.float64)
    for k in range(n_wraps):
        c = 8 + k * 12
        vol[:, :, c - 2 : c + 3] = 175.0
    vol += rng.normal(0.0, 12.0, size=vol.shape)
    ct = torch.from_numpy(np.clip(vol, 0.0, 255.0).astype(np.uint8))
    cfg = BilayerHmmConfig(
        n_h_states=5,
        gap_min_vox=gap_min,
        n_mp_rounds=2,
        n_multiwrap_sweeps=2,
    )
    res = solve_multiwrap_noncrossing_bilayer_hmm(ct, cfg, voxel_um=35.0, n_wraps=n_wraps)
    assert len(res.wraps) == n_wraps
    assert res.crossing_count == 0
    for k in range(n_wraps - 1):
        gap = res.wraps[k + 1].y_verso_zu - res.wraps[k].y_recto_zu
        assert float(np.min(gap)) >= gap_min - 1e-3


@given(
    seed=st.integers(min_value=1, max_value=5000),
    true_shift=st.integers(min_value=-2, max_value=2),
)
@settings(max_examples=15, deadline=None)
def test_l0_micro_focal_hmm_bounded_and_tracks_recto_boundary(seed: int, true_shift: int) -> None:
    """Pure-CT L0 micro-focal HMM stays within +-2.5 vox and snaps onto shifted recto skin."""
    rng = np.random.default_rng(seed)
    n_z, n_u, n_d = 5, 16, 13
    mid = n_d // 2
    d_grid = np.arange(n_d, dtype=np.float64)[None, None, :]
    edge = float(mid + true_shift)
    prof = 35.0 + 140.0 * 0.5 * (1.0 - np.tanh((d_grid - edge) / 0.55))
    vol = np.broadcast_to(prof, (n_z, n_u, n_d)) + rng.normal(0.0, 4.0, size=(n_z, n_u, n_d))
    shell = torch.from_numpy(np.clip(vol, 0.0, 255.0).astype(np.uint8))
    tau = solve_l0_micro_focal_hmm(shell, FocalSnapConfig())
    assert tau.shape == (n_z, n_u)
    assert float(np.max(np.abs(tau))) <= 2.5
    assert abs(float(np.mean(tau)) - float(true_shift)) < 0.85


def test_thickness_prior_rejects_double_sheet_merge_and_beats_centerline_dp() -> None:
    """Single-sheet thickness prior rejects >= 320 um sheet merging and beats naive 1D DP."""
    case = make_double_sheet_merge_trap_strip(np.random.default_rng(20261130))
    ct_t = torch.from_numpy(case.ct_zuy)
    cfg = BilayerHmmConfig(
        h_min_um=50.0,
        h_max_um=210.0,
        n_h_states=11,
        nominal_thick_lo_um=135.0,
        nominal_thick_hi_um=235.0,
        merge_barrier_um=290.0,
        hard_double_thick_um=320.0,
        gap_min_vox=1.0,
        n_mp_rounds=3,
        n_multiwrap_sweeps=3,
    )
    mw = solve_multiwrap_noncrossing_bilayer_hmm(ct_t, cfg, voxel_um=case.voxel_um, n_wraps=2)
    assert mw.crossing_count == 0
    for k, w in enumerate(mw.wraps):
        full_thick_um: Float64Array = 2.0 * w.h_um_zu
        assert float(np.percentile(full_thick_um, 95.0)) < 290.0
        gt_k: Float64Array = case.y_recto_gt_kzu[k]
        assert float(np.mean(np.abs(w.y_recto_zu - gt_k))) < 1.25

    naive_y: Float64Array = solve_naive_single_centerline_dp(ct_t)
    gt0: Float64Array = case.y_recto_gt_kzu[0]
    gt1: Float64Array = case.y_recto_gt_kzu[1]
    naive_err = min(float(np.mean(np.abs(naive_y - gt0))), float(np.mean(np.abs(naive_y - gt1))))
    jb_err = max(
        float(np.mean(np.abs(mw.wraps[0].y_recto_zu - gt0))),
        float(np.mean(np.abs(mw.wraps[1].y_recto_zu - gt1))),
    )
    assert jb_err < 0.35 * naive_err


def _mesh_recto_radial_error_l0(
    mesh: TifxyzMesh,
    cy: float,
    cx: float,
    thetas_gt: Float64Array,
    r_recto_gt_zu: Float64Array,
) -> float:
    mx = mesh.x.astype(np.float64)
    my = mesh.y.astype(np.float64)
    mz = mesh.z.astype(np.float64)
    rr = np.hypot(my - cy, mx - cx)
    th = np.arctan2(my - cy, mx - cx)
    errs: list[float] = []
    n_z_gt = r_recto_gt_zu.shape[0]
    for ri in range(mx.shape[0]):
        zi = min(n_z_gt - 1, max(0, int(round(float(np.median(mz[ri]))))))
        in_sec = (th[ri] >= float(thetas_gt[0])) & (th[ri] <= float(thetas_gt[-1]))
        if not bool(np.any(in_sec)):
            continue
        th_sel: Float64Array = np.asarray(th[ri, in_sec], dtype=np.float64)
        rr_sel: Float64Array = np.asarray(rr[ri, in_sec], dtype=np.float64)
        gt_row: Float64Array = np.asarray(r_recto_gt_zu[zi], dtype=np.float64)
        r_gt: Float64Array = np.asarray(np.interp(th_sel, thetas_gt, gt_row), dtype=np.float64)
        errs.append(float(np.mean(np.abs(rr_sel - r_gt))))
    return float(np.mean(errs))


def test_coarse_to_fine_l2_l1_l0_focal_recovery() -> None:
    """Synthetic creased multi-wrap stack with delamination bubble: L2 -> L1 -> L0 error drops."""
    pyr = make_creased_multiscale_pyramid(
        np.random.default_rng(77), n_z_l0=64, xy_l0=288, n_wraps=3
    )
    ct1_s = InMemoryVolumeSampler(pyr.ct1_zyx)
    ct0_s = InMemoryVolumeSampler(pyr.ct0_zyx)
    cfg = MultiscaleConfig(
        l2_z_stride=1,
        l2_radial_half_vox=14,
        l2_theta_step_vox=1.0,
        l1_ribbon_half_vox=12,
        l1_u_step_l0_vox=4.0,
        l1_z_step_l0_vox=8.0,
        l0_grid_step_vox=4.0,
        bilayer_l2=BilayerHmmConfig(
            h_min_um=55.0,
            h_max_um=155.0,
            n_h_states=7,
            gap_min_vox=0.75,
            n_mp_rounds=3,
            n_multiwrap_sweeps=2,
        ),
        bilayer_l1=BilayerHmmConfig(
            h_min_um=55.0,
            h_max_um=155.0,
            n_h_states=9,
            gap_min_vox=1.0,
            n_mp_rounds=3,
            n_multiwrap_sweeps=2,
        ),
    )
    z_l2 = np.arange(pyr.ct2_zyx.shape[0], dtype=np.float64)
    _, wraps, _, crossings = run_multiscale_joint_bilayer_unroll(
        scroll_id=ScrollId("SYNTH_PYR"),
        ct2_zyx=pyr.ct2_zyx,
        z_l2_indices=z_l2,
        bbox_y0x0_l2=(0, 0),
        ct1_sampler=ct1_s,
        ct0_sampler=ct0_s,
        voxel_um_levels=pyr.voxel_um_levels,
        anchor_theta_deg=0.0,
        anchor_r_frac=0.64,
        sector_half_deg=42.0,
        n_wraps=3,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert crossings == 0
    assert len(wraps) == 3
    cy, cx = pyr.center_yx_l0
    err_l2 = float(
        np.mean(
            [
                _mesh_recto_radial_error_l0(
                    w.mesh_l2, cy, cx, pyr.thetas_rad, pyr.r_recto_gt_kzu_l0[k]
                )
                for k, w in enumerate(wraps)
            ]
        )
    )
    err_l0 = float(
        np.mean(
            [
                _mesh_recto_radial_error_l0(
                    w.mesh_l0, cy, cx, pyr.thetas_rad, pyr.r_recto_gt_kzu_l0[k]
                )
                for k, w in enumerate(wraps)
            ]
        )
    )
    for w in wraps:
        assert w.audit.flipped_face_count == 0
    assert err_l0 <= err_l2 and err_l0 < 2.5


def test_emission_energy_and_tifxyz_roundtrip(tmp_path: Path) -> None:
    """Emission energy favors single-sheet thickness and .tifxyz meshes round-trip cleanly."""
    case = make_double_sheet_merge_trap_strip(np.random.default_rng(42))
    cfg = BilayerHmmConfig(h_min_um=60.0, h_max_um=200.0, n_h_states=8)
    e, hg = compute_bilayer_emission_energy(torch.from_numpy(case.ct_zuy), cfg, case.voxel_um)
    i_single = int(np.argmin(np.abs(hg * case.voxel_um - 90.0)))
    i_double = int(np.argmin(np.abs(hg * case.voxel_um - 190.0)))
    assert float(e[:, :, :, i_single].amin()) < float(e[:, :, :, i_double].amin())

    uu, vv = np.mgrid[0:6, 0:6].astype(np.float32)
    m = TifxyzMesh(
        vv * 4.0 + 10.0,
        np.full((6, 6), 20.0, dtype=np.float32),
        uu * 4.0 + 10.0,
        (0.25, 0.25),
        (10.0, 20.0, 10.0),
        (30.0, 20.0, 30.0),
        "test_m",
        8.64,
    )
    p = save_tifxyz_to_dir(m, tmp_path / "m.tifxyz")
    m2 = load_tifxyz_from_dir(p, 8.64)
    jm = compute_mesh_jacobian_metrics(m2)
    assert jm.flipped_face_count == 0 and m2.mesh_uuid == "test_m"


def test_cli_demo_smoke(tmp_path: Path) -> None:
    """CLI offline demo emits .tifxyz meshes, JSON summary, and diagnostic PNG."""
    out_dir = tmp_path / "demo"
    assert (
        cli_main(["demo", "--nz", "32", "--xy", "192", "--wraps", "2", "--out-dir", str(out_dir)])
        == 0
    )
    summ = json.loads((out_dir / "demo_summary.json").read_text(encoding="utf-8"))
    assert summ["interwrap_crossings"] == 0
    assert (out_dir / "synthetic_multiwrap_unroll.png").exists()
