"""Command-line interface for ``vesuvius-bilayer-unroll``.

Subcommands:
- ``demo``: Run an offline 3-wrap synthetic pyramid unroll on CPU, emit VC3D ``.tifxyz`` meshes,
  and render a multi-wrap + thickness + micro-focal diagnostic PNG.
- ``unroll-s3``: Stream a public Vesuvius S3 OME-Zarr scroll section (e.g. ``PHerc1447``) and
  extract non-crossing pure-CT ``.tifxyz`` wraps + diagnostic cross-section PNGs.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from vesuvius_bilayer.multiscale import MultiscaleWrapOutput, run_multiscale_joint_bilayer_unroll
from vesuvius_bilayer.s3_tifxyz import (
    InMemoryVolumeSampler,
    ParallelS3ZarrReader,
    save_tifxyz_to_dir,
)
from vesuvius_bilayer.synthetic import make_creased_multiscale_pyramid
from vesuvius_bilayer.types import (
    BilayerHmmConfig,
    Float64Array,
    MultiscaleConfig,
    ScrollId,
    ScrollName,
    get_scroll_spec,
)
from vesuvius_bilayer.visuals import (
    render_dual_axis_ortho_proof_png,
    render_focal_and_multiwrap_plate_png,
)


def _select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _extract_mid_wrap_curves_l2(
    wraps: Sequence[MultiscaleWrapOutput],
    bbox_y0x0_l2: tuple[int, int],
) -> list[tuple[Float64Array, Float64Array]]:
    y0, x0 = float(bbox_y0x0_l2[0]), float(bbox_y0x0_l2[1])
    curves: list[tuple[Float64Array, Float64Array]] = []
    for w in wraps:
        mid_r = w.mesh_l0.y.shape[0] // 2
        cy = (w.mesh_l0.y[mid_r].astype(np.float64) / 4.0) - y0
        cx = (w.mesh_l0.x[mid_r].astype(np.float64) / 4.0) - x0
        curves.append((cy, cx))
    return curves


def _audit_to_json(w: MultiscaleWrapOutput) -> dict[str, object]:
    row = asdict(w.audit)
    row["method"] = w.audit.method.value
    return row


def _cmd_demo(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    pyr = make_creased_multiscale_pyramid(
        np.random.default_rng(int(args.seed)),
        n_z_l0=int(args.nz),
        xy_l0=int(args.xy),
        n_wraps=int(args.wraps),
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
    ct1_s = InMemoryVolumeSampler(pyr.ct1_zyx)
    ct0_s = InMemoryVolumeSampler(pyr.ct0_zyx)
    frame, wraps, _, crossings = run_multiscale_joint_bilayer_unroll(
        scroll_id=ScrollId("SYNTH_DEMO"),
        ct2_zyx=pyr.ct2_zyx,
        z_l2_indices=z_l2,
        bbox_y0x0_l2=(0, 0),
        ct1_sampler=ct1_s,
        ct0_sampler=ct0_s,
        voxel_um_levels=pyr.voxel_um_levels,
        anchor_theta_deg=0.0,
        anchor_r_frac=0.64,
        sector_half_deg=42.0,
        n_wraps=int(args.wraps),
        cfg=cfg,
        device=_select_device(str(args.device)),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for w in wraps:
        save_tifxyz_to_dir(w.mesh_l0, out_dir / "meshes" / f"{w.wrap_id}.tifxyz")

    hero = wraps[len(wraps) // 2]
    mid_z2 = pyr.ct2_zyx.shape[0] // 2
    png_bytes = render_focal_and_multiwrap_plate_png(
        title=f"SYNTHETIC MULTI-WRAP BILAYER HMM ({len(wraps)} WRAPS, 0 CROSSINGS)",
        ct2_mid_yx=pyr.ct2_zyx[mid_z2],
        wrap_curves_yx_l2=_extract_mid_wrap_curves_l2(wraps, frame.bbox_y0x0_l2),
        lasagna_curve_yx_l2=None,
        h_um_zu=hero.h_um_l1_zu,
        tau_l0_zu=hero.tau_l0_vox_zu,
    )
    panel_path = out_dir / "synthetic_multiwrap_unroll.png"
    panel_path.write_bytes(png_bytes)
    summary = {
        "n_wraps": len(wraps),
        "interwrap_crossings": crossings,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "panel_png": str(panel_path),
        "wraps": [_audit_to_json(w) for w in wraps],
    }
    (out_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_unroll_s3(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    spec = get_scroll_spec(ScrollName(str(args.scroll)))
    z_min = spec.z_min_l0 if args.z_min is None else int(args.z_min)
    z_max = spec.z_max_l0 if args.z_max is None else int(args.z_max)
    n_wraps = spec.n_target_wraps if args.wraps is None else int(args.wraps)
    cfg = MultiscaleConfig(l2_z_stride=max(1, int(args.l2_z_stride)))

    r0 = ParallelS3ZarrReader(f"{spec.ct_zarr_prefix}/{spec.ct_level_keys[0]}")
    r1 = ParallelS3ZarrReader(f"{spec.ct_zarr_prefix}/{spec.ct_level_keys[1]}")
    r2 = ParallelS3ZarrReader(f"{spec.ct_zarr_prefix}/{spec.ct_level_keys[2]}")
    z2_lo = max(0, z_min // 4)
    z2_hi = min(r2.shape[0] - 1, z_max // 4)
    z_l2 = np.arange(z2_lo, z2_hi + 1, cfg.l2_z_stride, dtype=np.float64)
    sy2, sx2 = r2.shape[1], r2.shape[2]
    ct2_stack = np.stack(
        [
            r2.extract_box((int(zi), 0, 0), (1, sy2, sx2), max_workers=int(args.workers))[0]
            for zi in z_l2.tolist()
        ],
        axis=0,
    )
    frame, wraps, _, crossings = run_multiscale_joint_bilayer_unroll(
        scroll_id=spec.scroll_id,
        ct2_zyx=ct2_stack,
        z_l2_indices=z_l2,
        bbox_y0x0_l2=(0, 0),
        ct1_sampler=r1,
        ct0_sampler=r0,
        voxel_um_levels=spec.voxel_um_levels,
        anchor_theta_deg=spec.anchor_theta_deg,
        anchor_r_frac=spec.anchor_r_frac,
        sector_half_deg=spec.sector_half_deg,
        n_wraps=n_wraps,
        cfg=cfg,
        device=_select_device(str(args.device)),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for w in wraps:
        save_tifxyz_to_dir(w.mesh_l0, out_dir / "meshes" / f"{w.wrap_id}.tifxyz")

    hero = wraps[len(wraps) // 2]
    mid_z2 = ct2_stack.shape[0] // 2
    p1 = render_focal_and_multiwrap_plate_png(
        title=f"{spec.scroll_id} PURE-CT JOINT BILAYER ({len(wraps)} WRAPS)",
        ct2_mid_yx=ct2_stack[mid_z2],
        wrap_curves_yx_l2=_extract_mid_wrap_curves_l2(wraps, frame.bbox_y0x0_l2),
        lasagna_curve_yx_l2=None,
        h_um_zu=hero.h_um_l1_zu,
        tau_l0_zu=hero.tau_l0_vox_zu,
    )
    p2 = render_dual_axis_ortho_proof_png(
        title=f"{spec.scroll_id} 10-STATION DUAL-AXIS ORTHO PROOF",
        mesh=hero.mesh_l0,
        ct0=r0,
    )
    (out_dir / f"{spec.scroll_id}_focal_and_multiwrap.png").write_bytes(p1)
    (out_dir / f"{spec.scroll_id}_ortho_10station.png").write_bytes(p2)
    summary = {
        "scroll_id": str(spec.scroll_id),
        "z_range_l0": [z_min, z_max],
        "interwrap_crossings": crossings,
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "wraps": [_audit_to_json(w) for w in wraps],
    }
    (out_dir / f"{spec.scroll_id}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vesuvius-bilayer-unroll`` CLI argument parser."""
    p = argparse.ArgumentParser(
        prog="vesuvius-bilayer-unroll",
        description="Pure-CT multiscale Joint Bilayer HMM unroller emitting VC3D .tifxyz meshes.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run offline synthetic multi-wrap unroll demo on CPU.")
    p_demo.add_argument("--seed", type=int, default=77)
    p_demo.add_argument("--nz", type=int, default=64)
    p_demo.add_argument("--xy", type=int, default=288)
    p_demo.add_argument("--wraps", type=int, default=3)
    p_demo.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="cpu")
    p_demo.add_argument("--out-dir", type=str, default="outputs/demo")

    p_s3 = sub.add_parser("unroll-s3", help="Unroll a public Vesuvius S3 OME-Zarr scroll section.")
    p_s3.add_argument("--scroll", choices=[s.value for s in ScrollName], default="PHerc1447")
    p_s3.add_argument("--z-min", type=int, default=None)
    p_s3.add_argument("--z-max", type=int, default=None)
    p_s3.add_argument("--wraps", type=int, default=None)
    p_s3.add_argument("--l2-z-stride", type=int, default=10)
    p_s3.add_argument("--workers", type=int, default=8)
    p_s3.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    p_s3.add_argument("--out-dir", type=str, default="outputs/s3_unroll")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``vesuvius-bilayer-unroll``."""
    args = build_parser().parse_args(argv)
    match str(args.cmd):
        case "demo":
            return _cmd_demo(args)
        case "unroll-s3":
            return _cmd_unroll_s3(args)
        case other:
            raise ValueError(f"Unknown command: {other!r}")


if __name__ == "__main__":
    raise SystemExit(main())
