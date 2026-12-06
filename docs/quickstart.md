# Quickstart

This guide shows how to install `vesuvius-bilayer-unroll`, run the offline multi-wrap demo, and unroll a public Vesuvius S3 scroll section into VC3D `.tifxyz` meshes.

## 1. Install

Requires Python 3.11+ with `numpy`, `scipy`, and `torch`:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## 2. Offline synthetic multi-wrap demo (CPU)

```bash
vesuvius-bilayer-unroll demo --seed 77 --nz 64 --xy 288 --wraps 3 --out-dir outputs/demo
```

This runs the full `L2 -> L1 -> L0` pure-CT bilayer unroller on a 3-wrap creased synthetic scroll pyramid with an internal delamination bubble, exports VC3D `.tifxyz` meshes under `outputs/demo/meshes/`, and saves `outputs/demo/synthetic_multiwrap_unroll.png`.

## 3. Unroll a public Vesuvius S3 OME-Zarr section

Streams chunks directly in RAM from the public `vesuvius-challenge-open-data` S3 bucket (no full-volume download required; subject to Vesuvius `CC-BY-NC 4.0` data license):

```bash
vesuvius-bilayer-unroll unroll-s3 \
  --scroll PHerc1447 \
  --z-min 8660 --z-max 11550 \
  --wraps 4 \
  --device auto \
  --out-dir outputs/pherc1447
```

Outputs:

- `outputs/pherc1447/meshes/*.tifxyz`: VC3D-ready surface meshes (`x.tif`, `y.tif`, `z.tif`, `meta.json`).
- `outputs/pherc1447/PHerc1447_focal_and_multiwrap.png`: cross-section multi-wrap tracking plus `L2 -> L1 -> L0` focal tightening comparison.
- `outputs/pherc1447/PHerc1447_ortho_10station.png`: 10-station orthogonal cross-section audit checking zero sheet jumps.
- `outputs/pherc1447/PHerc1447_summary.json`: exact FP64 Jacobian stretch, valid area, flip counts, and tilt metrics.

## 4. Python SDK example

See [docs/examples/bilayer_sdk_example.py](examples/bilayer_sdk_example.py).
