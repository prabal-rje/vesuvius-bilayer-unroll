# vesuvius-bilayer-unroll

[![MIT licensed][licence-badge]][licence-url]
[![Discord chat][discord-badge]][discord-url]

From the [Vesuvius Challenge](https://scrollprize.org) community, a pure-CT coarse-to-fine (`L2 -> L1 -> L0`) Joint Bilayer HMM unroller that extracts multiple non-crossing papyrus sheets directly from raw 3D CT volumes without pretrained surface-prediction models:

- Solves coupled sheet centerline `y_mid(u, z)` and half-thickness `h(u, z)` jointly from raw CT density and gradient cues (zero `lasagna` or ink inputs required)
- Enforces an exact multi-wrap non-crossing barrier (`y_verso[k+1] >= y_recto[k] + gap_min`) and a single-sheet physical thickness prior rejecting double-sheet merging
- Refines geometry coarse-to-fine from `L2` (~35 um) to `L1` (~17 um) to `L0` (~8.6 to 9.6 um) with a bounded micro-focal snap
- Streams chunks directly in RAM from public Vesuvius Challenge S3 OME-Zarr volumes without downloading full terabyte scans
- Outputs standard VC3D-compatible `.tifxyz` surface meshes audited with exact FP64 first-fundamental-form stretch, flip counts, and orthogonal cross-section panels

---

### Entrypoints

- `vesuvius-bilayer-unroll demo` ([docs/quickstart.md](docs/quickstart.md)): runs an offline 3-wrap synthetic pyramid unroll on CPU, exports `.tifxyz` meshes, and renders a multi-wrap diagnostic PNG.
- `vesuvius-bilayer-unroll unroll-s3` ([docs/quickstart.md](docs/quickstart.md)): streams a public Vesuvius Challenge S3 OME-Zarr scroll section (such as `PHerc1447` or `PHerc0139`), extracts non-crossing `.tifxyz` wraps, and saves orthogonal cross-section audits.

---

## Installation

Install with `uv` or `pip` (Python 3.11+):

```bash
git clone https://github.com/prabal-rje/vesuvius-bilayer-unroll.git
cd vesuvius-bilayer-unroll
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Run the test suite (doctests, unit tests, and Hypothesis property tests):

```bash
pytest
```

---

## Quickstart

### CLI

```bash
# 1. Offline 3-wrap synthetic demo on CPU
vesuvius-bilayer-unroll demo --seed 77 --nz 64 --xy 288 --wraps 3 --out-dir outputs/demo

# 2. Stream and unroll a 25 mm section of public PHerc1447 from Vesuvius S3
vesuvius-bilayer-unroll unroll-s3 --scroll PHerc1447 --wraps 4 --out-dir outputs/pherc1447
```

### Python SDK

```python
import numpy as np
import torch
from vesuvius_bilayer import (
    InMemoryVolumeSampler,
    MultiscaleConfig,
    ScrollId,
    make_creased_multiscale_pyramid,
    run_multiscale_joint_bilayer_unroll,
    save_tifxyz_to_dir,
)

pyr = make_creased_multiscale_pyramid(np.random.default_rng(77), n_z_l0=64, xy_l0=288, n_wraps=3)
_, wraps, _, crossings = run_multiscale_joint_bilayer_unroll(
    scroll_id=ScrollId("DEMO"),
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
    cfg=MultiscaleConfig(l2_z_stride=1, l2_radial_half_vox=14, l2_theta_step_vox=1.0),
    device=torch.device("cpu"),
)
```

See [docs/examples/bilayer_sdk_example.py](docs/examples/bilayer_sdk_example.py) for a complete script.

---

## Sample Results

### Offline synthetic 3-wrap pure-CT unroll (MIT)

![Synthetic multi-wrap unroll](docs/images/synthetic_multiwrap_unroll.png)

### Real-CT 4-wrap pure-CT unroll on `PHerc1447` (CC-BY-NC 4.0)

![Real PHerc1447 multi-wrap focal panel](docs/images/real_pherc1447_focal_and_multiwrap.png)

*Derived from public `PHerc1447` Vesuvius Challenge Open Data (`CC-BY-NC 4.0`, see [DATA_NOTICE.md](DATA_NOTICE.md)). Reproducible with `vesuvius-bilayer-unroll unroll-s3 --scroll PHerc1447`.*

---

## Honest Limitations

- **Breaks on steeply coned or tight hairpin regions.** The star-polar frame assumes moderately curved cylindrical sectors; steep cones (`>= 10 to 15 deg`) and tight hairpins still cause wrap drift or breaks.
- **Single real scroll quantitatively audited so far.** Current real-CT numbers come from one `25 mm` sector of `PHerc1447`; multi-scroll benchmarking (e.g., `PHerc. 1667` touching sheets) is still needed.
- **Standalone Python CLI/SDK.** Meshes load directly into VC3D as `.tifxyz` folders, but this is not a native VC3D plugin.

---

## Documentation

- [docs/quickstart.md](docs/quickstart.md): CLI commands, S3 streaming, and `.tifxyz` output layout
- [docs/architecture.md](docs/architecture.md): coupled bilayer HMM energy, thickness prior, and `L2 -> L1 -> L0` schedule
- [docs/benchmarks.md](docs/benchmarks.md): synthetic and `PHerc1447` metrics plus honest limits
- [docs/examples/bilayer_sdk_example.py](docs/examples/bilayer_sdk_example.py): runnable Python SDK example
- [DATA_NOTICE.md](DATA_NOTICE.md): data licensing and Vesuvius Challenge attribution

## Related Standalone Tools

- [vesuvius-ct-synth](https://github.com/prabal-rje/vesuvius-ct-synth): multi-scale procedural synchrotron micro-CT simulator (whole scrolls, multi-size cubes, unrolled surfaces, synthetic 3D ink, and OME-Zarr/VC3D exports).
- [vesuvius-slab-refocus](https://github.com/prabal-rje/vesuvius-slab-refocus): pure-CT surface slab refocusing via global Ishikawa min-cut and cubic B-spline polish.

---

## License

All source code, tests, documentation, and procedural synthetic images are released under the [MIT License](LICENSE). Derived real-scroll visualizations follow the Vesuvius Challenge `CC-BY-NC 4.0` Open Data license (see [DATA_NOTICE.md](DATA_NOTICE.md)).

[licence-badge]: https://img.shields.io/badge/license-MIT-blue
[licence-url]: LICENSE
[discord-badge]: https://img.shields.io/discord/1079907749569237093.svg?logo=discord&style=flat-square
[discord-url]: https://discord.com/invite/V4fJhvtaQn
