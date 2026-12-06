# Contributing to vesuvius-bilayer-unroll

Thank you for contributing. This package is an MIT-licensed pure-CT multiscale Joint Bilayer HMM unroller for rolled Herculaneum papyrus scrolls.

## What makes a strong pull request

- Targets real Herculaneum scroll OME-Zarr volumes and outputs valid VC3D `.tifxyz` surface meshes.
- Includes quantitative geometry metrics (valid area, flipped face count, first-fundamental-form stretch, structure-tensor tilt) plus orthogonal cross-section images.
- Keeps dependencies permissive (MIT/BSD only) and commits zero raw `CC-BY-NC 4.0` CT volume arrays or embargoed scroll outputs.

## Development checks

```bash
ruff check src tests scripts docs/examples
pyright
pytest
```
