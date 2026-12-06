# Architecture

`vesuvius-bilayer-unroll` tracks rolled papyrus sheets directly from raw 3D CT density and gradient geometry. It requires no pretrained surface-prediction model (`lasagna`) and never reads ink probability maps.

## 1. Coupled bilayer HMM (`bilayer_hmm.py`)

A naive centerline tracer breaks when two adjacent wraps touch or when a single sheet delaminates internally. The bilayer HMM jointly solves for each sheet's centerline `y_mid(u, z)` and half-thickness `h(u, z)` via factored separable 1D min-sum message passing along `u` and `z`:

- **Bilayer emission energy:** combines outer-wall brightness, interior intensity support (robust to internal delamination bubbles), dual outward CT gradients `+g(y - h) - g(y + h)`, outside air-gap trough contrast, and an internal trough penalty against merging two sheets across an air seam.
- **Physical thickness prior:** strongly penalizes inferred full thicknesses `2h * cos(alpha)` above `295 to 320 um` to prevent double-sheet merging.
- **Exact multi-wrap non-crossing barrier:** sequential multi-wrap sweeps enforce `y_verso[k+1] >= y_recto[k] + gap_min` everywhere across `(u, z)`.

## 2. Coarse-to-fine `L2 -> L1 -> L0` unrolling (`multiscale.py`)

1. **L2 (~35 um):** estimates a smooth scroll axis `(cy(z), cx(z))` and outer envelope from CT alone, samples a star-polar radial strip, and solves all `K` non-crossing wraps simultaneously.
2. **L1 (~17 um):** resamples a localized `+-14` voxel normal ribbon around each L2 wrap and re-solves the coupled `(y_mid, h)` bilayer HMM to lock onto the true recto surface.
3. **L0 (~8.6 to 9.6 um):** applies a bounded `+-6` voxel pure-CT micro-focal HMM snap (`<= +-2.5` L0 voxels) and emits a VC3D `.tifxyz` quadmesh audited with exact FP64 first-fundamental-form stretch, flip count, and structure-tensor lamina tilt.
