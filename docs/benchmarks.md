# Benchmarks and Honest Limitations

## 1. Offline synthetic 3-wrap benchmark (MIT)

Run:

```bash
vesuvius-bilayer-unroll demo --seed 77 --nz 64 --xy 288 --wraps 3 --out-dir outputs/demo
```

![Synthetic multi-wrap pure-CT unroll](images/synthetic_multiwrap_unroll.png)

*Left: axial L2 cross-section with all three non-crossing bilayer trajectories overlaid. Right: L2 -> L1 -> L0 focal tightening across the center wrap.*

## 2. Real-CT benchmark on `PHerc1447` (CC-BY-NC 4.0)

Evaluated on a `25.0 mm` tall section (`Z_L0 = 8660..11550`, `8.640 um`) of public scroll `PHerc1447` (derived from Vesuvius Challenge Open Data under `CC-BY-NC 4.0`, see `DATA_NOTICE.md`):

- **Four simultaneous wraps (`w00` to `w03`):** valid areas `6.02 to 7.35 cm^2` each, `0` flipped faces, `0` collapsed faces, `0` inter-wrap crossings, `10/10` orthogonal stations passed, first-fundamental-form stretch `P05 = 0.844 to 0.853` and `P95 = 1.142 to 1.163`, median lamina tilt `12.7 to 14.1 deg`, `recto_grad_contrast = 9.79 to 10.60`, `fiber_sharpness = 130.2 to 134.3`.
- **Single-sheet raw `lasagna` tracer baseline on the same window:** valid area `9.16 cm^2`, `125` flipped faces, stretch `P05 = 0.781` and `P95 = 1.298`, `recto_grad_contrast = 2.85`, `fiber_sharpness = 102.7`. Note that raw single-sheet tracing over `lasagna` does not represent full community VC3D or ScrollFiesta pipelines.

![Real PHerc1447 multi-wrap focal panel](images/real_pherc1447_focal_and_multiwrap.png)

![Real PHerc1447 10-station orthogonal audit](images/real_pherc1447_ortho_10station.png)

*Honest visual note: in the U-axis stations (top row) and V1 to V3 (bottom left), the traced sheet stays cleanly locked to one papyrus layer; in V4 and V5 (bottom right), the green vertical trace cuts across tightly folded and delaminated layers near the high-curvature sector edge. This matches the steep-fold limitation documented below.*

## 3. Honest limitations

1. **Steep cones and tight hairpin folds break star-polar strips.** When a scroll cones steeply (`>= 10 to 15 deg` axial slope) or bends through a tight hairpin fold, the star-polar axis frame loses alignment and wraps break or drift. The solver works best on moderately curved, roughly cylindrical sectors.
2. **Limited real-scroll coverage so far.** Quantitative head-to-head real-CT metrics above cover one `25 mm` sector of `PHerc1447`. Broad multi-scroll validation (including touching-sheet regions such as `PHerc. 1667` and whole-scroll stitching) remains open work.
3. **Not integrated into VC3D UI.** Outputs open directly in VC3D as standard `.tifxyz` folders, but the unroller runs as a standalone Python CLI/SDK rather than an in-app VC3D plugin.
