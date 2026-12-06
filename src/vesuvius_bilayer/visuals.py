"""Pure-NumPy high-resolution PNG renderers for ortho CT proofs, focal maps, and 1:1 ink plates.

File map:
- Colormaps, 5x7 bitmap font, and zlib PNG encoder (zero matplotlib dependency).
- Smoke-test L2 cross-section overview strip renderer.
- Dual-axis 10/10 (u, v) ortho CT verification strip across creases.
- Focal-thickness h(u, z) & tau_L0(u, z) heatmap plate and 1:1 ink inspection plates.
"""

from __future__ import annotations

import struct
import zlib
from typing import Final

import numpy as np

from vesuvius_bilayer.s3_tifxyz import TifxyzMesh, VolumeSampler
from vesuvius_bilayer.types import Float64Array, UInt8Array

# === Colormaps, bitmap font & zlib PNG encoder ===

_PNG_SIG: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_INFERNO_STOPS: Final[tuple[tuple[float, int, int, int], ...]] = (
    (0.00, 0, 0, 4),
    (0.18, 40, 11, 84),
    (0.36, 101, 21, 110),
    (0.54, 159, 42, 99),
    (0.72, 212, 72, 66),
    (0.88, 245, 125, 21),
    (1.00, 252, 255, 164),
)
_VIRIDIS_STOPS: Final[tuple[tuple[float, int, int, int], ...]] = (
    (0.00, 68, 1, 84),
    (0.25, 59, 82, 139),
    (0.50, 33, 145, 140),
    (0.75, 94, 201, 98),
    (1.00, 253, 231, 37),
)

_FONT_5X7: Final[dict[str, tuple[str, ...]]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10000", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "/": ("00001", "00010", "00100", "00100", "01000", "10000", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _build_lut(stops: tuple[tuple[float, int, int, int], ...]) -> UInt8Array:
    xs = np.array([s[0] for s in stops], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    lut = np.empty((256, 3), dtype=np.uint8)
    for ch in range(3):
        ys = np.array([s[ch + 1] for s in stops], dtype=np.float64)
        lut[:, ch] = np.clip(np.rint(np.interp(grid, xs, ys)), 0.0, 255.0).astype(np.uint8)
    return lut


_INFERNO_LUT: Final[UInt8Array] = _build_lut(_INFERNO_STOPS)
_VIRIDIS_LUT: Final[UInt8Array] = _build_lut(_VIRIDIS_STOPS)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png_rgb(rgb: UInt8Array) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB array to valid zlib PNG bytes.

    Examples:
        >>> encode_png_rgb(np.zeros((8, 8, 3), dtype=np.uint8))[:8]
        b'\\x89PNG\\r\\n\\x1a\\n'
    """
    h, w, _ = rgb.shape
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))
    comp = zlib.compress(raw, level=6)
    return (
        _PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", comp) + _png_chunk(b"IEND", b"")
    )


def draw_text_rgb(
    canvas: UInt8Array,
    text: str,
    x0: int,
    y0: int,
    color: tuple[int, int, int] = (255, 255, 255),
    scale: int = 2,
) -> None:
    """Draw 5x7 ASCII bitmap text in-place on an ``(H, W, 3)`` RGB image."""
    h, w, _ = canvas.shape
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row_s in enumerate(glyph):
            for rx, bit in enumerate(row_s):
                if bit != "1":
                    continue
                py0, px0 = y0 + ry * scale, cx + rx * scale
                py1, px1 = min(h, py0 + scale), min(w, px0 + scale)
                if py0 >= 0 and px0 >= 0 and py0 < py1 and px0 < px1:
                    canvas[py0:py1, px0:px1] = color
        cx += 6 * scale


def apply_gray_rgb(arr: UInt8Array | Float64Array) -> UInt8Array:
    """Contrast-normalize raw CT (2%-98% on non-zero support) into RGB grayscale."""
    a = arr.astype(np.float64, copy=False)
    nz = a[a > 0.5]
    lo = float(np.percentile(nz, 2.0)) if nz.size > 64 else float(np.percentile(a, 2.0))
    hi = float(np.percentile(nz, 98.0)) if nz.size > 64 else float(np.percentile(a, 98.0))
    if hi <= lo + 1e-6:
        lo, hi = float(np.min(a)), float(np.max(a) + 1e-6)
    u = np.clip((a - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.stack((u, u, u), axis=-1)


def apply_lut_rgb(
    arr: Float64Array, vmin: float, vmax: float, use_viridis: bool = False
) -> UInt8Array:
    """Map scalar values ``[vmin, vmax]`` through Inferno or Viridis LUT."""
    lut = _VIRIDIS_LUT if use_viridis else _INFERNO_LUT
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return lut[np.clip(np.rint(norm * 255.0).astype(np.int64), 0, 255)]


def resize_nn_rgb(img: UInt8Array, out_h: int, out_w: int) -> UInt8Array:
    """Nearest-neighbor RGB resize preserving exact aspect ratio when caller supplies dims."""
    ys = np.linspace(0.0, float(img.shape[0] - 1), max(1, out_h)).astype(np.int64)
    xs = np.linspace(0.0, float(img.shape[1] - 1), max(1, out_w)).astype(np.int64)
    return img[np.ix_(ys, xs)]


def fit_letterbox_rgb(img: UInt8Array, ph: int, pw: int, bg: int = 12) -> UInt8Array:
    """Fit ``img`` into ``(ph, pw)`` with uniform 1:1 scale and dark letterboxing."""
    ih, iw = int(img.shape[0]), int(img.shape[1])
    sc = min(float(ph) / max(float(ih), 1.0), float(pw) / max(float(iw), 1.0))
    nh, nw = max(1, min(ph, int(round(ih * sc)))), max(1, min(pw, int(round(iw * sc))))
    oy, ox = (ph - nh) // 2, (pw - nw) // 2
    box = np.full((ph, pw, 3), bg, dtype=np.uint8)
    box[oy : oy + nh, ox : ox + nw] = resize_nn_rgb(img, nh, nw)
    return box


def _join_horiz(panels: list[UInt8Array], sep_val: int = 200) -> UInt8Array:
    h = int(panels[0].shape[0])
    sep = np.full((h, 4, 3), sep_val, dtype=np.uint8)
    parts: list[UInt8Array] = []
    for idx, p in enumerate(panels):
        if idx > 0:
            parts.append(sep)
        parts.append(p)
    return np.concatenate(parts, axis=1)


# === Dual-axis 10/10 (u, v) ortho CT verification strip ===


def _paint_polyline(
    rgb: UInt8Array,
    ys: Float64Array,
    xs: Float64Array,
    y0: int,
    x0: int,
    color: tuple[int, int, int],
) -> None:
    h, w, _ = rgb.shape
    py = np.rint(ys).astype(np.int64) - y0
    px = np.rint(xs).astype(np.int64) - x0
    for yy, xx in zip(py.tolist(), px.tolist(), strict=True):
        if 1 <= yy < h - 1 and 1 <= xx < w - 1:
            rgb[yy - 1 : yy + 2, xx - 1 : xx + 2] = color


def _render_u_ortho_panel(
    mesh: TifxyzMesh,
    ct0: VolumeSampler,
    ri: int,
    cols: np.ndarray,
    si: int,
    crop_sz: int,
    lasagna_mesh: TifxyzMesh | None,
) -> UInt8Array:
    half = crop_sz // 2
    mj = int(cols[cols.size // 2])
    zi = int(round(float(mesh.z[ri, mj])))
    cy, cx = int(round(float(mesh.y[ri, mj]))), int(round(float(mesh.x[ri, mj])))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    box = ct0.extract_box((zi, y0, x0), (1, crop_sz, crop_sz), max_workers=8)[0]
    rgb = apply_gray_rgb(box)
    if lasagna_mesh is not None:
        l_z = np.abs(lasagna_mesh.z[:, 0] - float(zi))
        lr = int(np.argmin(l_z))
        if float(l_z[lr]) < 32.0:
            _paint_polyline(
                rgb,
                lasagna_mesh.y[lr].astype(np.float64),
                lasagna_mesh.x[lr].astype(np.float64),
                y0,
                x0,
                (255, 80, 180),
            )
    _paint_polyline(
        rgb,
        mesh.y[ri, cols].astype(np.float64),
        mesh.x[ri, cols].astype(np.float64),
        y0,
        x0,
        (30, 255, 255),
    )
    draw_text_rgb(rgb, f"U{si} Z={zi}", 6, 6, (255, 240, 120), scale=2)
    return rgb


def _render_v_ortho_panel(
    mesh: TifxyzMesh,
    ct0: VolumeSampler,
    cj: int,
    rows: np.ndarray,
    si: int,
    crop_sz: int,
) -> UInt8Array:
    half = crop_sz // 2
    mi = int(rows[rows.size // 2])
    cz = int(round(float(mesh.z[mi, cj])))
    cy, cx = int(round(float(mesh.y[mi, cj]))), int(round(float(mesh.x[mi, cj])))
    z0 = max(0, cz - half)
    x_col = mesh.x[rows, cj].astype(np.float64)
    y_col = mesh.y[rows, cj].astype(np.float64)
    z_col = mesh.z[rows, cj].astype(np.float64)
    # Pick the plane PERPENDICULAR to the sheet's horizontal tangent (dx_v, dy_v)!
    c_lo, c_hi = max(0, cj - 2), min(mesh.x.shape[1] - 1, cj + 2)
    dx_tan = abs(float(mesh.x[mi, c_hi]) - float(mesh.x[mi, c_lo]))
    dy_tan = abs(float(mesh.y[mi, c_hi]) - float(mesh.y[mi, c_lo]))
    if dy_tan >= dx_tan:
        h0 = max(0, cx - half)
        box = ct0.extract_box((z0, cy, h0), (crop_sz, 1, crop_sz), max_workers=8)[:, 0, :]
        h_vals, lbl = x_col, f"V{si} Y={cy}"
    else:
        h0 = max(0, cy - half)
        box = ct0.extract_box((z0, h0, cx), (crop_sz, crop_sz, 1), max_workers=8)[:, :, 0]
        h_vals, lbl = y_col, f"V{si} X={cx}"
    rgb = apply_gray_rgb(box)
    _paint_polyline(rgb, z_col, h_vals, z0, h0, (50, 255, 110))
    draw_text_rgb(rgb, lbl, 6, 6, (120, 255, 220), scale=2)
    return rgb


def render_dual_axis_ortho_proof_png(
    title: str,
    mesh: TifxyzMesh,
    ct0: VolumeSampler,
    *,
    crop_sz: int = 320,
    lasagna_mesh: TifxyzMesh | None = None,
) -> bytes:
    """Render 10-station dual-axis (5 axial U + 5 vertical V) ortho CT proof PNG."""
    valid = (mesh.x > 0.0) & (mesh.y > 0.0) & (mesh.z > 0.0) & np.isfinite(mesh.x)
    v_rows = np.where(np.sum(valid, axis=1) >= 4)[0]
    v_cols = np.where(np.sum(valid, axis=0) >= 4)[0]
    fracs = (0.08, 0.29, 0.50, 0.71, 0.92)

    u_panels: list[UInt8Array] = []
    for si, fr in enumerate(fracs, start=1):
        ri = int(v_rows[min(v_rows.size - 1, max(0, int(round(fr * float(v_rows.size - 1)))))])
        u_panels.append(
            _render_u_ortho_panel(mesh, ct0, ri, np.where(valid[ri])[0], si, crop_sz, lasagna_mesh)
        )
    v_panels: list[UInt8Array] = []
    for si, fr in enumerate(fracs, start=1):
        cj = int(v_cols[min(v_cols.size - 1, max(0, int(round(fr * float(v_cols.size - 1)))))])
        v_panels.append(
            _render_v_ortho_panel(mesh, ct0, cj, np.where(valid[:, cj])[0], si, crop_sz)
        )

    u_strip = _join_horiz(u_panels)
    v_strip = _join_horiz(v_panels)
    pad, hdr_h, lbl_h = 8, 36, 22
    w_tot = max(int(u_strip.shape[1]), int(v_strip.shape[1])) + 2 * pad
    h_tot = hdr_h + pad + 2 * (lbl_h + crop_sz + pad)
    out = np.full((h_tot, w_tot, 3), 16, dtype=np.uint8)
    draw_text_rgb(out, title, 10, 10, (255, 245, 160), scale=2)
    y1 = hdr_h + pad
    u_hdr = "U-AXIS 5 STATIONS (CYAN=JOINT BILAYER, MAGENTA=LASAGNA)"
    draw_text_rgb(out, u_hdr, pad, y1, (120, 255, 255), scale=2)
    out[y1 + lbl_h : y1 + lbl_h + crop_sz, pad : pad + u_strip.shape[1]] = u_strip
    y2 = y1 + lbl_h + crop_sz + pad
    v_hdr = "V-AXIS 5 STATIONS (GREEN=JOINT BILAYER ACROSS FULL 2.5 CM Z)"
    draw_text_rgb(out, v_hdr, pad, y2, (120, 255, 160), scale=2)
    out[y2 + lbl_h : y2 + lbl_h + crop_sz, pad : pad + v_strip.shape[1]] = v_strip
    return encode_png_rgb(out)


# === Focal-thickness heatmap, L2 cross-section overview & 1:1 ink plates ===


def render_focal_and_multiwrap_plate_png(
    title: str,
    ct2_mid_yx: UInt8Array,
    wrap_curves_yx_l2: list[tuple[Float64Array, Float64Array]],
    lasagna_curve_yx_l2: tuple[Float64Array, Float64Array] | None,
    h_um_zu: Float64Array,
    tau_l0_zu: Float64Array,
) -> bytes:
    """Render 3-panel geometry plate: L2 multi-wrap overlay + h(u,z) map + tau_L0(u,z) map."""
    ph, pw = 480, 480
    base = apply_gray_rgb(ct2_mid_yx)
    colors = [(30, 255, 255), (80, 255, 120), (255, 230, 60), (255, 150, 50), (160, 160, 255)]
    h2, w2 = ct2_mid_yx.shape
    for idx, (cy, cx) in enumerate(wrap_curves_yx_l2):
        col = colors[idx % len(colors)]
        for yy, xx in zip(
            np.rint(cy).astype(np.int64).tolist(),
            np.rint(cx).astype(np.int64).tolist(),
            strict=True,
        ):
            if 1 <= yy < h2 - 1 and 1 <= xx < w2 - 1:
                base[yy - 1 : yy + 2, xx - 1 : xx + 2] = col
    if lasagna_curve_yx_l2 is not None:
        ly, lx = lasagna_curve_yx_l2
        for yy, xx in zip(
            np.rint(ly).astype(np.int64).tolist(),
            np.rint(lx).astype(np.int64).tolist(),
            strict=True,
        ):
            if 1 <= yy < h2 - 1 and 1 <= xx < w2 - 1:
                base[yy - 1 : yy + 2, xx - 1 : xx + 2] = (255, 40, 190)

    p1 = fit_letterbox_rgb(base, ph, pw)
    p2 = fit_letterbox_rgb(apply_lut_rgb(2.0 * h_um_zu, 90.0, 300.0, use_viridis=True), ph, pw)
    p3 = fit_letterbox_rgb(apply_lut_rgb(tau_l0_zu, -2.5, 2.5, use_viridis=False), ph, pw)
    strip = _join_horiz([p1, p2, p3])
    pad, hdr_h, lbl_h = 8, 36, 22
    out = np.full(
        (hdr_h + lbl_h + ph + 2 * pad, int(strip.shape[1]) + 2 * pad, 3), 16, dtype=np.uint8
    )
    draw_text_rgb(out, title, 10, 10, (255, 245, 160), scale=2)
    draw_text_rgb(
        out, "L2 MULTI-WRAP OVERLAY (MAGENTA=LASAGNA)", pad, hdr_h + 2, (120, 255, 255), scale=2
    )
    draw_text_rgb(
        out, "2H THICKNESS MAP 90-300 UM", pad + pw + 4, hdr_h + 2, (120, 255, 160), scale=2
    )
    draw_text_rgb(
        out,
        "L0 MICRO-FOCAL SNAP TAU (-2.5..+2.5V)",
        pad + 2 * (pw + 4),
        hdr_h + 2,
        (255, 180, 120),
        scale=2,
    )
    out[hdr_h + lbl_h : hdr_h + lbl_h + ph, pad : pad + strip.shape[1]] = strip
    return encode_png_rgb(out)


def render_ink_4cm2_and_1to1_plate_png(
    title: str,
    ct_recto_hw: UInt8Array,
    hec_on: Float64Array,
    hec_off: Float64Array,
    ink9_on: Float64Array,
    box_yx_hw: tuple[int, int, int, int],
) -> tuple[bytes, bytes]:
    """Render both a 6-panel 4.00 cm^2 overview plate and a true 1:1 native zoom plate."""
    y0, x0, bh, bw = box_yx_hw
    ct_b = ct_recto_hw[y0 : y0 + bh, x0 : x0 + bw]
    ho_b = hec_on[y0 : y0 + bh, x0 : x0 + bw]
    hf_b = hec_off[y0 : y0 + bh, x0 : x0 + bw]
    i9_b = ink9_on[y0 : y0 + bh, x0 : x0 + bw]

    # Blend CT + Hecate overlay for direct fiber-vs-ink alignment inspection.
    ct_rgb = apply_gray_rgb(ct_b)
    alpha = np.clip((ho_b - 0.20) / 0.70, 0.0, 0.75)[:, :, None]
    tint = np.array([255.0, 145.0, 20.0], dtype=np.float64)[None, None, :]
    overlay = np.clip(
        np.rint(ct_rgb.astype(np.float64) * (1.0 - alpha) + tint * alpha), 0, 255
    ).astype(np.uint8)

    ps = 440
    row1 = _join_horiz(
        [
            fit_letterbox_rgb(ct_rgb, ps, ps),
            fit_letterbox_rgb(apply_lut_rgb(ho_b, 0.0, 1.0), ps, ps),
            fit_letterbox_rgb(apply_lut_rgb(hf_b, 0.0, 1.0), ps, ps),
        ]
    )
    row2 = _join_horiz(
        [
            fit_letterbox_rgb(apply_lut_rgb(i9_b, 0.0, 1.0), ps, ps),
            fit_letterbox_rgb(overlay, ps, ps),
            fit_letterbox_rgb(apply_lut_rgb(0.5 * (ho_b + i9_b), 0.0, 1.0), ps, ps),
        ]
    )
    pad, hdr_h, lbl_h = 8, 36, 20
    w_tot = int(row1.shape[1]) + 2 * pad
    h_tot = hdr_h + 2 * (lbl_h + ps + pad) + pad
    plate = np.full((h_tot, w_tot, 3), 16, dtype=np.uint8)
    draw_text_rgb(plate, title, 10, 10, (255, 245, 160), scale=2)
    draw_text_rgb(plate, "1 RAW L0 RECTO CT", pad, hdr_h, (220, 220, 220), scale=2)
    draw_text_rgb(plate, "2 HECATE ON-SHEET", pad + ps + 4, hdr_h, (255, 180, 100), scale=2)
    draw_text_rgb(
        plate,
        "3 HECATE +-12.5V OFF-SHEET NULL",
        pad + 2 * (ps + 4),
        hdr_h,
        (140, 200, 255),
        scale=2,
    )
    plate[hdr_h + lbl_h : hdr_h + lbl_h + ps, pad : pad + row1.shape[1]] = row1
    y2 = hdr_h + lbl_h + ps + pad
    draw_text_rgb(plate, "4 INK_9UM ON-SHEET", pad, y2, (255, 180, 100), scale=2)
    draw_text_rgb(plate, "5 CT + HECATE OVERLAY", pad + ps + 4, y2, (255, 220, 120), scale=2)
    draw_text_rgb(
        plate, "6 HECATE + INK_9UM MEAN", pad + 2 * (ps + 4), y2, (160, 255, 160), scale=2
    )
    plate[y2 + lbl_h : y2 + lbl_h + ps, pad : pad + row2.shape[1]] = row2

    # True 1:1 native pixel zoom (512x512) centered on the peak Hecate+ink_9um hotspot!
    z_sz = min(512, bh, bw)
    comp_b = 0.5 * (ho_b + i9_b)
    py_pk, px_pk = np.unravel_index(int(np.argmax(comp_b)), comp_b.shape)
    zy0 = min(max(0, int(py_pk) - z_sz // 2), max(0, bh - z_sz))
    zx0 = min(max(0, int(px_pk) - z_sz // 2), max(0, bw - z_sz))
    z_ct = apply_gray_rgb(ct_b[zy0 : zy0 + z_sz, zx0 : zx0 + z_sz])
    z_ho = apply_lut_rgb(ho_b[zy0 : zy0 + z_sz, zx0 : zx0 + z_sz], 0.0, 1.0)
    z_i9 = apply_lut_rgb(i9_b[zy0 : zy0 + z_sz, zx0 : zx0 + z_sz], 0.0, 1.0)
    z_strip = _join_horiz([z_ct, z_ho, z_i9])
    z_out = np.full(
        (hdr_h + lbl_h + z_sz + 2 * pad, int(z_strip.shape[1]) + 2 * pad, 3), 16, dtype=np.uint8
    )
    draw_text_rgb(
        z_out, f"1:1 NATIVE ZOOM ({z_sz}X{z_sz} PX) - {title}", 10, 10, (255, 245, 160), scale=2
    )
    draw_text_rgb(z_out, "RAW L0 CT (1:1)", pad, hdr_h, (220, 220, 220), scale=2)
    draw_text_rgb(z_out, "HECATE ON (1:1)", pad + z_sz + 4, hdr_h, (255, 180, 100), scale=2)
    draw_text_rgb(z_out, "INK_9UM ON (1:1)", pad + 2 * (z_sz + 4), hdr_h, (160, 255, 160), scale=2)
    z_out[hdr_h + lbl_h : hdr_h + lbl_h + z_sz, pad : pad + z_strip.shape[1]] = z_strip
    return encode_png_rgb(plate), encode_png_rgb(z_out)
