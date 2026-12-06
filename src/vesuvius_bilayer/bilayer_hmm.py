"""Vectorized PyTorch GPU/CPU Joint Bilayer-Unroll + Focal-Length HMM ((y_mid, h)).

100% pure-CT geometry: consumes ONLY raw 3D CT density/gradient/bilayer geometry and NEVER
ink probability maps. Solves coupled centerline y_mid(u, z) and half-thickness h(u, z)
jointly across (u, z) via factored separable 1D min-sum message passing with:
- Delamination-bubble-robust outer-wall + interior intensity emission,
- Dual outward CT gradient peak (+g(y - h) - g(y + h)),
- Outside air-gap trough contrast + anti-double-sheet-merge interior trough barrier,
- Calibrated single-sheet thickness prior P_thick(2h) rejecting >= 320 um sheet merging,
- Exact multi-wrap non-crossing barrier y_verso^{(k+1)} >= y_recto^{(k)} + gap_min,
- Razor-thin L0 +-6-voxel pure-CT micro-focal snap tau_L0.

File map:
- Thickness grid & pure-CT bilayer emission energy (GPU/CPU vectorized).
- Factored 1D separable min-sum Viterbi / forward-backward along u and z.
- 2D (u, z) coupled single-wrap bilayer HMM solver & sub-voxel refinement.
- Exact non-crossing multi-wrap bilayer HMM solver & L0 micro-focal snap.
- Naive 1D single-centerline DP comparator for synthetic unit-test benchmarks.
"""

from __future__ import annotations

import time
from typing import Final

import numpy as np
import torch
import torch.nn.functional as f_nn

from vesuvius_bilayer.types import (
    BilayerDecodeResult,
    BilayerHmmConfig,
    Float64Array,
    FocalSnapConfig,
    MultiWrapDecodeResult,
)

# === Constants & thickness grid ===

_INF: Final[float] = 1e9
_EPS: Final[float] = 1e-6
_WALL_FRAC: Final[float] = 0.35


def build_h_grid_vox(cfg: BilayerHmmConfig, voxel_um: float) -> Float64Array:
    """Build discrete half-thickness grid ``h`` in level voxels from physical micrometer bounds.

    Examples:
        >>> cfg = BilayerHmmConfig(h_min_um=60.0, h_max_um=160.0, n_h_states=5)
        >>> [round(float(x), 2) for x in build_h_grid_vox(cfg, 20.0)]
        [3.0, 4.25, 5.5, 6.75, 8.0]
    """
    assert voxel_um > 0.0 and cfg.n_h_states >= 2
    lo = max(0.75, cfg.h_min_um / voxel_um)
    hi = max(lo + 0.5, cfg.h_max_um / voxel_um)
    return np.linspace(lo, hi, cfg.n_h_states, dtype=np.float64)


def _normalize_ct_profiles(ct_zuy: torch.Tensor) -> torch.Tensor:
    """Robustly normalize raw CT slab ``(Z, U, Y)`` to ``[0, 1]`` per column-neighborhood."""
    x = ct_zuy.float()
    # Smooth local baseline estimation across (Z, U) avoids contrast swings across scrolls.
    lo = torch.quantile(x.reshape(x.shape[0], -1), 0.08, dim=1).view(-1, 1, 1)
    hi = torch.quantile(x.reshape(x.shape[0], -1), 0.96, dim=1).view(-1, 1, 1)
    span = torch.clamp(hi - lo, min=8.0)
    return torch.clamp((x - lo) / span, 0.0, 1.25)


def _smooth_and_grad_y(norm_zuy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 1D Gaussian-smoothed profile and signed normal derivative ``dI/dy`` along ``Y``."""
    z_sz, u_sz, y_sz = norm_zuy.shape
    flat = norm_zuy.reshape(z_sz * u_sz, 1, y_sz)
    dev = norm_zuy.device
    k_sm = torch.tensor([0.12, 0.24, 0.28, 0.24, 0.12], device=dev, dtype=torch.float32).view(
        1, 1, 5
    )
    k_gr = torch.tensor([-0.20, -0.30, 0.0, 0.30, 0.20], device=dev, dtype=torch.float32).view(
        1, 1, 5
    )
    sm = f_nn.conv1d(f_nn.pad(flat, (2, 2), mode="replicate"), k_sm).reshape(z_sz, u_sz, y_sz)
    gr = f_nn.conv1d(f_nn.pad(flat, (2, 2), mode="replicate"), k_gr).reshape(z_sz, u_sz, y_sz)
    return sm, gr


def _sample_y_linear(arr_zuy: torch.Tensor, y_pos: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate ``arr_zuy (Z, U, Y)`` at fractional positions ``y_pos (Y_out,)``."""
    y_max = int(arr_zuy.shape[2]) - 1
    yc = torch.clamp(y_pos, 0.0, float(y_max))
    i0 = torch.floor(yc).long()
    i1 = torch.clamp(i0 + 1, max=y_max)
    fr = (yc - i0.float()).view(1, 1, -1)
    return arr_zuy.index_select(2, i0) * (1.0 - fr) + arr_zuy.index_select(2, i1) * fr


def _thickness_prior_energy(
    h_vox: float,
    voxel_um: float,
    cos_alpha_zu: torch.Tensor,
    cfg: BilayerHmmConfig,
) -> torch.Tensor:
    """Compute calibrated physical single-sheet thickness prior ``P_thick(2h)`` over ``(Z, U)``."""
    # Physical thickness = apparent radial thickness * cos(obliquity angle).
    thick_um = (2.0 * h_vox * voxel_um) * torch.clamp(cos_alpha_zu, 0.35, 1.0)
    below = torch.relu(cfg.nominal_thick_lo_um - thick_um) / 35.0
    above = torch.relu(thick_um - cfg.nominal_thick_hi_um) / 40.0
    merge = torch.relu(thick_um - cfg.merge_barrier_um) / 22.0
    hard = torch.relu(thick_um - cfg.hard_double_thick_um) / 14.0
    return (
        cfg.w_thick_lo * (below * below)
        + cfg.w_thick_hi * (above * above)
        + cfg.w_thick_merge * (merge * merge + 2.5 * hard * hard)
    )


def _score_one_h_slice(
    sm_zuy: torch.Tensor,
    gr_zuy: torch.Tensor,
    y_idx: torch.Tensor,
    h_vox: float,
    voxel_um: float,
    cos_alpha_zu: torch.Tensor,
    cfg: BilayerHmmConfig,
) -> torch.Tensor:
    """Compute bilayer emission energy ``(Z, U, Y)`` for one discrete half-thickness ``h_vox``."""
    delta_out = max(1.0, min(2.2, 0.55 * h_vox + 0.6))
    w_in = max(0.35, _WALL_FRAC * h_vox)
    yv = y_idx - h_vox
    yr = y_idx + h_vox

    # 1. Outer walls (delamination-bubble robust) + interior support.
    wall_v = _sample_y_linear(sm_zuy, yv + w_in)
    wall_r = _sample_y_linear(sm_zuy, yr - w_in)
    wall_mean = 0.5 * (wall_v + wall_r)
    mid_val = _sample_y_linear(sm_zuy, y_idx)
    mid_q1 = _sample_y_linear(sm_zuy, y_idx - 0.5 * h_vox)
    mid_q3 = _sample_y_linear(sm_zuy, y_idx + 0.5 * h_vox)
    interior_mean = (mid_val + mid_q1 + mid_q3) / 3.0
    # Bubble-tolerant support: keeps score high when both outer walls are bright.
    body_score = cfg.w_wall * torch.minimum(wall_v, wall_r) + 0.45 * cfg.w_wall * wall_mean
    body_score = body_score + cfg.w_interior * torch.maximum(interior_mean, 0.45 * wall_mean)

    # 2. Dual outward gradient peaks: +g(y - h) at verso, -g(y + h) at recto.
    grad_score = cfg.w_grad * (
        torch.clamp(_sample_y_linear(gr_zuy, yv), -0.8, 1.2)
        - torch.clamp(_sample_y_linear(gr_zuy, yr), -1.2, 0.8)
    )

    # 3. Outside air-gap trough immediately outside [y - h - delta, y + h + delta].
    out_v = torch.minimum(
        _sample_y_linear(sm_zuy, yv - delta_out),
        _sample_y_linear(sm_zuy, yv - 0.65 * delta_out),
    )
    out_r = torch.minimum(
        _sample_y_linear(sm_zuy, yr + delta_out),
        _sample_y_linear(sm_zuy, yr + 0.65 * delta_out),
    )
    trough_score = cfg.w_trough * (wall_mean - 0.5 * (out_v + out_r))

    # 4. Anti-double-sheet-merge interior trough barrier (activates when 2h > 220 um).
    thick_um = (2.0 * h_vox * voxel_um) * torch.clamp(cos_alpha_zu, 0.35, 1.0).unsqueeze(2)
    merge_gate = torch.clamp((thick_um - 220.0) / 70.0, 0.0, 1.5)
    inner_dip = torch.relu(wall_mean - torch.minimum(mid_val, torch.minimum(mid_q1, mid_q3)))
    merge_dip_pen = cfg.w_internal_trough_merge * merge_gate * inner_dip

    # 5. Physical single-sheet thickness prior + boundary validity margin.
    prior_e = _thickness_prior_energy(h_vox, voxel_um, cos_alpha_zu, cfg).unsqueeze(2)
    y_max = float(sm_zuy.shape[2] - 1)
    oob = (yv < 0.5) | (yr > y_max - 0.5)
    energy = -(body_score + grad_score + trough_score) + merge_dip_pen + prior_e
    return torch.where(oob.view(1, 1, -1), torch.full_like(energy, _INF * 0.01), energy)


def compute_bilayer_emission_energy(
    ct_zuy: torch.Tensor,
    cfg: BilayerHmmConfig,
    voxel_um: float,
    cos_alpha_zu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, Float64Array]:
    """Compute vectorized pure-CT bilayer emission energy ``(Z, U, Y, H)`` on GPU or CPU.

    Examples:
        >>> ct = torch.zeros((4, 8, 24), dtype=torch.float32)
        >>> ct[:, :, 10:15] = 160.0
        >>> e, hg = compute_bilayer_emission_energy(ct, BilayerHmmConfig(n_h_states=5), 35.0)
        >>> tuple(e.shape) == (4, 8, 24, 5) and len(hg) == 5
        True
    """
    z_sz, u_sz, y_sz = ct_zuy.shape
    dev = ct_zuy.device
    norm_zuy = _normalize_ct_profiles(ct_zuy)
    sm_zuy, gr_zuy = _smooth_and_grad_y(norm_zuy)
    h_grid = build_h_grid_vox(cfg, voxel_um)
    y_idx = torch.arange(y_sz, device=dev, dtype=torch.float32)
    cos_a = (
        torch.ones((z_sz, u_sz), device=dev, dtype=torch.float32)
        if cos_alpha_zu is None
        else cos_alpha_zu.to(device=dev, dtype=torch.float32)
    )
    slices = [
        _score_one_h_slice(sm_zuy, gr_zuy, y_idx, float(hv), voxel_um, cos_a, cfg)
        for hv in h_grid.tolist()
    ]
    return torch.stack(slices, dim=-1), h_grid


# === Factored 1D separable min-sum Viterbi / forward-backward ===


def _build_y_costs(max_dy: int, lam: float) -> tuple[tuple[int, float], ...]:
    return tuple((dy, float(lam * (dy * dy))) for dy in range(-max_dy, max_dy + 1))


def _build_h_costs(max_dh: int, lam: float, huber_delta: float) -> tuple[tuple[int, float], ...]:
    """Heavy-tailed Huber thickness transition so delamination bubbles open/close cleanly."""
    out: list[tuple[int, float]] = []
    for dh in range(-max_dh, max_dh + 1):
        ad = float(abs(dh))
        if ad <= huber_delta:
            cost = 0.5 * lam * ad * ad
        else:
            cost = lam * huber_delta * (ad - 0.5 * huber_delta)
        out.append((dh, float(cost)))
    return tuple(out)


def _shifts_to_cost_tensor(
    shifts: tuple[tuple[int, float], ...],
    device: torch.device,
) -> tuple[int, torch.Tensor]:
    """Convert symmetric ``(delta, cost)`` shifts to a contiguous 1D cost kernel."""
    max_r = max(abs(d) for d, _ in shifts)
    costs = torch.full((2 * max_r + 1,), _INF, dtype=torch.float32, device=device)
    for delta, cost in shifts:
        # Output position j reads input position j - delta = (j + max_r) + (-delta) - max_r.
        costs[max_r - delta] = float(cost)
    return max_r, costs


def _min_conv_last_axis_pre(
    arr: torch.Tensor,
    max_r: int,
    cost_vec: torch.Tensor,
    base_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact separable 1D min-convolution along last dim using precomputed GPU cost kernel."""
    n_sz = int(arr.shape[-1])
    if max_r == 0:
        return arr + cost_vec[0], base_idx.expand(arr.shape)
    padded = f_nn.pad(arr, (max_r, max_r), mode="constant", value=_INF)
    windows = padded.unfold(-1, 2 * max_r + 1, 1)
    best_v, rel = (windows + cost_vec).min(dim=-1)
    best_a = torch.clamp(base_idx + rel - max_r, 0, n_sz - 1)
    return best_v, best_a


def _factored_step_yh(
    state_byh: torch.Tensor,
    ry: int,
    cy: torch.Tensor,
    idx_y: torch.Tensor,
    rh: int,
    ch: torch.Tensor,
    idx_h: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact factored min-plus transition over ``(Y, H)`` for a batch ``(B, Y, H)``."""
    m_byh, arg_h = _min_conv_last_axis_pre(state_byh, rh, ch, idx_h)
    m_bhy = m_byh.transpose(1, 2).contiguous()
    out_bhy, arg_y_bhy = _min_conv_last_axis_pre(m_bhy, ry, cy, idx_y)
    return out_bhy.transpose(1, 2).contiguous(), arg_y_bhy.transpose(1, 2).contiguous(), arg_h


def _forward_backward_min_sum_1d(
    unary_btyh: torch.Tensor,
    y_shifts: tuple[tuple[int, float], ...],
    h_shifts: tuple[tuple[int, float], ...],
) -> torch.Tensor:
    """Compute exact 1D chain min-sum extrinsic messages ``(B, T, Y, H)`` along axis ``T``."""
    _, t_len, y_sz, h_sz = unary_btyh.shape
    dev = unary_btyh.device
    ry, cy = _shifts_to_cost_tensor(y_shifts, dev)
    rh, ch = _shifts_to_cost_tensor(h_shifts, dev)
    idx_y = torch.arange(y_sz, dtype=torch.int64, device=dev)
    idx_h = torch.arange(h_sz, dtype=torch.int64, device=dev)
    fwd = torch.empty_like(unary_btyh)
    bwd = torch.empty_like(unary_btyh)
    cur = unary_btyh[:, 0]
    fwd[:, 0] = 0.0
    for t in range(1, t_len):
        msg, _, _ = _factored_step_yh(cur, ry, cy, idx_y, rh, ch, idx_h)
        msg = msg - msg.amin(dim=(1, 2), keepdim=True)
        fwd[:, t] = msg
        cur = unary_btyh[:, t] + msg
    cur = unary_btyh[:, t_len - 1]
    bwd[:, t_len - 1] = 0.0
    for t in range(t_len - 2, -1, -1):
        msg, _, _ = _factored_step_yh(cur, ry, cy, idx_y, rh, ch, idx_h)
        msg = msg - msg.amin(dim=(1, 2), keepdim=True)
        bwd[:, t] = msg
        cur = unary_btyh[:, t] + msg
    ext = fwd + bwd
    return ext - ext.amin(dim=(2, 3), keepdim=True)


def _viterbi_decode_1d_chain(
    unary_btyh: torch.Tensor,
    y_shifts: tuple[tuple[int, float], ...],
    h_shifts: tuple[tuple[int, float], ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Viterbi MAP decode of ``(y, h)`` along chain axis ``T`` for batch ``B``."""
    b_sz, t_len, y_sz, h_sz = unary_btyh.shape
    dev = unary_btyh.device
    ry, cy = _shifts_to_cost_tensor(y_shifts, dev)
    rh, ch = _shifts_to_cost_tensor(h_shifts, dev)
    idx_y = torch.arange(y_sz, dtype=torch.int64, device=dev)
    idx_h = torch.arange(h_sz, dtype=torch.int64, device=dev)
    bp_y = torch.zeros((b_sz, t_len, y_sz, h_sz), dtype=torch.int64, device=dev)
    bp_h = torch.zeros((b_sz, t_len, y_sz, h_sz), dtype=torch.int64, device=dev)
    dp = unary_btyh[:, 0].clone()
    for t in range(1, t_len):
        trans, ay, ah = _factored_step_yh(dp, ry, cy, idx_y, rh, ch, idx_h)
        dp = unary_btyh[:, t] + trans
        bp_y[:, t] = ay
        bp_h[:, t] = ah
    flat_end = dp.reshape(b_sz, y_sz * h_sz)
    min_e, best_flat = flat_end.min(dim=1)
    y_path = torch.zeros((b_sz, t_len), dtype=torch.int64, device=dev)
    h_path = torch.zeros((b_sz, t_len), dtype=torch.int64, device=dev)
    cur_y = best_flat // h_sz
    cur_h = best_flat % h_sz
    b_idx = torch.arange(b_sz, dtype=torch.int64, device=dev)
    y_path[:, t_len - 1] = cur_y
    h_path[:, t_len - 1] = cur_h
    for t in range(t_len - 1, 0, -1):
        prev_y = bp_y[b_idx, t, cur_y, cur_h]
        prev_h = bp_h[b_idx, t, prev_y, cur_h]
        cur_y, cur_h = prev_y, prev_h
        y_path[:, t - 1] = cur_y
        h_path[:, t - 1] = cur_h
    return y_path, h_path, min_e


# === 2D (u, z) coupled single-wrap bilayer HMM solver ===


def _apply_corridor_mask(
    emit_zuyh: torch.Tensor,
    h_grid: Float64Array,
    y_lo_zu: torch.Tensor | None,
    y_hi_zu: torch.Tensor | None,
) -> torch.Tensor:
    """Enforce hard non-crossing bounds ``y - h >= y_lo`` and ``y + h <= y_hi``."""
    if y_lo_zu is None and y_hi_zu is None:
        return emit_zuyh
    dev = emit_zuyh.device
    y_sz = int(emit_zuyh.shape[2])
    y_vec = torch.arange(y_sz, device=dev, dtype=torch.float32).view(1, 1, y_sz, 1)
    h_vec = torch.tensor(h_grid, device=dev, dtype=torch.float32).view(1, 1, 1, -1)
    invalid = torch.zeros(emit_zuyh.shape, dtype=torch.bool, device=dev)
    if y_lo_zu is not None:
        invalid = invalid | ((y_vec - h_vec) < (y_lo_zu[:, :, None, None] - 1e-4))
    if y_hi_zu is not None:
        invalid = invalid | ((y_vec + h_vec) > (y_hi_zu[:, :, None, None] + 1e-4))
    # Never leave a column completely infeasible: fallback to nearest valid (y, h) if needed.
    all_bad = invalid.all(dim=(2, 3), keepdim=True)
    safe_invalid = invalid & (~all_bad)
    return torch.where(safe_invalid, torch.full_like(emit_zuyh, _INF), emit_zuyh)


def _parabolic_subvoxel_refine(
    score_zuyh: torch.Tensor,
    y_idx_zu: torch.Tensor,
    h_idx_zu: torch.Tensor,
) -> torch.Tensor:
    """Sub-voxel quadratic interpolation on ``y_mid`` clamped to ``[-0.45, +0.45]`` vox."""
    z_sz, u_sz, y_sz, _ = score_zuyh.shape
    dev = score_zuyh.device
    zz = torch.arange(z_sz, device=dev).view(z_sz, 1).expand(z_sz, u_sz)
    uu = torch.arange(u_sz, device=dev).view(1, u_sz).expand(z_sz, u_sz)
    ym = torch.clamp(y_idx_zu - 1, 0, y_sz - 1)
    yp = torch.clamp(y_idx_zu + 1, 0, y_sz - 1)
    e0 = score_zuyh[zz, uu, y_idx_zu, h_idx_zu]
    em = score_zuyh[zz, uu, ym, h_idx_zu]
    ep = score_zuyh[zz, uu, yp, h_idx_zu]
    denom = em - 2.0 * e0 + ep
    valid = (
        (y_idx_zu > 0)
        & (y_idx_zu < y_sz - 1)
        & (denom > 1e-4)
        & (em < _INF * 0.1)
        & (ep < _INF * 0.1)
    )
    shift = torch.where(valid, 0.5 * (em - ep) / torch.clamp(denom, min=1e-4), torch.zeros_like(e0))
    return y_idx_zu.float() + torch.clamp(shift, -0.45, 0.45)


@torch.no_grad()
def solve_single_wrap_2d_bilayer_hmm(
    emit_zuyh: torch.Tensor,
    h_grid: Float64Array,
    cfg: BilayerHmmConfig,
    voxel_um: float,
    *,
    y_lo_zu: torch.Tensor | None = None,
    y_hi_zu: torch.Tensor | None = None,
) -> BilayerDecodeResult:
    """Solve 2D ``(u, z)`` coupled ``(y_mid, h)`` bilayer HMM via alternating min-sum passes.

    Examples:
        >>> ct = torch.zeros((6, 16, 28), dtype=torch.float32)
        >>> ct[:, :, 11:17] = 180.0
        >>> cfg = BilayerHmmConfig(n_h_states=7, n_mp_rounds=2)
        >>> e, hg = compute_bilayer_emission_energy(ct, cfg, 35.0)
        >>> res = solve_single_wrap_2d_bilayer_hmm(e, hg, cfg, 35.0)
        >>> float(np.abs(res.y_mid_zu - 13.5).mean()) < 1.0
        True
    """
    masked = _apply_corridor_mask(emit_zuyh, h_grid, y_lo_zu, y_hi_zu)
    yu_sh = _build_y_costs(cfg.max_dy_u, cfg.lambda_yu)
    hu_sh = _build_h_costs(cfg.max_dh_u, cfg.lambda_hu, cfg.huber_h_delta)
    yz_sh = _build_y_costs(cfg.max_dy_z, cfg.lambda_yz)
    hz_sh = _build_h_costs(cfg.max_dh_z, cfg.lambda_hz, cfg.huber_h_delta)

    msg_z = torch.zeros_like(masked)
    msg_u = torch.zeros_like(masked)
    n_z = int(masked.shape[0])
    for _ in range(max(1, cfg.n_mp_rounds)):
        new_u = _forward_backward_min_sum_1d(masked + msg_z, yu_sh, hu_sh)
        msg_u = cfg.mp_damping * msg_u + (1.0 - cfg.mp_damping) * new_u
        if n_z > 1:
            uz_in = (masked + msg_u).transpose(0, 1).contiguous()
            new_z = _forward_backward_min_sum_1d(uz_in, yz_sh, hz_sh).transpose(0, 1).contiguous()
            msg_z = cfg.mp_damping * msg_z + (1.0 - cfg.mp_damping) * new_z

    belief = masked + msg_z
    y_idx_zu, h_idx_zu, min_e = _viterbi_decode_1d_chain(belief, yu_sh, hu_sh)
    y_sub = _parabolic_subvoxel_refine(masked + msg_u + msg_z, y_idx_zu, h_idx_zu)
    h_t = torch.tensor(h_grid, device=masked.device, dtype=torch.float32)[h_idx_zu]
    # Re-clamp sub-voxel y_mid strictly inside hard corridor bounds if provided.
    if y_lo_zu is not None:
        y_sub = torch.maximum(y_sub, y_lo_zu + h_t)
    if y_hi_zu is not None:
        y_sub = torch.minimum(y_sub, y_hi_zu - h_t)

    z_sz, u_sz = int(masked.shape[0]), int(masked.shape[1])
    zz = torch.arange(z_sz, device=masked.device).view(z_sz, 1).expand(z_sz, u_sz)
    uu = torch.arange(u_sz, device=masked.device).view(1, u_sz).expand(z_sz, u_sz)
    mean_emit = float(masked[zz, uu, y_idx_zu, h_idx_zu].mean().item())
    y_np = np.asarray(y_sub.detach().cpu().numpy(), dtype=np.float64)
    h_np = np.asarray(h_t.detach().cpu().numpy(), dtype=np.float64)
    return BilayerDecodeResult(
        y_mid_zu=y_np,
        h_vox_zu=h_np,
        y_recto_zu=y_np + h_np,
        y_verso_zu=y_np - h_np,
        h_um_zu=h_np * float(voxel_um),
        total_energy=float(min_e.sum().item()),
        mean_emit_energy=mean_emit,
    )


# === Exact non-crossing multi-wrap bilayer HMM solver & L0 micro-focal snap ===


def _project_strict_noncrossing(
    wraps: list[BilayerDecodeResult],
    gap_min_vox: float,
    voxel_um: float,
) -> tuple[list[BilayerDecodeResult], float, int]:
    """Verify and certify exact non-crossing ``y_verso[k+1] >= y_recto[k] + gap_min``."""
    if len(wraps) <= 1:
        return wraps, float("inf"), 0
    min_gap = float("inf")
    crossings = 0
    for k in range(len(wraps) - 1):
        gap = wraps[k + 1].y_verso_zu - wraps[k].y_recto_zu
        min_gap = min(min_gap, float(np.min(gap)))
        crossings += int(np.count_nonzero(gap < gap_min_vox - 1e-4))
    if crossings == 0:
        return wraps, min_gap, 0
    # Deterministic monotonic projection if any boundary tie occurred.
    fixed: list[BilayerDecodeResult] = [wraps[0]]
    for k in range(1, len(wraps)):
        prev = fixed[k - 1]
        cur = wraps[k]
        need_lo = prev.y_recto_zu + gap_min_vox + cur.h_vox_zu
        y_new = np.maximum(cur.y_mid_zu, need_lo)
        fixed.append(
            BilayerDecodeResult(
                y_mid_zu=y_new,
                h_vox_zu=cur.h_vox_zu,
                y_recto_zu=y_new + cur.h_vox_zu,
                y_verso_zu=y_new - cur.h_vox_zu,
                h_um_zu=cur.h_vox_zu * float(voxel_um),
                total_energy=cur.total_energy,
                mean_emit_energy=cur.mean_emit_energy,
            )
        )
    min_g2 = min(
        float(np.min(fixed[k + 1].y_verso_zu - fixed[k].y_recto_zu)) for k in range(len(fixed) - 1)
    )
    cross2 = sum(
        int(np.count_nonzero((fixed[k + 1].y_verso_zu - fixed[k].y_recto_zu) < gap_min_vox - 1e-4))
        for k in range(len(fixed) - 1)
    )
    return fixed, min_g2, cross2


def _seed_ordered_corridors(
    emit_zuyh: torch.Tensor,
    n_wraps: int,
    h_min_vox: float,
    gap_min_vox: float,
) -> list[tuple[float, float]]:
    """Find ``n_wraps`` strictly ordered radial seed intervals from pure-CT mean energy."""
    y_sz = int(emit_zuyh.shape[2])
    prof = emit_zuyh.amin(dim=3).mean(dim=(0, 1)).detach().cpu().numpy()
    min_pitch = max(2.0 * h_min_vox + gap_min_vox + 0.5, 3.5)
    # Exact 1D DP for K well-separated deepest minima in the radial profile.
    sep = max(2, int(np.ceil(min_pitch)))
    dp = np.full((n_wraps, y_sz), _INF, dtype=np.float64)
    bp = np.zeros((n_wraps, y_sz), dtype=np.int64)
    margin = max(1, int(np.ceil(h_min_vox)))
    dp[0, margin : y_sz - margin] = prof[margin : y_sz - margin]
    for k in range(1, n_wraps):
        run_min = _INF
        run_arg = margin
        for y in range(margin + k * sep, y_sz - margin):
            cand_prev = y - sep
            if dp[k - 1, cand_prev] < run_min:
                run_min = float(dp[k - 1, cand_prev])
                run_arg = cand_prev
            dp[k, y] = run_min + float(prof[y])
            bp[k, y] = run_arg
    centers = [0] * n_wraps
    end_y = int(np.argmin(dp[n_wraps - 1]))
    centers[n_wraps - 1] = end_y
    for k in range(n_wraps - 1, 0, -1):
        centers[k - 1] = int(bp[k, centers[k]])
    corridors: list[tuple[float, float]] = []
    for k, cy in enumerate(centers):
        lo = 0.0 if k == 0 else 0.5 * (centers[k - 1] + cy)
        hi = float(y_sz - 1) if k == n_wraps - 1 else 0.5 * (cy + centers[k + 1])
        corridors.append((lo, hi))
    return corridors


def solve_multiwrap_noncrossing_bilayer_hmm(
    ct_zuy: torch.Tensor,
    cfg: BilayerHmmConfig,
    voxel_um: float,
    n_wraps: int,
    cos_alpha_zu: torch.Tensor | None = None,
) -> MultiWrapDecodeResult:
    """Jointly decode ``n_wraps`` non-crossing bilayer sheets across ``(Z, U, Y)``.

    Guarantees ``y_verso^{(k+1)}(z, u) >= y_recto^{(k)}(z, u) + gap_min_vox`` everywhere.

    Examples:
        >>> ct = torch.zeros((4, 16, 48), dtype=torch.float32)
        >>> ct[:, :, 8:14] = 180.0; ct[:, :, 20:26] = 180.0; ct[:, :, 32:38] = 180.0
        >>> cfg = BilayerHmmConfig(n_h_states=5, n_mp_rounds=2, n_multiwrap_sweeps=2)
        >>> out = solve_multiwrap_noncrossing_bilayer_hmm(ct, cfg, 35.0, n_wraps=3)
        >>> len(out.wraps) == 3 and out.crossing_count == 0
        True
    """
    assert n_wraps >= 1, f"n_wraps must be >= 1, got {n_wraps}"
    t0 = time.perf_counter()
    emit_zuyh, h_grid = compute_bilayer_emission_energy(ct_zuy, cfg, voxel_um, cos_alpha_zu)
    z_sz, u_sz, y_sz, _ = emit_zuyh.shape
    dev = emit_zuyh.device

    corridors = _seed_ordered_corridors(emit_zuyh, n_wraps, float(h_grid[0]), cfg.gap_min_vox)
    wraps: list[BilayerDecodeResult] = []
    for k, (lo_c, hi_c) in enumerate(corridors):
        y_lo = torch.full((z_sz, u_sz), lo_c, device=dev, dtype=torch.float32) if k > 0 else None
        y_hi = (
            torch.full((z_sz, u_sz), hi_c, device=dev, dtype=torch.float32)
            if k < n_wraps - 1
            else None
        )
        wraps.append(
            solve_single_wrap_2d_bilayer_hmm(
                emit_zuyh, h_grid, cfg, voxel_um, y_lo_zu=y_lo, y_hi_zu=y_hi
            )
        )

    # Hard-barrier alternating multi-wrap refinement sweeps: monotone non-crossing guarantee.
    for _ in range(cfg.n_multiwrap_sweeps if n_wraps > 1 else 0):
        for k in range(n_wraps):
            y_lo = (
                torch.tensor(
                    wraps[k - 1].y_recto_zu + cfg.gap_min_vox, device=dev, dtype=torch.float32
                )
                if k > 0
                else None
            )
            y_hi = (
                torch.tensor(
                    wraps[k + 1].y_verso_zu - cfg.gap_min_vox, device=dev, dtype=torch.float32
                )
                if k < n_wraps - 1
                else torch.full((z_sz, u_sz), float(y_sz - 1), device=dev, dtype=torch.float32)
            )
            wraps[k] = solve_single_wrap_2d_bilayer_hmm(
                emit_zuyh, h_grid, cfg, voxel_um, y_lo_zu=y_lo, y_hi_zu=y_hi
            )

    fixed, min_gap, crossings = _project_strict_noncrossing(wraps, cfg.gap_min_vox, voxel_um)
    return MultiWrapDecodeResult(
        wraps=tuple(fixed),
        min_interwrap_gap_vox=min_gap,
        crossing_count=crossings,
        runtime_sec=time.perf_counter() - t0,
    )


@torch.no_grad()
def solve_l0_micro_focal_hmm(
    shell_zud: torch.Tensor,
    cfg: FocalSnapConfig,
) -> Float64Array:
    """Run pure-CT ``+-1..2`` voxel micro-focal HMM on the razor-thin ``+-6`` L0 recto shell.

    ``shell_zud`` has shape ``(Z, U, 2 * shell_half_vox + 1)`` where index ``shell_half_vox``
    is the L1-predicted recto boundary ``y_recto_L1``, smaller indices are inside the papyrus
    sheet, and larger indices move outward into the adjacent air gap.

    Examples:
        >>> sh = torch.zeros((4, 12, 13), dtype=torch.float32)
        >>> sh[:, :, :7] = 170.0
        >>> tau = solve_l0_micro_focal_hmm(sh, FocalSnapConfig())
        >>> tau.shape == (4, 12) and float(np.abs(tau).max()) <= 2.5
        True
    """
    z_sz, _, d_sz = shell_zud.shape
    mid = d_sz // 2
    norm = _normalize_ct_profiles(shell_zud)
    sm, gr = _smooth_and_grad_y(norm)

    k_max = min(cfg.max_snap_vox, mid - 2)
    offs = list(range(-k_max, k_max + 1))
    e_list: list[torch.Tensor] = []
    for dk in offs:
        idx = mid + dk
        # Symmetric recto boundary: papyrus wall on [idx-3..idx-1], air on [idx+1..idx+3].
        wall = sm[:, :, max(0, idx - 3) : max(1, idx)].mean(dim=2)
        air = sm[:, :, idx + 1 : min(d_sz, idx + 4)].mean(dim=2)
        neg_grad = torch.clamp(-gr[:, :, idx], -0.8, 1.2)
        anchor = cfg.w_anchor * float(dk * dk)
        e_k = -(cfg.w_grad * neg_grad + cfg.w_wall * wall - cfg.w_air * air) + anchor
        e_list.append(e_k)

    # Shape (Z, U, S, 1) to reuse exact 2D (u, z) factored min-sum message passing.
    emit_zus1 = torch.stack(e_list, dim=2).unsqueeze(-1)
    su_sh = _build_y_costs(1, cfg.lambda_u)
    sz_sh = _build_y_costs(1, cfg.lambda_z)
    h_triv = ((0, 0.0),)
    msg_z = torch.zeros_like(emit_zus1)
    msg_u = torch.zeros_like(emit_zus1)
    for _ in range(max(1, cfg.n_mp_rounds)):
        msg_u = 0.5 * msg_u + 0.5 * _forward_backward_min_sum_1d(emit_zus1 + msg_z, su_sh, h_triv)
        if z_sz > 1:
            uz_in = (emit_zus1 + msg_u).transpose(0, 1).contiguous()
            nz_m = _forward_backward_min_sum_1d(uz_in, sz_sh, h_triv).transpose(0, 1).contiguous()
            msg_z = 0.5 * msg_z + 0.5 * nz_m

    s_idx, h_zero, _ = _viterbi_decode_1d_chain(emit_zus1 + msg_z, su_sh, h_triv)
    s_sub = _parabolic_subvoxel_refine(emit_zus1 + msg_u + msg_z, s_idx, h_zero)
    tau = torch.clamp(s_sub - float(k_max), -float(k_max) - 0.45, float(k_max) + 0.45)
    return np.asarray(tau.detach().cpu().numpy(), dtype=np.float64)


# === Naive 1D single-centerline DP comparator ===


def solve_naive_single_centerline_dp(
    ct_zuy: torch.Tensor,
    lambda_u: float = 0.75,
    max_dy: int = 3,
) -> Float64Array:
    """Naive 1D single-centerline intensity-ridge DP comparator (no bilayer thickness model).

    Used in synthetic unit tests to demonstrate how a centerline-only tracker fails on
    delamination bubbles and double-thick sheet-merging traps where the bilayer HMM succeeds.

    Examples:
        >>> ct = torch.zeros((2, 10, 20), dtype=torch.float32)
        >>> ct[:, :, 9:12] = 180.0
        >>> y = solve_naive_single_centerline_dp(ct)
        >>> y.shape == (2, 10) and float(np.abs(y - 10.0).mean()) <= 1.0
        True
    """
    norm = _normalize_ct_profiles(ct_zuy)
    sm, _ = _smooth_and_grad_y(norm)
    emit = (-sm).unsqueeze(-1)
    y_sh = _build_y_costs(max_dy, lambda_u)
    y_idx, _, _ = _viterbi_decode_1d_chain(emit, y_sh, ((0, 0.0),))
    return np.asarray(y_idx.detach().cpu().numpy(), dtype=np.float64)
