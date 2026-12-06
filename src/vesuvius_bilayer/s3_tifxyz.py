"""RAM-only parallel S3 OME-Zarr v2 reader, VC3D .tifxyz I/O, Jacobian audit & Lasagna baseline.

File map:
- Types & constants: ZarrCodecKind, ZarrArrayMeta, TifxyzMesh, MeshJacobianMetrics, VolumeSampler.
- Keep-alive HTTPS & Blosc1 (LZ4/Zstd) S3 Zarr v2 streamer (strictly RAM-bounded, zero disk).
- VC3D .tifxyz encoder/decoder, FP64 Jacobian / flip audit, unit normals, and thick-slab render.
- Baseline Lasagna crease-clipped single-sheet tracer for head-to-head comparison.
"""

from __future__ import annotations

import ctypes
import http.client
import json
import math
import struct
import threading
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, Protocol, TypeGuard

import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
)

from vesuvius_bilayer.types import (
    BoolArray,
    Float32Array,
    Float64Array,
    UInt8Array,
)

# === Types & constants ===

S3_HOST: Final[str] = "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
_HTTP_TIMEOUT_S: Final[float] = 35.0
_HTTP_RETRIES: Final[int] = 4
_EPS: Final[float] = 1e-8

_BLOSC_HEADER_BYTES: Final[int] = 16
_BLOSC_DOSHUFFLE: Final[int] = 0x01
_BLOSC_MEMCPYED: Final[int] = 0x02
_BLOSC_DOBITSHUFFLE: Final[int] = 0x04
_BLOSC_CODEC_LZ4: Final[int] = 1
_BLOSC_CODEC_ZSTD: Final[int] = 4

_LIBZSTD_PATHS: Final[tuple[str, ...]] = (
    "/opt/homebrew/lib/libzstd.dylib",
    "/usr/local/lib/libzstd.dylib",
    "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
)
_LIBLZ4_PATHS: Final[tuple[str, ...]] = (
    "/opt/homebrew/lib/liblz4.dylib",
    "/usr/local/lib/liblz4.dylib",
    "/usr/lib/x86_64-linux-gnu/liblz4.so.1",
)
_TIFF_MAGIC_CLASSIC: Final[int] = 42

_CDLL_CACHE: dict[tuple[str, ...], ctypes.CDLL] = {}
_TLS = threading.local()


class ZarrCodecKind(Enum):
    """Supported Zarr v2 chunk compression schemes on Vesuvius S3."""

    NONE = "none"
    BLOSC = "blosc"


@dataclass(frozen=True, slots=True)
class ZarrArrayMeta:
    """Validated metadata parsed from a Zarr v2 ``.zarray`` document."""

    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]
    dtype_str: str
    fill_value: int
    dimension_separator: str
    codec: ZarrCodecKind


@dataclass(frozen=True, slots=True)
class TifxyzMesh:
    """3D unrolled surface mesh in VC3D ``.tifxyz`` representation (L0 coordinates)."""

    x: Float32Array
    y: Float32Array
    z: Float32Array
    scale_uv: tuple[float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    mesh_uuid: str
    voxel_size_um: float


@dataclass(frozen=True, slots=True)
class MeshJacobianMetrics:
    """Exact FP64 first-fundamental-form stretch, area, and quad flip metrics."""

    grid_hw: tuple[int, int]
    valid_vertex_count: int
    valid_quad_count: int
    collapsed_face_count: int
    flipped_face_count: int
    valid_area_cm2: float
    width_mm: float
    height_mm: float
    sigma_min_p05: float
    sigma_max_p95: float


@dataclass(frozen=True, slots=True)
class CtTiltMetrics:
    """3D structure-tensor lamina tilt and CT ridge adherence audit on a rendered slab."""

    n_material_sites: int
    median_tilt_deg: float
    p90_tilt_deg: float
    median_abs_ridge_offset_vox: float


class VolumeSampler(Protocol):
    """Protocol satisfied by both in-memory synthetic volumes and S3 Zarr readers."""

    @property
    def shape(self) -> tuple[int, int, int]: ...

    def extract_box(
        self,
        origin_zyx: tuple[int, int, int],
        size_zyx: tuple[int, int, int],
        max_workers: int = 16,
    ) -> UInt8Array: ...

    def sample_trilinear(
        self,
        qz: Float64Array,
        qy: Float64Array,
        qx: Float64Array,
        max_workers: int = 16,
    ) -> Float64Array: ...


class InMemoryVolumeSampler:
    """Zero-network VolumeSampler wrapper around a 3D uint8 NumPy array for tests."""

    def __init__(self, vol_zyx: UInt8Array) -> None:
        assert vol_zyx.ndim == 3
        self._vol = np.ascontiguousarray(vol_zyx, dtype=np.uint8)

    @property
    def shape(self) -> tuple[int, int, int]:
        sh = self._vol.shape
        return (int(sh[0]), int(sh[1]), int(sh[2]))

    def extract_box(
        self,
        origin_zyx: tuple[int, int, int],
        size_zyx: tuple[int, int, int],
        max_workers: int = 16,
    ) -> UInt8Array:
        _ = max_workers
        z0, y0, x0 = origin_zyx
        dz, dy, dx = size_zyx
        out = np.zeros((dz, dy, dx), dtype=np.uint8)
        sz, sy, sx = self.shape
        zs0, zs1 = max(0, z0), min(sz, z0 + dz)
        ys0, ys1 = max(0, y0), min(sy, y0 + dy)
        xs0, xs1 = max(0, x0), min(sx, x0 + dx)
        if zs1 > zs0 and ys1 > ys0 and xs1 > xs0:
            out[zs0 - z0 : zs1 - z0, ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = self._vol[
                zs0:zs1, ys0:ys1, xs0:xs1
            ]
        return out

    def sample_trilinear(
        self,
        qz: Float64Array,
        qy: Float64Array,
        qx: Float64Array,
        max_workers: int = 16,
    ) -> Float64Array:
        _ = max_workers
        coords = np.stack((qz.ravel(), qy.ravel(), qx.ravel()), axis=0)
        vals = map_coordinates(
            self._vol.astype(np.float64), coords, order=1, mode="constant", cval=0.0
        )
        return np.asarray(vals, dtype=np.float64).reshape(qz.shape)


def _is_obj_mapping(val: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(val, Mapping)


def _is_json_dict(val: object) -> TypeGuard[dict[str, object]]:
    return _is_obj_mapping(val) and all(isinstance(k, str) for k in val)


def _is_obj_sequence(val: object) -> TypeGuard[Sequence[object]]:
    return isinstance(val, Sequence) and not isinstance(val, str | bytes)


def _is_num_list(val: object) -> TypeGuard[list[int | float]]:
    return _is_obj_sequence(val) and all(isinstance(x, int | float) for x in val)


# === Keep-alive HTTPS & Blosc1 S3 Zarr v2 streamer ===


def _get_https_conn() -> http.client.HTTPSConnection:
    conn: object = getattr(_TLS, "https_conn", None)
    if isinstance(conn, http.client.HTTPSConnection):
        return conn
    new_conn = http.client.HTTPSConnection(S3_HOST, timeout=_HTTP_TIMEOUT_S)
    _TLS.https_conn = new_conn
    return new_conn


def _reset_https_conn() -> None:
    conn: object = getattr(_TLS, "https_conn", None)
    if isinstance(conn, http.client.HTTPSConnection):
        conn.close()
    _TLS.https_conn = None


def fetch_s3_object(key: str, allow_missing: bool = False) -> bytes | None:
    """Fetch a public Vesuvius S3 object strictly into RAM over keep-alive HTTPS."""
    req_path = "/" + urllib.parse.quote(key.lstrip("/"), safe="/-_.~")
    for attempt in range(_HTTP_RETRIES):
        try:
            conn = _get_https_conn()
            conn.request("GET", req_path, headers={"Connection": "keep-alive"})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 404 and allow_missing:
                return None
            if resp.status != 200:
                raise RuntimeError(f"S3 HTTP {resp.status} for {key}")
            return body
        except (http.client.HTTPException, OSError):
            _reset_https_conn()
            if attempt + 1 >= _HTTP_RETRIES:
                raise
            time.sleep(0.25 * (attempt + 1))
    return None


def _load_cdll(paths: tuple[str, ...]) -> ctypes.CDLL:
    cached = _CDLL_CACHE.get(paths)
    if cached is not None:
        return cached
    for p in paths:
        if Path(p).is_file():
            lib = ctypes.CDLL(p)
            _CDLL_CACHE[paths] = lib
            return lib
    raise RuntimeError(f"Missing native decompression library in {paths}")


def _decompress_blosc_block(comp: bytes, out_size: int, codec_id: int) -> bytes:
    out = ctypes.create_string_buffer(out_size)
    match codec_id:
        case c if c == _BLOSC_CODEC_ZSTD:
            fn = _load_cdll(_LIBZSTD_PATHS).ZSTD_decompress
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_size_t
            rc = int(fn(out, out_size, comp, len(comp)))
        case c if c == _BLOSC_CODEC_LZ4:
            fn = _load_cdll(_LIBLZ4_PATHS).LZ4_decompress_safe
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            fn.restype = ctypes.c_int
            rc = int(fn(comp, out, len(comp), out_size))
        case _:
            raise RuntimeError(f"Unsupported Blosc codec id {codec_id}")
    if rc != out_size:
        raise RuntimeError(f"Blosc block decompression returned {rc}, expected {out_size}")
    return out.raw


def _unshuffle_blosc_block(raw: bytes, flags: int, typesize: int) -> bytes:
    if (flags & _BLOSC_DOBITSHUFFLE) != 0 and typesize == 1 and len(raw) % 8 == 0:
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little").reshape(
            8, len(raw)
        )
        return np.packbits(bits.T, axis=1, bitorder="little").tobytes()
    if (flags & _BLOSC_DOSHUFFLE) != 0 and typesize > 1 and len(raw) % typesize == 0:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(typesize, len(raw) // typesize)
        return arr.T.tobytes()
    return raw


def decode_blosc1_chunk(data: bytes) -> bytes:
    """Decode a Blosc1-compressed Zarr v2 chunk (LZ4 or Zstd, byte/bit unshuffle).

    Examples:
        >>> hdr = struct.pack("<BBBBIII", 2, 1, 2, 1, 4, 4, 20)
        >>> decode_blosc1_chunk(hdr + b"DATA")
        b'DATA'
    """
    if len(data) < _BLOSC_HEADER_BYTES:
        raise ValueError(f"Truncated Blosc header: {len(data)}")
    _, _, flags, typesize, nbytes, bsz, _ = struct.unpack_from("<BBBBIII", data, 0)
    if (flags & _BLOSC_MEMCPYED) != 0:
        return data[_BLOSC_HEADER_BYTES : _BLOSC_HEADER_BYTES + nbytes]
    nblocks = (nbytes + bsz - 1) // bsz
    offs = struct.unpack_from(f"<{nblocks}i", data, _BLOSC_HEADER_BYTES)
    cid = (flags >> 5) & 0x07
    parts: list[bytes] = []
    for idx, bstart in enumerate(offs):
        bout = min(bsz, nbytes - idx * bsz)
        csz = int(struct.unpack_from("<i", data, bstart)[0])
        raw = (
            data[bstart + 4 : bstart + 4 + bout]
            if csz == bout
            else _decompress_blosc_block(data[bstart + 4 : bstart + 4 + csz], bout, cid)
        )
        parts.append(_unshuffle_blosc_block(raw, flags, typesize))
    return b"".join(parts)


def parse_zarr_meta(raw_json: bytes) -> ZarrArrayMeta:
    """Parse and validate a 3D Zarr v2 ``.zarray`` metadata document.

    Examples:
        >>> raw = (
        ...     b'{"shape":[10,20,30],"chunks":[5,5,5],"dtype":"|u1",'
        ...     b'"fill_value":0,"compressor":null,"dimension_separator":"/"}'
        ... )
        >>> parse_zarr_meta(raw).shape
        (10, 20, 30)
    """
    parsed: object = json.loads(raw_json.decode("utf-8"))
    assert _is_json_dict(parsed)
    sh = parsed.get("shape")
    ch = parsed.get("chunks")
    assert _is_num_list(sh) and _is_num_list(ch) and len(sh) == 3 and len(ch) == 3
    codec = ZarrCodecKind.NONE if parsed.get("compressor") is None else ZarrCodecKind.BLOSC
    fill_raw = parsed.get("fill_value", 0)
    fill_val = int(fill_raw) if isinstance(fill_raw, int | float) else 0
    return ZarrArrayMeta(
        shape=(int(sh[0]), int(sh[1]), int(sh[2])),
        chunks=(int(ch[0]), int(ch[1]), int(ch[2])),
        dtype_str=str(parsed.get("dtype", "|u1")),
        fill_value=fill_val,
        dimension_separator=str(parsed.get("dimension_separator", ".")),
        codec=codec,
    )


class ParallelS3ZarrReader:
    """RAM-only parallel S3 OME-Zarr v2 uint8 reader (zero local disk downloads)."""

    def __init__(self, array_prefix: str, max_chunks_ram: int = 1536) -> None:
        self._prefix = array_prefix.rstrip("/")
        raw_meta = fetch_s3_object(f"{self._prefix}/.zarray", allow_missing=False)
        assert raw_meta is not None
        self.meta = parse_zarr_meta(raw_meta)
        self._max_ram = max(64, int(max_chunks_ram))
        self._cache: dict[tuple[int, int, int], UInt8Array] = {}
        self._lock = threading.Lock()

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.meta.shape

    def clear_ram_cache(self) -> None:
        """Evict all cached chunks to keep container RAM bounded."""
        with self._lock:
            self._cache.clear()

    def _fetch_chunk(self, cid: tuple[int, int, int]) -> UInt8Array:
        with self._lock:
            hit = self._cache.get(cid)
            if hit is not None:
                return hit
        cz, cy, cx = self.meta.chunks
        key = f"{self._prefix}/{self.meta.dimension_separator.join(str(i) for i in cid)}"
        raw = fetch_s3_object(key, allow_missing=True)
        if raw is None:
            arr = np.full((cz, cy, cx), self.meta.fill_value, dtype=np.uint8)
        else:
            payload = decode_blosc1_chunk(raw) if self.meta.codec is ZarrCodecKind.BLOSC else raw
            arr = np.frombuffer(payload, dtype=np.uint8).reshape((cz, cy, cx)).copy()
        with self._lock:
            if len(self._cache) >= self._max_ram:
                # Evict oldest quarter deterministically.
                n_drop = max(1, self._max_ram // 4)
                for k in list(self._cache.keys())[:n_drop]:
                    self._cache.pop(k, None)
            self._cache[cid] = arr
        return arr

    def _fetch_chunks_map(
        self, cids: list[tuple[int, int, int]], max_workers: int
    ) -> dict[tuple[int, int, int], UInt8Array]:
        """Fetch all ``cids`` in parallel and return a complete local map immune to eviction."""
        result: dict[tuple[int, int, int], UInt8Array] = {}
        missing: list[tuple[int, int, int]] = []
        with self._lock:
            for c in cids:
                hit = self._cache.get(c)
                if hit is not None:
                    result[c] = hit
                else:
                    missing.append(c)
        if not missing:
            return result
        n_w = min(max(1, max_workers), len(missing), 32)
        if n_w <= 1:
            for c in missing:
                result[c] = self._fetch_chunk(c)
            return result
        with ThreadPoolExecutor(max_workers=n_w) as ex:
            fetched = list(ex.map(self._fetch_chunk, missing))
        for c, arr in zip(missing, fetched, strict=True):
            result[c] = arr
        return result

    def _prefetch_chunks(
        self, cids: list[tuple[int, int, int]], max_workers: int
    ) -> dict[tuple[int, int, int], UInt8Array]:
        return self._fetch_chunks_map(cids, max_workers)

    def extract_box(
        self,
        origin_zyx: tuple[int, int, int],
        size_zyx: tuple[int, int, int],
        max_workers: int = 24,
    ) -> UInt8Array:
        """Stream a 3D sub-box ``(dz, dy, dx)`` directly into RAM in parallel."""
        z0, y0, x0 = origin_zyx
        dz, dy, dx = size_zyx
        out = np.full((dz, dy, dx), self.meta.fill_value, dtype=np.uint8)
        sz, sy, sx = self.meta.shape
        cz, cy, cx = self.meta.chunks
        zs0, zs1 = max(0, z0), min(sz, z0 + dz)
        ys0, ys1 = max(0, y0), min(sy, y0 + dy)
        xs0, xs1 = max(0, x0), min(sx, x0 + dx)
        if zs1 <= zs0 or ys1 <= ys0 or xs1 <= xs0:
            return out
        cids = [
            (iz, iy, ix)
            for iz in range(zs0 // cz, (zs1 - 1) // cz + 1)
            for iy in range(ys0 // cy, (ys1 - 1) // cy + 1)
            for ix in range(xs0 // cx, (xs1 - 1) // cx + 1)
        ]
        chunk_map = self._fetch_chunks_map(cids, max_workers=max_workers)
        for iz, iy, ix in cids:
            ch = chunk_map[(iz, iy, ix)]
            az0, az1 = max(zs0, iz * cz), min(zs1, (iz + 1) * cz)
            ay0, ay1 = max(ys0, iy * cy), min(ys1, (iy + 1) * cy)
            ax0, ax1 = max(xs0, ix * cx), min(xs1, (ix + 1) * cx)
            out[az0 - z0 : az1 - z0, ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = ch[
                az0 - iz * cz : az1 - iz * cz,
                ay0 - iy * cy : ay1 - iy * cy,
                ax0 - ix * cx : ax1 - ix * cx,
            ]
        return out

    def sample_trilinear(
        self,
        qz: Float64Array,
        qy: Float64Array,
        qx: Float64Array,
        max_workers: int = 32,
    ) -> Float64Array:
        """Trilinearly sample arbitrary 3D points fetching ONLY touched chunks."""
        return sample_trilinear_sparse_chunks(
            self._fetch_chunk,
            self._prefetch_chunks,
            self.meta.shape,
            self.meta.chunks,
            qz,
            qy,
            qx,
            max_workers=max_workers,
        )


def _gather_chunk_values(
    chunk_map: Mapping[tuple[int, int, int], UInt8Array],
    shape_zyx: tuple[int, int, int],
    chunks_zyx: tuple[int, int, int],
    zz: np.ndarray,
    yy: np.ndarray,
    xx: np.ndarray,
) -> Float64Array:
    _, sy, sx = shape_zyx
    cz, cy, cx = chunks_zyx
    out_v = np.empty(zz.size, dtype=np.float64)
    c_z, c_y, c_x = zz // cz, yy // cy, xx // cx
    l_z, l_y, l_x = zz - c_z * cz, yy - c_y * cy, xx - c_x * cx
    stride_y = (sx + cx - 1) // cx + 1
    stride_z = ((sy + cy - 1) // cy + 1) * stride_y
    keys = c_z * stride_z + c_y * stride_y + c_x
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    cuts = np.flatnonzero(np.diff(s_keys)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [order.size]))
    for s_i, e_i in zip(starts.tolist(), ends.tolist(), strict=True):
        grp = order[s_i:e_i]
        k0 = int(grp[0])
        ch = chunk_map[(int(c_z[k0]), int(c_y[k0]), int(c_x[k0]))]
        out_v[grp] = ch[l_z[grp], l_y[grp], l_x[grp]]
    return out_v


def _collect_touched_chunk_ids(
    cz0: np.ndarray,
    cy0: np.ndarray,
    cx0: np.ndarray,
    cz1: np.ndarray,
    cy1: np.ndarray,
    cx1: np.ndarray,
    sy: int,
    sx: int,
    cy: int,
    cx: int,
) -> list[tuple[int, int, int]]:
    """Find all unique 3D chunk IDs touched by 8 trilinear corners via fast 1D packed keys."""
    ny_c = (sy + cy - 1) // cy + 1
    nx_c = (sx + cx - 1) // cx + 1
    stride_z = ny_c * nx_c
    # Fast 1D packed key: (base_chunk_key << 3) | (dz<<2 | dy<<1 | dx) takes O(N) & tiny RAM!
    base_k = cz0 * stride_z + cy0 * nx_c + cx0
    flags = (
        ((cz1 != cz0).astype(np.int64) << 2)
        | ((cy1 != cy0).astype(np.int64) << 1)
        | ((cx1 != cx0).astype(np.int64))
    )
    uniq_packed = np.unique((base_k << 3) | flags)
    cid_set: set[tuple[int, int, int]] = set()
    for val in uniq_packed.tolist():
        fl = int(val) & 7
        bk = int(val) >> 3
        iz = bk // stride_z
        rem = bk - iz * stride_z
        iy = rem // nx_c
        ix = rem - iy * nx_c
        dzs = (0, 1) if (fl & 4) else (0,)
        dys = (0, 1) if (fl & 2) else (0,)
        dxs = (0, 1) if (fl & 1) else (0,)
        for dz in dzs:
            for dy in dys:
                for dx in dxs:
                    cid_set.add((iz + dz, iy + dy, ix + dx))
    return sorted(cid_set)


def _eval_interior_trilinear(
    chunk_map: Mapping[tuple[int, int, int], UInt8Array],
    chunks_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    z0: np.ndarray,
    y0: np.ndarray,
    x0: np.ndarray,
    fz: np.ndarray,
    fy: np.ndarray,
    fx: np.ndarray,
) -> Float64Array:
    """One-pass vectorized trilinear interpolation for points strictly interior to one chunk."""
    _, sy, sx = shape_zyx
    cz, cy, cx = chunks_zyx
    ny_c = (sy + cy - 1) // cy + 1
    nx_c = (sx + cx - 1) // cx + 1
    stride_z = ny_c * nx_c
    c_z, c_y, c_x = z0 // cz, y0 // cy, x0 // cx
    l_z, l_y, l_x = z0 - c_z * cz, y0 - c_y * cy, x0 - c_x * cx
    keys = c_z * stride_z + c_y * nx_c + c_x
    order = np.argsort(keys, kind="mergesort")
    s_keys = keys[order]
    cuts = np.flatnonzero(np.diff(s_keys)) + 1
    starts = np.concatenate(([0], cuts))
    ends = np.concatenate((cuts, [order.size]))
    out = np.empty(z0.size, dtype=np.float64)
    for s_i, e_i in zip(starts.tolist(), ends.tolist(), strict=True):
        grp = order[s_i:e_i]
        k0 = int(grp[0])
        ch = chunk_map[(int(c_z[k0]), int(c_y[k0]), int(c_x[k0]))]
        gz, gy, gx = l_z[grp], l_y[grp], l_x[grp]
        gz1 = np.minimum(gz + 1, cz - 1)
        gy1 = np.minimum(gy + 1, cy - 1)
        gx1 = np.minimum(gx + 1, cx - 1)
        wz, wy, wx = fz[grp], fy[grp], fx[grp]
        c00 = ch[gz, gy, gx] * (1.0 - wx) + ch[gz, gy, gx1] * wx
        c01 = ch[gz, gy1, gx] * (1.0 - wx) + ch[gz, gy1, gx1] * wx
        c10 = ch[gz1, gy, gx] * (1.0 - wx) + ch[gz1, gy, gx1] * wx
        c11 = ch[gz1, gy1, gx] * (1.0 - wx) + ch[gz1, gy1, gx1] * wx
        out[grp] = (c00 * (1.0 - wy) + c01 * wy) * (1.0 - wz) + (c10 * (1.0 - wy) + c11 * wy) * wz
    return out


def sample_trilinear_sparse_chunks(
    fetch_chunk: object,
    prefetch_chunks: object,
    shape_zyx: tuple[int, int, int],
    chunks_zyx: tuple[int, int, int],
    qz: Float64Array,
    qy: Float64Array,
    qx: Float64Array,
    max_workers: int = 32,
) -> Float64Array:
    """Trilinearly sample 3D points fetching ONLY touched chunks (zero bounding-box waste)."""
    if qz.size == 0:
        return np.zeros(qz.shape, dtype=np.float64)
    assert callable(fetch_chunk) and callable(prefetch_chunks)
    sz, sy, sx = shape_zyx
    cz, cy, cx = chunks_zyx
    zf = np.clip(qz.ravel(), 0.0, float(sz - 1))
    yf = np.clip(qy.ravel(), 0.0, float(sy - 1))
    xf = np.clip(qx.ravel(), 0.0, float(sx - 1))
    z0 = np.floor(zf).astype(np.int64)
    y0 = np.floor(yf).astype(np.int64)
    x0 = np.floor(xf).astype(np.int64)
    z1 = np.minimum(z0 + 1, sz - 1)
    y1 = np.minimum(y0 + 1, sy - 1)
    x1 = np.minimum(x0 + 1, sx - 1)
    fz, fy, fx = zf - z0, yf - y0, xf - x0

    cz0, cy0, cx0 = z0 // cz, y0 // cy, x0 // cx
    cz1, cy1, cx1 = z1 // cz, y1 // cy, x1 // cx
    cid_list = _collect_touched_chunk_ids(cz0, cy0, cx0, cz1, cy1, cx1, sy, sx, cy, cx)
    pref: object = prefetch_chunks(cid_list, max_workers)
    chunk_map: dict[tuple[int, int, int], UInt8Array] = {}
    if _is_obj_mapping(pref):
        for cid in cid_list:
            ch_obj: object = pref.get(cid)
            if isinstance(ch_obj, np.ndarray):
                chunk_map[cid] = ch_obj
            else:
                fetched: object = fetch_chunk(cid)
                assert isinstance(fetched, np.ndarray)
                chunk_map[cid] = fetched
    else:
        for cid in cid_list:
            ch_obj = fetch_chunk(cid)
            assert isinstance(ch_obj, np.ndarray)
            chunk_map[cid] = ch_obj

    interior = (cz0 == cz1) & (cy0 == cy1) & (cx0 == cx1)
    vals = np.empty(zf.size, dtype=np.float64)
    if bool(np.any(interior)):
        vals[interior] = _eval_interior_trilinear(
            chunk_map,
            chunks_zyx,
            shape_zyx,
            z0[interior],
            y0[interior],
            x0[interior],
            fz[interior],
            fy[interior],
            fx[interior],
        )
    bnd = ~interior
    if bool(np.any(bnd)):
        g = _gather_chunk_values
        bz0, by0, bx0 = z0[bnd], y0[bnd], x0[bnd]
        bz1, by1, bx1 = z1[bnd], y1[bnd], x1[bnd]
        bfz, bfy, bfx = fz[bnd], fy[bnd], fx[bnd]
        vals[bnd] = (
            (1.0 - bfz)
            * (1.0 - bfy)
            * (1.0 - bfx)
            * g(chunk_map, shape_zyx, chunks_zyx, bz0, by0, bx0)
            + (1.0 - bfz) * (1.0 - bfy) * bfx * g(chunk_map, shape_zyx, chunks_zyx, bz0, by0, bx1)
            + (1.0 - bfz) * bfy * (1.0 - bfx) * g(chunk_map, shape_zyx, chunks_zyx, bz0, by1, bx0)
            + (1.0 - bfz) * bfy * bfx * g(chunk_map, shape_zyx, chunks_zyx, bz0, by1, bx1)
            + bfz * (1.0 - bfy) * (1.0 - bfx) * g(chunk_map, shape_zyx, chunks_zyx, bz1, by0, bx0)
            + bfz * (1.0 - bfy) * bfx * g(chunk_map, shape_zyx, chunks_zyx, bz1, by0, bx1)
            + bfz * bfy * (1.0 - bfx) * g(chunk_map, shape_zyx, chunks_zyx, bz1, by1, bx0)
            + bfz * bfy * bfx * g(chunk_map, shape_zyx, chunks_zyx, bz1, by1, bx1)
        )
    return vals.reshape(qz.shape)


# === VC3D .tifxyz I/O, Jacobian audit, normals & slab rendering ===


def encode_tiff_f32(arr: Float32Array) -> bytes:
    """Encode a 2D float32 array as a classic little-endian uncompressed TIFF.

    Examples:
        >>> encode_tiff_f32(np.zeros((2, 3), dtype=np.float32))[:4]
        b'II*\\x00'
    """
    arr_c = np.ascontiguousarray(arr, dtype="<f4")
    h, w = int(arr_c.shape[0]), int(arr_c.shape[1])
    payload = arr_c.tobytes()
    n_tags = 10
    data_off = 8 + 2 + n_tags * 12 + 4
    entries = (
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_off),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, len(payload)),
        (339, 3, 1, 3),
    )
    parts = [struct.pack("<2sHIH", b"II", _TIFF_MAGIC_CLASSIC, 8, n_tags)]
    for tag, typ, cnt, val in entries:
        parts.append(struct.pack("<HHII", tag, typ, cnt, val))
    parts.append(struct.pack("<I", 0))
    parts.append(payload)
    return b"".join(parts)


def decode_tiff_f32(raw_bytes: bytes) -> Float32Array:
    """Decode a classic little-endian uncompressed float32 TIFF written by ``encode_tiff_f32``.

    Examples:
        >>> a = np.array([[1.25, 2.5], [3.75, 5.0]], dtype=np.float32)
        >>> np.allclose(decode_tiff_f32(encode_tiff_f32(a)), a)
        True
    """
    endian = "<" if raw_bytes[:2] == b"II" else ">"
    magic, ifd_off = struct.unpack_from(endian + "HI", raw_bytes, 2)
    assert magic == _TIFF_MAGIC_CLASSIC
    n_ent = int(struct.unpack_from(endian + "H", raw_bytes, ifd_off)[0])
    vals: dict[int, int] = {}
    for i in range(n_ent):
        off = ifd_off + 2 + i * 12
        tag, _, _, val = struct.unpack_from(endian + "HHII", raw_bytes, off)
        vals[int(tag)] = int(val)
    w, h, data_off, nbytes = vals[256], vals[257], vals[273], vals[279]
    arr = np.frombuffer(raw_bytes[data_off : data_off + nbytes], dtype=endian + "f4")
    return np.ascontiguousarray(arr.reshape((h, w)), dtype=np.float32)


def compute_valid_bbox(
    x: Float32Array, y: Float32Array, z: Float32Array
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute tight positive-coordinate bounding box ignoring ``-1.0`` hole sentinels."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x > 0.0) & (y > 0.0) & (z > 0.0)
    if not np.any(ok):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return (
        (float(np.min(x[ok])), float(np.min(y[ok])), float(np.min(z[ok]))),
        (float(np.max(x[ok])), float(np.max(y[ok])), float(np.max(z[ok]))),
    )


def save_tifxyz_to_dir(mesh: TifxyzMesh, out_dir: Path) -> Path:
    """Persist ``mesh`` in native VC3D ``.tifxyz`` folder format.

    Examples:
        >>> import tempfile
        >>> g = np.full((4, 4), 10.0, dtype=np.float32)
        >>> m = TifxyzMesh(g, g, g, (0.25, 0.25), (10., 10., 10.), (10., 10., 10.), "t", 9.362)
        >>> with tempfile.TemporaryDirectory() as td:
        ...     p = save_tifxyz_to_dir(m, Path(td) / "m.tifxyz")
        ...     load_tifxyz_from_dir(p, 9.362).mesh_uuid
        't'
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "x.tif").write_bytes(encode_tiff_f32(mesh.x))
    (out_dir / "y.tif").write_bytes(encode_tiff_f32(mesh.y))
    (out_dir / "z.tif").write_bytes(encode_tiff_f32(mesh.z))
    bmin, bmax = compute_valid_bbox(mesh.x, mesh.y, mesh.z)
    meta: dict[str, object] = {
        "uuid": mesh.mesh_uuid,
        "format": "tifxyz",
        "type": "seg",
        "scale": [float(mesh.scale_uv[0]), float(mesh.scale_uv[1])],
        "bbox": [list(bmin), list(bmax)],
        "voxel_size_um": float(mesh.voxel_size_um),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def load_tifxyz_from_dir(mesh_dir: Path, voxel_um: float) -> TifxyzMesh:
    """Load a local VC3D ``.tifxyz`` directory into a frozen ``TifxyzMesh``."""
    parsed: object = json.loads((mesh_dir / "meta.json").read_text(encoding="utf-8"))
    assert _is_json_dict(parsed)
    sc = parsed.get("scale", [0.25, 0.25])
    assert _is_num_list(sc) and len(sc) == 2
    x = decode_tiff_f32((mesh_dir / "x.tif").read_bytes())
    y = decode_tiff_f32((mesh_dir / "y.tif").read_bytes())
    z = decode_tiff_f32((mesh_dir / "z.tif").read_bytes())
    bmin, bmax = compute_valid_bbox(x, y, z)
    return TifxyzMesh(
        x, y, z, (float(sc[0]), float(sc[1])), bmin, bmax, str(parsed["uuid"]), voxel_um
    )


def pack_tifxyz_bytes(mesh: TifxyzMesh, stride: int = 2) -> dict[str, bytes]:
    """Serialize ``mesh`` into a compact 4-entry VC3D ``.tifxyz`` dict."""
    st = max(1, int(stride))
    x_o = np.ascontiguousarray(mesh.x[::st, ::st], dtype=np.float32)
    y_o = np.ascontiguousarray(mesh.y[::st, ::st], dtype=np.float32)
    z_o = np.ascontiguousarray(mesh.z[::st, ::st], dtype=np.float32)
    bmin, bmax = compute_valid_bbox(x_o, y_o, z_o)
    meta = {
        "uuid": mesh.mesh_uuid,
        "format": "tifxyz",
        "type": "seg",
        "scale": [float(mesh.scale_uv[0]) / float(st), float(mesh.scale_uv[1]) / float(st)],
        "bbox": [list(bmin), list(bmax)],
        "voxel_size_um": float(mesh.voxel_size_um),
    }
    return {
        "x.tif": encode_tiff_f32(x_o),
        "y.tif": encode_tiff_f32(y_o),
        "z.tif": encode_tiff_f32(z_o),
        "meta.json": (json.dumps(meta, indent=2) + "\n").encode("utf-8"),
    }


def compute_mesh_jacobian_metrics(mesh: TifxyzMesh) -> MeshJacobianMetrics:
    """Compute exact FP64 first-fundamental-form stretch, valid area, and quad flip count.

    Examples:
        >>> uu, vv = np.mgrid[0:5, 0:5].astype(np.float32)
        >>> m = TifxyzMesh(vv * 4.0 + 1.0, np.full((5, 5), 10.0, dtype=np.float32),
        ...                uu * 4.0 + 1.0, (0.25, 0.25), (1., 10., 1.), (17., 10., 17.), "m", 9.362)
        >>> jm = compute_mesh_jacobian_metrics(m)
        >>> jm.flipped_face_count == 0 and abs(jm.sigma_max_p95 - 1.0) < 1e-6
        True
    """
    valid = (
        np.isfinite(mesh.x)
        & np.isfinite(mesh.y)
        & np.isfinite(mesh.z)
        & (mesh.x > 0.0)
        & (mesh.y > 0.0)
        & (mesh.z > 0.0)
    )
    q_ok = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    n_q = int(np.count_nonzero(q_ok))
    if n_q == 0:
        return MeshJacobianMetrics(
            (int(mesh.x.shape[0]), int(mesh.x.shape[1])),
            int(np.count_nonzero(valid)),
            0,
            0,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
    x64 = mesh.x.astype(np.float64)
    y64 = mesh.y.astype(np.float64)
    z64 = mesh.z.astype(np.float64)
    p00 = np.stack((x64[:-1, :-1], y64[:-1, :-1], z64[:-1, :-1]), axis=-1)
    p10 = np.stack((x64[1:, :-1], y64[1:, :-1], z64[1:, :-1]), axis=-1)
    p01 = np.stack((x64[:-1, 1:], y64[:-1, 1:], z64[:-1, 1:]), axis=-1)
    p11 = np.stack((x64[1:, 1:], y64[1:, 1:], z64[1:, 1:]), axis=-1)
    step_u = 1.0 / max(mesh.scale_uv[0], _EPS)
    step_v = 1.0 / max(mesh.scale_uv[1], _EPS)
    du = 0.5 * ((p10 - p00) + (p11 - p01)) / step_u
    dv = 0.5 * ((p01 - p00) + (p11 - p10)) / step_v
    e_v = np.sum(du * du, axis=-1)[q_ok]
    f_v = np.sum(du * dv, axis=-1)[q_ok]
    g_v = np.sum(dv * dv, axis=-1)[q_ok]
    tr = e_v + g_v
    disc = np.sqrt(np.maximum(0.0, (e_v - g_v) ** 2 + 4.0 * f_v * f_v))
    s_max = np.sqrt(np.maximum(0.0, 0.5 * (tr + disc)))
    s_min = np.sqrt(np.maximum(0.0, 0.5 * (tr - disc)))

    n1 = np.cross(p01 - p00, p10 - p00)
    n2 = np.cross(p10 - p11, p01 - p11)
    a1 = np.linalg.norm(n1, axis=-1)
    a2 = np.linalg.norm(n2, axis=-1)
    collapsed = q_ok & ((a1 <= _EPS) | (a2 <= _EPS))
    # Also check consistent orientation with neighbors along u/v to catch global fold-backs.
    n_avg = n1 + n2
    n_norm = np.linalg.norm(n_avg, axis=-1, keepdims=True)
    n_unit = n_avg / np.maximum(n_norm, _EPS)
    ref_n = np.median(n_unit[q_ok & (~collapsed)], axis=0)
    local_flip = q_ok & (~collapsed) & (np.sum(n1 * n2, axis=-1) <= 0.0)
    adj_flip_v = (
        q_ok[:, :-1]
        & q_ok[:, 1:]
        & (~collapsed[:, :-1])
        & (~collapsed[:, 1:])
        & (np.sum(n_unit[:, :-1] * n_unit[:, 1:], axis=-1) <= 0.0)
    )
    _ = ref_n
    n_flip = int(np.count_nonzero(local_flip)) + int(np.count_nonzero(adj_flip_v))
    area_vox2 = float(np.sum(0.5 * (a1[q_ok] + a2[q_ok])))
    vox_mm = mesh.voxel_size_um * 1e-3
    # Physical width (mean arc length along v) and height (mean arc length along u).
    dv_len = np.linalg.norm(p01 - p00, axis=-1)
    du_len = np.linalg.norm(p10 - p00, axis=-1)
    width_mm = float(np.mean(np.sum(np.where(q_ok, dv_len, 0.0), axis=1))) * vox_mm
    height_mm = float(np.mean(np.sum(np.where(q_ok, du_len, 0.0), axis=0))) * vox_mm
    return MeshJacobianMetrics(
        grid_hw=(int(mesh.x.shape[0]), int(mesh.x.shape[1])),
        valid_vertex_count=int(np.count_nonzero(valid)),
        valid_quad_count=n_q,
        collapsed_face_count=int(np.count_nonzero(collapsed)),
        flipped_face_count=n_flip,
        valid_area_cm2=area_vox2 * (vox_mm * 0.1) ** 2,
        width_mm=width_mm,
        height_mm=height_mm,
        sigma_min_p05=float(np.percentile(s_min, 5.0)),
        sigma_max_p95=float(np.percentile(s_max, 95.0)),
    )


def compute_mesh_unit_normals_zyx(
    mesh: TifxyzMesh,
) -> tuple[Float64Array, Float64Array, Float64Array]:
    """Compute smooth unit surface normals ``(nz, ny, nx)`` on the mesh grid."""
    x64 = mesh.x.astype(np.float64)
    y64 = mesh.y.astype(np.float64)
    z64 = mesh.z.astype(np.float64)
    dx_u, dx_v = np.gradient(x64)
    dy_u, dy_v = np.gradient(y64)
    dz_u, dz_v = np.gradient(z64)
    tu = np.stack((dz_u, dy_u, dx_u), axis=-1)
    tv = np.stack((dz_v, dy_v, dx_v), axis=-1)
    n = np.cross(tu, tv)
    mag = np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), _EPS)
    n_u = n / mag
    return n_u[:, :, 0], n_u[:, :, 1], n_u[:, :, 2]


def render_slab_around_mesh(
    mesh: TifxyzMesh,
    ct_sampler: VolumeSampler,
    offsets_vox: Sequence[float],
    *,
    render_step_vox: float = 1.0,
    orient_inward_center_yx: tuple[float, float] | None = None,
    max_workers: int = 24,
) -> tuple[UInt8Array, BoolArray]:
    """Render a thick normal-extruded CT slab ``(D, H, W)`` around ``mesh`` in RAM."""
    gu, gv = mesh.x.shape
    step_u = 1.0 / max(mesh.scale_uv[0], _EPS)
    step_v = 1.0 / max(mesh.scale_uv[1], _EPS)
    out_h = max(2, int(round((gu - 1) * step_u / render_step_vox)) + 1)
    out_w = max(2, int(round((gv - 1) * step_v / render_step_vox)) + 1)

    uu = np.linspace(0.0, float(gu - 1), out_h, dtype=np.float64)
    vv = np.linspace(0.0, float(gv - 1), out_w, dtype=np.float64)
    ug, vg = np.meshgrid(uu, vv, indexing="ij")
    coords = np.stack((ug.ravel(), vg.ravel()), axis=0)
    z_m = map_coordinates(mesh.z.astype(np.float64), coords, order=1, mode="nearest").reshape(
        out_h, out_w
    )
    y_m = map_coordinates(mesh.y.astype(np.float64), coords, order=1, mode="nearest").reshape(
        out_h, out_w
    )
    x_m = map_coordinates(mesh.x.astype(np.float64), coords, order=1, mode="nearest").reshape(
        out_h, out_w
    )
    nz_g, ny_g, nx_g = compute_mesh_unit_normals_zyx(mesh)
    nz = map_coordinates(nz_g, coords, order=1, mode="nearest").reshape(out_h, out_w)
    ny = map_coordinates(ny_g, coords, order=1, mode="nearest").reshape(out_h, out_w)
    nx = map_coordinates(nx_g, coords, order=1, mode="nearest").reshape(out_h, out_w)
    nmag = np.maximum(np.sqrt(nz * nz + ny * ny + nx * nx), _EPS)
    nz, ny, nx = nz / nmag, ny / nmag, nx / nmag
    if orient_inward_center_yx is not None:
        cy, cx = orient_inward_center_yx
        inward_dot = float(np.median((cy - y_m) * ny + (cx - x_m) * nx))
        if inward_dot < 0.0:
            nz, ny, nx = -nz, -ny, -nx

    offs = np.asarray(offsets_vox, dtype=np.float64)
    d_sz = int(offs.size)
    slab = np.zeros((d_sz, out_h, out_w), dtype=np.uint8)
    # Process in 128-row Z-chunk strips so sparse chunk sampling hits each chunk once.
    strip_h = 128
    for r0 in range(0, out_h, strip_h):
        r1 = min(out_h, r0 + strip_h)
        qz = z_m[None, r0:r1, :] + offs[:, None, None] * nz[None, r0:r1, :]
        qy = y_m[None, r0:r1, :] + offs[:, None, None] * ny[None, r0:r1, :]
        qx = x_m[None, r0:r1, :] + offs[:, None, None] * nx[None, r0:r1, :]
        vals = ct_sampler.sample_trilinear(qz, qy, qx, max_workers=max_workers)
        slab[:, r0:r1, :] = np.clip(np.rint(vals), 0.0, 255.0).astype(np.uint8)
    valid = (x_m > 0.0) & (y_m > 0.0) & (z_m > 0.0)
    return slab, valid.astype(np.bool_, copy=False)


def audit_slab_ct_tilt(
    slab_dhw: UInt8Array,
    valid_hw: BoolArray,
    cell_px: int = 96,
    *,
    step_hw_vox: float = 1.0,
) -> CtTiltMetrics:
    """Measure 3D structure-tensor lamina tilt and CT ridge adherence on a rendered slab."""
    d_sz, h_sz, w_sz = slab_dhw.shape
    sig_hw = max(0.8, 2.5 / max(step_hw_vox, 1.0))
    sm = gaussian_filter(slab_dhw.astype(np.float64), sigma=(1.0, sig_hw, sig_hw))
    gz, gy, gx = (
        np.asarray(g, dtype=np.float64)
        for g in np.gradient(sm, 1.0, float(step_hw_vox), float(step_hw_vox))
    )
    mid = d_sz // 2
    z_lo, z_hi = max(1, mid - 5), min(d_sz - 1, mid + 6)
    r_lo, r_hi = max(0, mid - 4), min(d_sz, mid + 5)
    eff = min(cell_px, max(32, min(h_sz, w_sz) // 2))
    tilts: list[float] = []
    offs: list[float] = []
    for r in range(0, h_sz - eff + 1, eff):
        for c in range(0, w_sz - eff + 1, eff):
            vm = valid_hw[r : r + eff, c : c + eff]
            if float(np.mean(vm)) < 0.70:
                continue
            if float(np.mean(sm[z_lo:z_hi, r : r + eff, c : c + eff] > 10.0)) < 0.25:
                continue
            vz = gz[z_lo:z_hi, r : r + eff, c : c + eff][:, vm]
            vy = gy[z_lo:z_hi, r : r + eff, c : c + eff][:, vm]
            vx = gx[z_lo:z_hi, r : r + eff, c : c + eff][:, vm]
            mat = np.array(
                [
                    [float(np.mean(vz * vz)), float(np.mean(vz * vy)), float(np.mean(vz * vx))],
                    [float(np.mean(vz * vy)), float(np.mean(vy * vy)), float(np.mean(vy * vx))],
                    [float(np.mean(vz * vx)), float(np.mean(vy * vx)), float(np.mean(vx * vx))],
                ],
                dtype=np.float64,
            )
            _, vecs = np.linalg.eigh(mat)
            tilts.append(math.degrees(math.acos(min(1.0, abs(float(vecs[0, 2]))))))
            prof = np.mean(sm[r_lo:r_hi, r : r + eff, c : c + eff][:, vm], axis=1)
            offs.append(abs(float(int(np.argmax(prof)) - (mid - r_lo))))
    if not tilts:
        return CtTiltMetrics(0, 90.0, 90.0, 4.0)
    t_arr = np.asarray(tilts, dtype=np.float64)
    return CtTiltMetrics(
        n_material_sites=len(tilts),
        median_tilt_deg=float(np.median(t_arr)),
        p90_tilt_deg=float(np.percentile(t_arr, 90.0)),
        median_abs_ridge_offset_vox=float(np.median(offs)),
    )


# === Baseline Lasagna crease-clipped single-sheet tracer ===


def _decode_signed_u8(arr: UInt8Array) -> Float64Array:
    return (arr.astype(np.float64) - 127.5) / 127.5


def _sample_bilinear_2d(arr: Float64Array, y: float, x: float) -> float:
    h, w = arr.shape
    yc = min(max(y, 0.0), float(h - 1))
    xc = min(max(x, 0.0), float(w - 1))
    y0, x0 = int(math.floor(yc)), int(math.floor(xc))
    y1, x1 = min(y0 + 1, h - 1), min(x0 + 1, w - 1)
    fy, fx = yc - float(y0), xc - float(x0)
    return float(
        arr[y0, x0] * (1.0 - fy) * (1.0 - fx)
        + arr[y0, x1] * (1.0 - fy) * fx
        + arr[y1, x0] * fy * (1.0 - fx)
        + arr[y1, x1] * fy * fx
    )


def _step_lasagna_once(
    cos2: Float64Array,
    nem_c2: Float64Array,
    nem_s2: Float64Array,
    py: float,
    px: float,
    ty: float,
    tx: float,
) -> tuple[float, float, float, float, float] | None:
    c2 = _sample_bilinear_2d(nem_c2, py, px)
    s2 = _sample_bilinear_2d(nem_s2, py, px)
    if math.hypot(c2, s2) < 0.12:
        return None
    ang = 0.5 * math.atan2(s2, c2)
    ny, nx = math.sin(ang), math.cos(ang)
    cty, ctx = -nx, ny
    dot = float(cty * ty + ctx * tx)
    if dot < 0.0:
        cty, ctx, dot = -cty, -ctx, -dot
    if dot < 0.62:
        return None
    ny_step, nx_step = py + cty, px + ctx
    offs = np.linspace(-2.0, 2.0, 9, dtype=np.float64)
    vals = np.array(
        [_sample_bilinear_2d(cos2, ny_step + float(o) * ny, nx_step + float(o) * nx) for o in offs]
    )
    k = int(np.argmax(vals))
    sy = ny_step + float(offs[k]) * ny
    sx = nx_step + float(offs[k]) * nx
    return sy, sx, float(vals[k]), cty, ctx


def _march_lasagna_dir(
    cos2: Float64Array,
    nem_c2: Float64Array,
    nem_s2: Float64Array,
    interior: BoolArray,
    start_yx: tuple[float, float],
    init_t: tuple[float, float],
    max_steps: int,
) -> list[tuple[float, float]]:
    h2, w2 = cos2.shape
    py, px = float(start_yx[0]), float(start_yx[1])
    ty, tx = float(init_t[0]), float(init_t[1])
    pts: list[tuple[float, float]] = []
    weak = 0
    for _ in range(max_steps):
        if not (8.0 <= py < float(h2 - 8) and 8.0 <= px < float(w2 - 8)):
            break
        if not bool(interior[int(round(py)), int(round(px))]):
            break
        step = _step_lasagna_once(cos2, nem_c2, nem_s2, py, px, ty, tx)
        if step is None:
            break
        sy, sx, pk, _, _ = step
        weak = (weak + 1) if pk < 0.02 else 0
        if weak > 14 or (len(pts) > 45 and math.hypot(sy - start_yx[0], sx - start_yx[1]) < 12.0):
            break
        smag: float = max(math.hypot(sy - py, sx - px), _EPS)
        nty: float = 0.35 * ty + 0.65 * (sy - py) / smag
        ntx: float = 0.35 * tx + 0.65 * (sx - px) / smag
        tmag: float = max(math.hypot(nty, ntx), _EPS)
        py, px, ty, tx = float(sy), float(sx), nty / tmag, ntx / tmag
        pts.append((py, px))
    return pts[:-weak] if weak > 0 else pts


def _trim_lasagna_at_crease(
    pts_l0: Float64Array,
    anc: int,
    step_mm: float,
    cos_prof: Float64Array,
    max_bend_1mm_deg: float = 42.0,
) -> Float64Array:
    """Exact baseline Lasagna sharp-crease & low-cos clipping rule (42 deg/mm)."""
    n = int(pts_l0.shape[0])
    w1 = max(6, int(round(1.0 / max(step_mm, 1e-4))))
    if n < 2 * w1 + 4:
        return pts_l0
    dy = np.gradient(gaussian_filter1d(pts_l0[:, 0], sigma=2.5, mode="nearest"))
    dx = np.gradient(gaussian_filter1d(pts_l0[:, 1], sigma=2.5, mode="nearest"))
    ang = np.unwrap(np.arctan2(dx, dy))
    lim = math.radians(max_bend_1mm_deg)
    lo, hi = 0, n
    low_run = 0
    for i in range(anc, w1 - 1, -1):
        low_run = (low_run + 1) if float(cos_prof[i]) < -0.02 else 0
        if low_run >= 12 or abs(float(ang[i - w1] - ang[i])) > lim:
            lo = i
            break
    low_run = 0
    for i in range(anc, n - w1):
        low_run = (low_run + 1) if float(cos_prof[i]) < -0.02 else 0
        if low_run >= 12 or abs(float(ang[i + w1] - ang[i])) > lim:
            hi = i + 1
            break
    return pts_l0[lo:hi].copy() if (hi - lo) >= 24 else pts_l0


def trace_baseline_lasagna_surface(
    ct2_mid_yx: UInt8Array,
    cos2_r: VolumeSampler,
    nx2_mid_yx: UInt8Array,
    ny2_mid_yx: UInt8Array,
    z_l0_coords: Float64Array,
    bbox_y0x0_l2: tuple[int, int],
    seed_yx_l0: tuple[float, float],
    voxel_um_l0: float,
    mesh_uuid: str,
) -> TifxyzMesh | None:
    """Trace a baseline crease-clipped Lasagna surface across the exact same ~2.5 cm Z-section.

    Streams ONLY 1 single mid-slice of ``nx/ny/cos`` and uses sparse chunk sampling along
    the 1D traced curve across Z (zero full-scroll 32^3 chunk storms).
    """
    n_z = int(z_l0_coords.size)
    mid_z = n_z // 2
    by0, bx0 = bbox_y0x0_l2
    h2, w2 = ct2_mid_yx.shape
    pap = ct2_mid_yx > 28
    dist = distance_transform_edt(binary_fill_holes(pap))
    interior = (dist >= 4.0) & pap

    z2_mid = min(cos2_r.shape[0] - 1, max(0, int(round(float(z_l0_coords[mid_z]) * 0.25))))
    cos_m_u8 = cos2_r.extract_box((z2_mid, by0, bx0), (1, h2, w2), max_workers=24)[0]
    cos_m = gaussian_filter(_decode_signed_u8(cos_m_u8), sigma=0.5)
    nx_m = _decode_signed_u8(nx2_mid_yx)
    ny_m = _decode_signed_u8(ny2_mid_yx)
    nem_c = gaussian_filter(nx_m * nx_m - ny_m * ny_m, sigma=2.5)
    nem_s = gaussian_filter(2.0 * nx_m * ny_m, sigma=2.5)

    sy2 = seed_yx_l0[0] * 0.25 - float(by0)
    sx2 = seed_yx_l0[1] * 0.25 - float(bx0)
    c2 = _sample_bilinear_2d(nem_c, sy2, sx2)
    s2 = _sample_bilinear_2d(nem_s, sy2, sx2)
    if math.hypot(c2, s2) < 0.08:
        return None
    ang0 = 0.5 * math.atan2(s2, c2)
    ny0, nx0 = math.sin(ang0), math.cos(ang0)
    # Give baseline Lasagna its fairest starting ridge peak within +-3 L2 vox along normal.
    sn_offs = np.linspace(-3.0, 3.0, 13, dtype=np.float64)
    sn_vals = np.array(
        [_sample_bilinear_2d(cos_m, sy2 + float(o) * ny0, sx2 + float(o) * nx0) for o in sn_offs]
    )
    best_sn = float(sn_offs[int(np.argmax(sn_vals))])
    sy2, sx2 = sy2 + best_sn * ny0, sx2 + best_sn * nx0
    t0 = (-nx0, ny0)
    fwd = _march_lasagna_dir(cos_m, nem_c, nem_s, interior, (sy2, sx2), t0, 500)
    bwd = _march_lasagna_dir(cos_m, nem_c, nem_s, interior, (sy2, sx2), (-t0[0], -t0[1]), 500)
    bwd.reverse()
    full_l2 = bwd + [(sy2, sx2)] + fwd
    if len(full_l2) < 20:
        return None
    pts_l0 = (np.asarray(full_l2, dtype=np.float64) + np.array([[by0, bx0]])) * 4.0
    seg = np.hypot(np.diff(pts_l0[:, 0]), np.diff(pts_l0[:, 1]))
    scum = np.concatenate(([0.0], np.cumsum(seg)))
    tot = float(scum[-1])
    n_v = max(8, int(math.floor(tot / 4.0)) + 1)
    s_new = np.linspace(0.0, float(n_v - 1) * 4.0, n_v)
    curve_l0 = np.column_stack(
        (np.interp(s_new, scum, pts_l0[:, 0]), np.interp(s_new, scum, pts_l0[:, 1]))
    )
    anc = int(np.argmin(np.hypot(curve_l0[:, 0] - seed_yx_l0[0], curve_l0[:, 1] - seed_yx_l0[1])))
    cos_p = map_coordinates(
        cos_m,
        [curve_l0[:, 0] * 0.25 - float(by0), curve_l0[:, 1] * 0.25 - float(bx0)],
        order=1,
        mode="nearest",
    )
    clipped = _trim_lasagna_at_crease(curve_l0, anc, 4.0 * voxel_um_l0 / 1000.0, cos_p)
    n_cols = int(clipped.shape[0])
    # Propagate slice-by-slice in Z using sparse chunk sampling strictly along the 1D curve!
    y_grid = np.zeros((n_z, n_cols), dtype=np.float64)
    x_grid = np.zeros((n_z, n_cols), dtype=np.float64)
    y_grid[mid_z] = clipped[:, 0]
    x_grid[mid_z] = clipped[:, 1]
    offs = np.linspace(-2.5, 2.5, 11, dtype=np.float64)
    for direction in (-1, 1):
        cur_y, cur_x = clipped[:, 0].copy(), clipped[:, 1].copy()
        rng_z = range(mid_z - 1, -1, -1) if direction < 0 else range(mid_z + 1, n_z)
        for zi in rng_z:
            dy_c = np.gradient(cur_y)
            dx_c = np.gradient(cur_x)
            nrm = np.maximum(np.hypot(dy_c, dx_c), _EPS)
            ny_c, nx_c = dx_c / nrm, -dy_c / nrm
            qz = np.full((n_cols, 11), float(z_l0_coords[zi]) * 0.25, dtype=np.float64)
            qy = (cur_y[:, None] * 0.25) + offs[None, :] * ny_c[:, None]
            qx = (cur_x[:, None] * 0.25) + offs[None, :] * nx_c[:, None]
            vals = (cos2_r.sample_trilinear(qz, qy, qx, max_workers=16) - 127.5) / 127.5
            best_d = offs[np.argmax(vals, axis=1)] * 4.0
            cur_y = gaussian_filter1d(cur_y + best_d * ny_c, sigma=2.0, mode="nearest")
            cur_x = gaussian_filter1d(cur_x + best_d * nx_c, sigma=2.0, mode="nearest")
            y_grid[zi] = cur_y
            x_grid[zi] = cur_x

    z_span = float(z_l0_coords[-1] - z_l0_coords[0])
    n_u = max(8, int(round(z_span / 4.0)) + 1)
    z_u = np.linspace(float(z_l0_coords[0]), float(z_l0_coords[-1]), n_u)
    x_out = np.empty((n_u, n_cols), dtype=np.float32)
    y_out = np.empty((n_u, n_cols), dtype=np.float32)
    z_out = np.repeat(z_u[:, None].astype(np.float32), n_cols, axis=1)
    for j in range(n_cols):
        y_out[:, j] = np.interp(z_u, z_l0_coords, y_grid[:, j]).astype(np.float32)
        x_out[:, j] = np.interp(z_u, z_l0_coords, x_grid[:, j]).astype(np.float32)
    bmin, bmax = compute_valid_bbox(x_out, y_out, z_out)
    return TifxyzMesh(x_out, y_out, z_out, (0.25, 0.25), bmin, bmax, mesh_uuid, voxel_um_l0)
