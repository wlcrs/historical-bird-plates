"""Remove book-gutter and edge scanning shadows from historical bird plates.

    python3 tools/deshade.py input.jpg output.webp        # deshade one image
    python3 tools/deshade.py --in-place img/*.webp        # deshade files in place (only if shaded)
    python3 tools/deshade.py --check site/public/img/     # report shaded images without modifying

Bound folios scanned on flatbed or overhead cradles often carry a smooth, low-chroma shadow
along the spine edge (right on verso leaves, left on recto leaves, or top/bottom on landscape
plates rotated 90 degrees). Where the shadow bleeds into the illustration, a uniform crop cannot
remove it.

For each edge, this tool estimates the paper tone in an interior reference band (12%-22% from the
edge) and tracks the paper tone across the outer 12% margin using a 2D strip grid that tolerates
both illustration ink and slight page tilt. When an edge shows a full-length, low-chroma shadow
relative to the interior paper, it divides the affected band by the estimated illumination field
(restoring the shadowed edge to the interior paper tone while lifting any overlapping illustration
proportionally). Clean plates, cream-paper plates without edge shading, and plates where only
part of the edge is covered by artwork are left untouched.

Needs only Pillow; imports cleanly without it so CI can run without optional dependencies.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image, ImageChops
except ImportError:  # CI runs without Pillow
    Image = None
    ImageChops = None

MAX_BAND_FRAC = 0.12     # maximum shadow width as a fraction of the perpendicular dimension
REF_BAND_FRAC = 0.10     # interior paper reference band width (immediately inside MAX_BAND_FRAC)
OUTER_CHECK_FRAC = 0.04  # outer zone checked for edge shadow presence
MIN_PAPER_LUM = 165.0    # minimum luminance for interior reference to count as paper
MAX_PAPER_CHROMA = 55    # maximum RGB channel spread for interior reference paper
MAX_SHADOW_CHROMA = 65   # maximum RGB channel spread for shadowed paper
MIN_SHADOW_DROP = 6.0    # minimum luminance drop near the edge to trigger correction
CLEAR_TOL = 1.5          # luminance difference below which the shadow has faded into paper
CLEAR_RUN = 5            # consecutive clear columns that mark the inner boundary of the shadow
MAX_GAIN = 3.0           # upper cap on multiplicative gain to avoid amplifying noise
N_CHECK_SEGS = 6         # segments along the edge used to verify full-length shadow presence
N_GRID_BANDS = 32        # strips along the edge used to track slight page tilt or curvature
STRIP_LEN = 256          # downsampled length along the edge for background estimation
EDGE_CRISP_PX = 6        # outer columns kept unsmoothed so sharp binding creases don't linger
MIN_DIM = 64             # minimum image dimension in pixels

SIDES = ("right", "left", "bottom", "top")
IMAGE_EXTS = {".webp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _lum(rgb: tuple[float, float, float]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _paper_rgb_slice(
    raw: bytes, stride: int, x: int, y0: int, y1: int, lo_frac: float = 0.85, hi_frac: float = 0.95
) -> tuple[int, int, int]:
    """Estimate paper RGB in column x, rows [y0, y1) as median of the [lo_frac, hi_frac] luminance slice."""
    pixels = []
    off = x * 3
    for y in range(y0, y1):
        i = y * stride + off
        r, g, b = raw[i], raw[i + 1], raw[i + 2]
        pixels.append((0.299 * r + 0.587 * g + 0.114 * b, r, g, b))
    pixels.sort(key=lambda t: t[0])
    n_all = len(pixels)
    lo = int(n_all * lo_frac)
    hi = max(lo + 1, int(n_all * hi_frac))
    sub = pixels[lo:hi]
    n = len(sub)
    rs = sorted(t[1] for t in sub)
    gs = sorted(t[2] for t in sub)
    bs = sorted(t[3] for t in sub)
    return (rs[n // 2], gs[n // 2], bs[n // 2])


def _crop_edge_strip(im: Image.Image, side: str, depth: int) -> Image.Image:
    """Crop the outer `depth` pixels of `side` and orient so the edge lies on the right."""
    w, h = im.size
    if side == "right":
        return im.crop((w - depth, 0, w, h))
    if side == "left":
        return im.crop((0, 0, depth, h)).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if side == "bottom":
        return im.crop((0, h - depth, w, h)).transpose(Image.Transpose.TRANSPOSE)
    if side == "top":
        return im.crop((0, 0, w, depth)).transpose(Image.Transpose.TRANSPOSE).transpose(
            Image.Transpose.FLIP_LEFT_RIGHT
        )
    raise ValueError(f"unknown side: {side}")


def _paste_edge_band(im: Image.Image, side: str, band: Image.Image) -> None:
    """Paste an edge-on-right `band` back onto `side` of `im` in place."""
    w, h = im.size
    bw = band.size[0]
    if side == "right":
        im.paste(band, (w - bw, 0))
    elif side == "left":
        im.paste(band.transpose(Image.Transpose.FLIP_LEFT_RIGHT), (0, 0))
    elif side == "bottom":
        im.paste(band.transpose(Image.Transpose.TRANSPOSE), (0, h - bw))
    elif side == "top":
        im.paste(
            band.transpose(Image.Transpose.FLIP_LEFT_RIGHT).transpose(Image.Transpose.TRANSPOSE),
            (0, 0),
        )
    else:
        raise ValueError(f"unknown side: {side}")


def _detect_side(im: Image.Image, side: str) -> tuple[Image.Image, dict] | None:
    """Detect and correct a gutter shadow on `side`, returning `(corrected_band, info)` or None.

    The returned `corrected_band` is oriented with the edge on the right, ready for `_paste_edge_band`.
    """
    w, h = im.size
    perp = w if side in ("left", "right") else h
    para = h if side in ("left", "right") else w
    if perp < MIN_DIM or para < MIN_DIM:
        return None

    max_band = max(8, int(perp * MAX_BAND_FRAC))
    ref_band = max(8, int(perp * REF_BAND_FRAC))
    total_w = min(perp, max_band + ref_band)
    if total_w <= ref_band:
        return None

    strip_full = _crop_edge_strip(im, side, total_w)
    strip_h = min(para, STRIP_LEN)
    strip = strip_full.resize((total_w, strip_h), Image.Resampling.BILINEAR)
    raw = strip.tobytes()
    stride = total_w * 3

    col_rgb = [_paper_rgb_slice(raw, stride, x, 0, strip_h) for x in range(total_w)]
    ref_cols = col_rgb[:ref_band]
    ref_r = sorted(c[0] for c in ref_cols)[len(ref_cols) // 2]
    ref_g = sorted(c[1] for c in ref_cols)[len(ref_cols) // 2]
    ref_b = sorted(c[2] for c in ref_cols)[len(ref_cols) // 2]
    ref_rgb = (ref_r, ref_g, ref_b)
    ref_lum = _lum(ref_rgb)

    if ref_lum < MIN_PAPER_LUM or (max(ref_rgb) - min(ref_rgb)) > MAX_PAPER_CHROMA:
        return None

    outer_n = max(4, int(perp * OUTER_CHECK_FRAC))
    edge_lums = [_lum(c) for c in col_rgb[total_w - outer_n:]]
    min_edge_lum = min(edge_lums)
    max_drop = ref_lum - min_edge_lum
    if max_drop < MIN_SHADOW_DROP:
        return None

    darkest_x = total_w - outer_n + edge_lums.index(min_edge_lum)
    dark_rgb = col_rgb[darkest_x]
    if (max(dark_rgb) - min(dark_rgb)) > MAX_SHADOW_CHROMA:
        return None

    # Verify the shadow spans nearly the full length of the edge (rejects artwork touching one part).
    seg_h = strip_h // N_CHECK_SEGS
    seg_darkened = 0
    top_dark = False
    bot_dark = False
    thresh = max(3.0, 0.30 * max_drop)
    x0_chk = max(0, darkest_x - 2)
    x1_chk = min(total_w, darkest_x + 3)
    for s in range(N_CHECK_SEGS):
        y0 = s * seg_h
        y1 = strip_h if s == N_CHECK_SEGS - 1 else (s + 1) * seg_h
        lums = []
        for y in range(y0, y1):
            row_off = y * stride
            for xx in range(x0_chk, x1_chk):
                i = row_off + xx * 3
                lums.append(0.299 * raw[i] + 0.587 * raw[i + 1] + 0.114 * raw[i + 2])
        lums.sort()
        p85 = lums[int(len(lums) * 0.85)]
        if ref_lum - p85 >= thresh:
            seg_darkened += 1
            if s < 2:
                top_dark = True
            if s >= N_CHECK_SEGS - 2:
                bot_dark = True
    if seg_darkened < N_CHECK_SEGS - 1 or not (top_dark and bot_dark):
        return None

    # Walk inward from the edge to locate where the shadow fades back to the interior paper tone.
    consec_clear = 0
    shadow_start = total_w - max_band
    for x in range(total_w - 1, total_w - max_band - 1, -1):
        if ref_lum - _lum(col_rgb[x]) < CLEAR_TOL:
            consec_clear += 1
            if consec_clear >= CLEAR_RUN:
                shadow_start = x + consec_clear
                break
        else:
            consec_clear = 0

    band_w = total_w - shadow_start
    if band_w <= 0:
        return None

    # Estimate a 2D illumination grid across N_GRID_BANDS strips to track slight page tilt/bow.
    n_bands = min(N_GRID_BANDS, max(4, strip_h // 8))
    band_h = strip_h / n_bands
    col_lums = [_lum(c) for c in col_rgb]
    tilt_r = max(4, int(perp * 0.006))

    grid: list[list[tuple[float, float, float] | None]] = [[None] * band_w for _ in range(n_bands)]
    for b in range(n_bands):
        y0 = int(round(b * band_h))
        y1 = max(y0 + 1, int(round((b + 1) * band_h)))
        for k in range(band_w):
            x = shadow_start + k
            # In the outermost columns, use the median slice so a sharp wavy crease isn't skipped.
            if k >= band_w - (EDGE_CRISP_PX + 2):
                rgb = _paper_rgb_slice(raw, stride, x, y0, y1, 0.40, 0.60)
                lum_tol = 45.0
                chroma_tol = MAX_SHADOW_CHROMA + 10
            else:
                rgb = _paper_rgb_slice(raw, stride, x, y0, y1, 0.85, 0.95)
                lum_tol = 22.0
                chroma_tol = MAX_SHADOW_CHROMA
            lum = _lum(rgb)
            min_local = min(col_lums[max(0, x - tilt_r):min(total_w, x + tilt_r + 1)])
            if (max(rgb) - min(rgb)) <= chroma_tol and lum >= min_local - lum_tol:
                grid[b][k] = rgb

    # Fill any artwork-occluded cells by interpolating vertically from neighboring paper strips.
    for k in range(band_w):
        fallback = col_rgb[shadow_start + k]
        valid = [b for b in range(n_bands) if grid[b][k] is not None]
        if not valid:
            for b in range(n_bands):
                grid[b][k] = fallback
            continue
        for b in range(n_bands):
            if grid[b][k] is not None:
                continue
            above = [vb for vb in valid if vb < b]
            below = [vb for vb in valid if vb > b]
            if above and below:
                b0, b1 = above[-1], below[0]
                t = (b - b0) / (b1 - b0)
                c0, c1 = grid[b0][k], grid[b1][k]
                assert c0 is not None and c1 is not None
                grid[b][k] = (
                    c0[0] * (1.0 - t) + c1[0] * t,
                    c0[1] * (1.0 - t) + c1[1] * t,
                    c0[2] * (1.0 - t) + c1[2] * t,
                )
            elif above:
                grid[b][k] = grid[above[-1]][k]
            else:
                grid[b][k] = grid[below[0]][k]

    # Build smoothed multiplicative gain maps and apply in Pillow C via band + multiply(band, g - 1).
    buf1 = bytearray(band_w * n_bands * 3)
    buf2 = bytearray(band_w * n_bands * 3)
    has_g2 = False
    max_g = 1.0
    for b in range(n_bands):
        for k in range(band_w):
            if k >= band_w - EDGE_CRISP_PX:
                b0, b1 = b, b + 1
                k0, k1 = k, k + 1
            elif k >= band_w - EDGE_CRISP_PX * 2:
                b0, b1 = max(0, b - 1), min(n_bands, b + 2)
                k0, k1 = max(0, k - 1), min(band_w, k + 2)
            else:
                b0, b1 = max(0, b - 1), min(n_bands, b + 2)
                k0, k1 = max(0, k - 2), min(band_w, k + 3)
            cnt = (b1 - b0) * (k1 - k0)
            br = sum(grid[bb][kk][0] for bb in range(b0, b1) for kk in range(k0, k1)) / cnt  # type: ignore[index]
            bg = sum(grid[bb][kk][1] for bb in range(b0, b1) for kk in range(k0, k1)) / cnt  # type: ignore[index]
            bb_v = sum(grid[bb][kk][2] for bb in range(b0, b1) for kk in range(k0, k1)) / cnt  # type: ignore[index]
            taper = min(1.0, (k + 1) / 5.0)
            gr = 1.0 + taper * (max(1.0, min(MAX_GAIN, ref_r / max(br, 1.0))) - 1.0)
            gg = 1.0 + taper * (max(1.0, min(MAX_GAIN, ref_g / max(bg, 1.0))) - 1.0)
            gb = 1.0 + taper * (max(1.0, min(MAX_GAIN, ref_b / max(bb_v, 1.0))) - 1.0)
            max_g = max(max_g, gr, gg, gb)
            idx = (b * band_w + k) * 3
            for c, g in enumerate((gr, gg, gb)):
                rem = g - 1.0
                buf1[idx + c] = min(255, int(round(min(1.0, rem) * 255)))
                if rem > 1.0:
                    has_g2 = True
                    buf2[idx + c] = min(255, int(round(min(1.0, rem - 1.0) * 255)))

    band = strip_full.crop((shadow_start, 0, total_w, para))
    m1 = Image.frombytes("RGB", (band_w, n_bands), bytes(buf1)).resize((band_w, para), Image.Resampling.BILINEAR)
    out_band = ImageChops.add(band, ImageChops.multiply(band, m1))
    if has_g2:
        m2 = Image.frombytes("RGB", (band_w, n_bands), bytes(buf2)).resize((band_w, para), Image.Resampling.BILINEAR)
        out_band = ImageChops.add(out_band, ImageChops.multiply(band, m2))

    info = {"band": band_w, "drop": round(max_drop, 1), "max_gain": round(max_g, 3)}
    return out_band, info


def deshade_report(im: Image.Image) -> tuple[Image.Image, dict[str, dict]]:
    """Remove book-gutter edge shadows from `im` and return `(image, report)`.

    `report` maps each corrected side (`"right"`, `"left"`, `"bottom"`, `"top"`) to
    `{"band": px, "drop": float, "max_gain": float}`. When no edge shadow is detected,
    `report` is empty and `im` (converted to RGB if needed) is returned unchanged.
    """
    if Image is None:
        raise RuntimeError("deshade needs Pillow: python3 -m pip install Pillow")
    rgb = im if im.mode == "RGB" else im.convert("RGB")
    out: Image.Image | None = None
    report: dict[str, dict] = {}
    for side in SIDES:
        src = out if out is not None else rgb
        res = _detect_side(src, side)
        if res is not None:
            band, info = res
            if out is None:
                out = rgb.copy()
            _paste_edge_band(out, side, band)
            report[side] = info
    return (out if out is not None else rgb), report


def deshade(im: Image.Image) -> Image.Image:
    """Return `im` with book-gutter edge shadows removed, or unchanged if none are detected."""
    out, _ = deshade_report(im)
    return out


def _iter_images(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS))
        else:
            files.append(p)
    return files


def _save_image(im: Image.Image, dest: Path, quality: int) -> None:
    part = dest.with_name(dest.name + ".part")
    suffix = dest.suffix.lower()
    if suffix == ".webp":
        im.save(part, "WEBP", quality=quality, method=6)
    elif suffix in (".jpg", ".jpeg"):
        im.save(part, "JPEG", quality=quality, optimize=True)
    else:
        fmt = Image.registered_extensions().get(suffix)
        im.save(part, format=fmt)
    part.replace(dest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Remove book-gutter and edge scanning shadows from bird plate images."
    )
    parser.add_argument("paths", nargs="+", help="input/output paths, or files/directories with --check / --in-place")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report shaded images without modifying files")
    mode.add_argument("--in-place", action="store_true", help="rewrite shaded images in place")
    parser.add_argument("--quality", type=int, default=70, help="WebP/JPEG save quality (default: 70)")
    args = parser.parse_args(argv)

    if Image is None:
        print("deshade.py needs Pillow: python3 -m pip install Pillow", file=sys.stderr)
        return 1

    if not args.check and not args.in_place:
        if len(args.paths) != 2:
            parser.error("expected INPUT OUTPUT (or pass --check / --in-place)")
        src, dst = Path(args.paths[0]), Path(args.paths[1])
        with Image.open(src) as im:
            out, report = deshade_report(im)
        _save_image(out, dst, args.quality)
        if report:
            summary = ", ".join(f"{s}(band={d['band']}px, drop={d['drop']}, gain={d['max_gain']})"
                                for s, d in report.items())
            print(f"{src} -> {dst}: {summary}")
        else:
            print(f"{src} -> {dst}: no edge shadow detected")
        return 0

    files = _iter_images(args.paths)
    shaded = 0
    for path in files:
        with Image.open(path) as im:
            out, report = deshade_report(im)
        if not report:
            continue
        shaded += 1
        summary = ", ".join(f"{s}(band={d['band']}px, drop={d['drop']}, gain={d['max_gain']})"
                            for s, d in report.items())
        if args.in_place:
            _save_image(out, path, args.quality)
            print(f"deshaded {path}: {summary}", flush=True)
        else:
            print(f"{path}: {summary}", flush=True)
    print(f"{shaded} of {len(files)} images had edge shadows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
