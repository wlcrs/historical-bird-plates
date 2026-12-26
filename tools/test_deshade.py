"""Tests for tools/deshade.py.

    python3 tools/test_deshade.py

Tests that manipulate images need Pillow and are skipped without it, matching tools/test_site.py.
"""
from __future__ import annotations

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deshade  # noqa: E402

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


def _apply_multiplicative_shadow(
    im: Image.Image, side: str, band_px: int = 32, strength: float = 0.25, tilt_px: float = 0.0
) -> Image.Image:
    """Apply a realistic smooth multiplicative gutter shadow along `side`."""
    w, h = im.size
    out = im.copy()
    px = out.load()
    for y in range(h):
        for x in range(w):
            if side == "right":
                dist = (w - 1 - x) + tilt_px * (y / max(1, h - 1) - 0.5)
            elif side == "left":
                dist = x + tilt_px * (y / max(1, h - 1) - 0.5)
            elif side == "bottom":
                dist = (h - 1 - y) + tilt_px * (x / max(1, w - 1) - 0.5)
            else:
                dist = y + tilt_px * (x / max(1, w - 1) - 0.5)
            if dist < band_px:
                t = 1.0 - max(0.0, dist) / band_px
                # Warm brownish shadow (blue darkens slightly more than red)
                r, g, b = px[x, y]
                px[x, y] = (
                    int(round(r * (1.0 - strength * 0.85 * t * t))),
                    int(round(g * (1.0 - strength * 0.95 * t * t))),
                    int(round(b * (1.0 - strength * 1.15 * t * t))),
                )
    return out


class WithoutPillow(unittest.TestCase):
    def test_imports_without_pillow(self) -> None:
        code = "import sys; sys.modules['PIL'] = None; import deshade; print(deshade.Image)"
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(out.stdout.strip(), "None")

    def test_cli_without_pillow_reports_error(self) -> None:
        err = io.StringIO()
        with unittest.mock.patch.object(deshade, "Image", None), contextlib.redirect_stderr(err):
            self.assertEqual(deshade.main(["in.jpg", "out.webp"]), 1)
        self.assertIn("needs Pillow", err.getvalue())


@unittest.skipUnless(Image, "needs Pillow")
class Deshade(unittest.TestCase):
    def _plate_with_art(self, bg: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
        im = Image.new("RGB", (400, 320), bg)
        draw = ImageDraw.Draw(im)
        # Central bird illustration plus greenery reaching near the right edge
        draw.ellipse([90, 60, 290, 260], fill=(120, 90, 60))
        draw.rectangle([280, 140, 398, 220], fill=(80, 130, 75))
        return im

    def test_clean_white_plate_is_untouched(self) -> None:
        im = self._plate_with_art((255, 255, 255))
        out, report = deshade.deshade_report(im)
        self.assertEqual(report, {})
        self.assertEqual(out.tobytes(), im.tobytes())

    def test_clean_cream_plate_is_untouched(self) -> None:
        im = self._plate_with_art((218, 204, 177))  # Havell sheet paper
        out, report = deshade.deshade_report(im)
        self.assertEqual(report, {})
        self.assertEqual(out.tobytes(), im.tobytes())

    def test_right_edge_shadow_removed_including_over_illustration(self) -> None:
        clean = self._plate_with_art((255, 255, 255))
        shaded = _apply_multiplicative_shadow(clean, "right", band_px=30, strength=0.25)
        out, report = deshade.deshade_report(shaded)
        self.assertIn("right", report)
        self.assertEqual(set(report), {"right"})
        # Paper at the right edge is restored to near-white
        self.assertGreaterEqual(min(out.getpixel((398, 20))), 248)
        self.assertGreaterEqual(min(out.getpixel((398, 300))), 248)
        # Illustration pixel inside the shadow band is lifted back close to clean RGB (80, 130, 75)
        clean_art = clean.getpixel((395, 180))
        shaded_art = shaded.getpixel((395, 180))
        fixed_art = out.getpixel((395, 180))
        self.assertLess(sum(abs(a - b) for a, b in zip(fixed_art, clean_art)),
                        sum(abs(a - b) for a, b in zip(shaded_art, clean_art)))
        # Interior outside shadow band is byte-identical
        self.assertEqual(out.getpixel((200, 150)), clean.getpixel((200, 150)))

    def test_all_four_edges_supported(self) -> None:
        clean = self._plate_with_art((255, 255, 255))
        for side, probe in [
            ("right", (398, 20)),
            ("left", (1, 20)),
            ("bottom", (20, 318)),
            ("top", (20, 1)),
        ]:
            with self.subTest(side=side):
                shaded = _apply_multiplicative_shadow(clean, side, band_px=28, strength=0.22)
                out, report = deshade.deshade_report(shaded)
                self.assertEqual(set(report), {side})
                self.assertGreaterEqual(min(out.getpixel(probe)), 246)

    def test_cream_paper_restores_to_cream_not_white(self) -> None:
        cream = (218, 204, 177)
        clean = self._plate_with_art(cream)
        shaded = _apply_multiplicative_shadow(clean, "right", band_px=28, strength=0.22)
        out, report = deshade.deshade_report(shaded)
        self.assertEqual(set(report), {"right"})
        restored = out.getpixel((398, 20))
        for got, want in zip(restored, cream):
            self.assertAlmostEqual(got, want, delta=8)

    def test_tilted_gutter_shadow_is_removed(self) -> None:
        clean = self._plate_with_art((255, 255, 255))
        shaded = _apply_multiplicative_shadow(clean, "right", band_px=30, strength=0.25, tilt_px=6.0)
        out, report = deshade.deshade_report(shaded)
        self.assertEqual(set(report), {"right"})
        self.assertGreaterEqual(min(out.getpixel((398, 15))), 245)
        self.assertGreaterEqual(min(out.getpixel((398, 305))), 245)

    def test_artwork_touching_part_of_edge_is_not_flagged(self) -> None:
        im = Image.new("RGB", (400, 320), (255, 255, 255))
        draw = ImageDraw.Draw(im)
        # Dark foliage covering the lower half of the right edge, paper above
        draw.rectangle([340, 160, 400, 320], fill=(70, 95, 65))
        out, report = deshade.deshade_report(im)
        self.assertEqual(report, {})
        self.assertEqual(out.tobytes(), im.tobytes())

    def test_full_bleed_dark_background_is_not_flagged(self) -> None:
        im = Image.new("RGB", (400, 320), (80, 110, 150))
        shaded = _apply_multiplicative_shadow(im, "right", band_px=28, strength=0.25)
        out, report = deshade.deshade_report(shaded)
        self.assertEqual(report, {})
        self.assertEqual(out.tobytes(), shaded.tobytes())

    def test_cli_single_file_and_check_and_in_place(self) -> None:
        clean = self._plate_with_art((255, 255, 255))
        shaded = _apply_multiplicative_shadow(clean, "right", band_px=28, strength=0.25)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / "plate.png"
            dst = p / "plate-out.webp"
            shaded.save(src)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(deshade.main([str(src), str(dst)]), 0)
            self.assertTrue(dst.exists())
            self.assertIn("right(", buf.getvalue())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(deshade.main(["--check", str(src)]), 0)
            self.assertIn("1 of 1 images had edge shadows", buf.getvalue())

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(deshade.main(["--in-place", str(src)]), 0)
            self.assertIn("deshaded", buf.getvalue())
            # Second --check should find 0 shaded images
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(deshade.main(["--check", str(src)]), 0)
            self.assertIn("0 of 1 images had edge shadows", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
