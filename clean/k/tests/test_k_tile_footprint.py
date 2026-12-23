# SPDX-License-Identifier: GPL-3.0-only
"""The tiled input kernels' tile holds every render pixel an 8 x 8 workgroup reads or owns, at every render size the runtime
sends to them (CPU). The tile side comes from k_in.hlsl and the largest render / output ratio from runtime_k.h, so a smaller
tile or a wider guard fails here. The positions are computed in FP32 as the kernel computes them.
"""
import re
import unittest
from pathlib import Path

import numpy as np

from clean.k.reference.fp import F32, R, f32, fma32
from clean.k.reference.layout import base_size

K = Path(__file__).resolve().parents[1]
OUTPUTS = [(1280, 720), (1366, 768), (1600, 900), (1920, 1080), (1920, 1200), (2560, 1080), (2560, 1440), (2560, 1600),
           (3440, 1440), (3840, 1600), (3840, 2160), (5120, 1440), (5120, 2160), (7680, 4320), (799, 601), (333, 217)]


def tile_side(kernel):
    """KI_TILE of one `@wg-kernel` line, or the file's default."""
    text = (K / "dx12/kernels/k_in.hlsl").read_text()
    line = re.search(rf"^// @wg-kernel {re.escape(kernel)} .*$", text, re.M).group(0)
    own = re.search(r"\bKI_TILE=(\d+)", line)
    return int((own or re.search(r"^#define KI_TILE (\d+)", text, re.M)).group(1))


def runtime_tiles():
    """kInputTiles of runtime_k.h: (side, largest render / output ratio, kernel of the buffer route, its uniform form)."""
    table = re.search(r"kInputTiles\[\] = \{(.*?)\};", (K / "runtime/runtime_k.h").read_text(), re.S).group(1)
    return [(int(n), float(r), c, u) for n, r, c, u in re.findall(r'\{(\d+), ([\d.]+), "(\w+)", "(\w+)"\}', table)]


def footprint(size, base, render):
    """Most render pixels on one axis that a workgroup reads (tw) or owns (own_x1 - tx0), at any jitter in [-0.5, 0.5].
    The count changes only where one of the workgroup's three colour centres crosses a rounding edge, so each workgroup is
    tried at the jitters of its own edges and one FP32 step of the position to either side.
    """
    a = F32(render) * ((F32(1) / F32(F32(size) * F32(.5))) * F32(.5))
    first = np.arange(0, base, 8)
    at = {n: fma32(f32(4 * first + n), a, F32(-.5)) for n in (1, 31, 33)}  # tile origin, last tap, the next tile's origin
    step, best = np.spacing(F32(render)), 0
    for edge in at.values():
        for jitter in (np.floor(edge) + F32(.5) - edge + F32(k) for k in (-1, 0, 1)):
            for j in (np.clip(jitter + k * step, F32(-.5), F32(.5)) for k in (-1, 0, 1)):
                first_tap, last_tap, following = (R(j + at[n]).astype(np.int64) for n in (1, 31, 33))
                start = np.clip(first_tap - 1, 0, render - 1)
                own_end = np.where(first + 8 < base, np.clip(following - 1, 0, render - 1), render)
                read = np.minimum(last_tap + 2 - start, render - start)  # past the picture's edge only repeated pixels
                best = max(best, int(read.max()), int((own_end - start).max()))
    return best


def largest(low, high):
    """Largest footprint over the output sizes, both axes, for render sizes in (low, high] x the output."""
    axes = {(s, b) for wh in OUTPUTS for s, b in zip(wh, base_size(*wh, .5))}
    rng, best = np.random.default_rng(33), 0
    for size, base in sorted(axes):
        lo, hi = int(low * size) + 1, int(high * size)
        for render in np.unique(np.r_[lo, hi, rng.integers(lo, hi + 1, 24)]):
            best = max(best, footprint(size, base, int(render)))
    return best


class TestTileFootprint(unittest.TestCase):
    def test_tile_covers_its_render_sizes(self):
        tiles, below = runtime_tiles(), .1
        self.assertEqual(tiles[-1][1], 1.)
        for side, ratio, color, uniform in tiles:
            need = largest(below, ratio)
            for kernel in (color, uniform, color + "_direct"):
                with self.subTest(kernel=kernel):
                    self.assertEqual(tile_side(f"kx/{kernel}__a1"), side)
                    self.assertLessEqual(need, side)
            below = ratio

    def test_no_tile_is_larger_than_needed(self):
        below = .1
        for side, ratio, color, _ in runtime_tiles():
            with self.subTest(kernel=color):
                self.assertEqual(largest(below, ratio), side)
            below = ratio


if __name__ == "__main__":
    unittest.main()
