"""Fabian Hervás-Peters' PSF stamps, rebuilt from PSFEx models of real exposures.

The October 2026 image simulations (MultiBand_ImSim `galaxy_pos-unions`,
`psf_type_list = PixelIma`) drew every chip of every exposure with one 51 x 51
PSF stamp: a PSFEx model of a real CFIS exposure evaluated at one position on
the chip, multiplied by a radial Tukey window and normalised to unit sum. The
same array went to ShapePipe as the true PSF (`Full_psf_dict.pickle`,
`["<exp>-<ccd>"]["VIGNET"]`, read by `fake_psf`) and, as
`psfIma_exp0_chip<i>.fits`, to the renderer, which read it as
`galsim.InterpolatedImage(file, scale=pixel_scale, flux=1., offset=(0, 0))`
(default Quintic interpolant), convolved it with each galaxy and drew the
result with `method='no_pixel'` on the same `pixel_scale` (0.185) grid.

The notebook that built the stamps (18 Mar 2025) is lost. This module rebuilds
them from what the record fixes:

- `psfex_at`: the PSFEx model at a pixel position, by the polynomial ShapePipe's
  `psfex_interp` evaluates (`PSFExInterpolator.interpsfex`), without its
  star-count and chi2 gate (the October dictionary held every chip);
- `tukey_window`: `TukeyWindowIma` of MultiBand_ImSim
  `noise_info/code/FF_psf_ima_fromcoeffs.py` (the KiDS builder Fabian's fork
  carries), with the window's two radii as arguments;
- `stamp`: the two together, at the chip position given;
- `profile`: the stamp as Fabian's renderer read it.

Not fixed by the record, and so arguments here: the position on the chip
(the KiDS builder used the chip centre) and the window radii. The record quotes
the notebook's call as `TukeyWindowIma(psfex_interpolated[0], 0.1850)`; under
the KiDS signature `TukeyWindowIma(ima, dist_cut1_inFWHM=5,
dist_cut2_inFWHM=10, pixel_scale=0.214)` that sets the inner radius to 0.185
(in units of the peak-to-half-maximum distance) and leaves 10 for the outer;
if the notebook's own copy took the pixel scale second, the radii were the
defaults 5 and 10. See README.md beside this file.

    python fabpsf.py <models_dir> <exp> [<exp> ...] -o dict.pickle
        [--cut1 5] [--cut2 10] [--x X --y Y]

writes `{"<exp>-<ccd>": {"VIGNET": stamp}}` for every model
`star_split_ratio_80-<exp>-<ccd>.psf` in `models_dir`, evaluated at 0-based
pixel (X, Y) of the model's frame (default: the centre of a trimmed
2048 x 4612 CCD).
"""

import argparse
import pickle
from pathlib import Path

import galsim
import numpy as np
from astropy.io import fits

CENTRE = (1023.5, 2305.5)  # 0-based centre of a trimmed 2048 x 4612 CCD


def psfex_at(path, x, y):
    """The PSFEx model in `path` at 0-based pixel (x, y) of its frame.

    The polynomial in (x - POLZERO1) / POLSCAL1, (y - POLZERO2) / POLSCAL2 that
    ShapePipe's psfex_interp evaluates: powers of x first, then for each power
    of y the powers of x up to the remaining degree.
    """
    with fits.open(path) as f:
        h, basis = f[1].header, np.asarray(f[1].data[0][0], dtype=np.float64)
    deg = h["POLDEG1"]
    u = (x - h["POLZERO1"]) / h["POLSCAL1"]
    v = (y - h["POLZERO2"]) / h["POLSCAL2"]
    coeffs = [u ** i for i in range(deg + 1)]
    coeffs += [u ** j * v ** i for i in range(1, deg + 1) for j in range(deg - i + 1)]
    return np.tensordot(np.array(coeffs), basis, axes=1)


def tukey_window(ima, cut1=5.0, cut2=10.0):
    """`TukeyWindowIma` (FF_psf_ima_fromcoeffs.py): a radial window about the
    brightest pixel, 1 inside `cut1` and falling as a half cosine to 0 at
    `cut2`, both in units of the distance from the peak to the pixel whose
    value is nearest half the peak (the outer radius capped at half the stamp
    less one pixel); the windowed stamp is normalised to unit sum.

    Returns the stamp and (r_hm, r1, r2) in pixels.
    """
    ny, nx = ima.shape
    yp, xp = np.unravel_index(np.argmax(ima), ima.shape)
    yy, xx = np.mgrid[:ny, :nx]
    r = np.hypot(xx - xp, yy - yp)
    yh, xh = np.unravel_index(np.argmin(np.abs(ima - ima[yp, xp] / 2)), ima.shape)
    r_hm = np.hypot(xh - xp, yh - yp)
    r1, r2 = r_hm * cut1, min(r_hm * cut2, ny / 2 - 1)
    w = np.where(r <= r1, 1.0, 0.0)
    taper = (r > r1) & (r < r2)
    w[taper] = 0.5 * (1 - np.cos(np.pi * (r2 - r[taper]) / (r2 - r1)))
    out = ima * w
    return out / out.sum(), (r_hm, r1, r2)


def stamp(path, x=CENTRE[0], y=CENTRE[1], cut1=5.0, cut2=10.0):
    """Fabian's stamp from the PSFEx model in `path`, at 0-based pixel (x, y)."""
    return tukey_window(psfex_at(path, x, y), cut1, cut2)


def profile(st, scale):
    """The stamp as Fabian's renderer read it (`loadPixelPSF`): an
    InterpolatedImage at `scale` per pixel, unit flux, centred on the stamp's
    true centre (offset (0, 0)), Quintic interpolant. Draw its convolutions
    with method='no_pixel': the PSFEx model already holds the pixel."""
    return galsim.InterpolatedImage(galsim.Image(st, scale=scale), flux=1.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models_dir")
    p.add_argument("exposures", nargs="+")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--cut1", type=float, default=5.0)
    p.add_argument("--cut2", type=float, default=10.0)
    p.add_argument("--x", type=float, default=CENTRE[0])
    p.add_argument("--y", type=float, default=CENTRE[1])
    a = p.parse_args()
    out = {}
    for exp in a.exposures:
        for path in sorted(Path(a.models_dir).glob(f"star_split_ratio_80-{exp}-*.psf")):
            ccd = int(path.stem.rsplit("-", 1)[1])
            out[f"{exp}-{ccd}"] = {"VIGNET": stamp(path, a.x, a.y, a.cut1, a.cut2)[0]}
    with open(a.out, "wb") as f:
        pickle.dump(out, f)
    print(f"{len(out)} stamps -> {a.out}")


if __name__ == "__main__":
    main()
