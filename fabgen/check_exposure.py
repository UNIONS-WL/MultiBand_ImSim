"""Known-answer checks on one drawn exposure of fabgen_1.

    python check_exposure.py <inputs_dir> <sim_dir> <label>

Prints, per chip sampled: WCS parity and scale, noise sigma (clipped, on
galaxy-free pixels) against rmsExpo, and the flux of the brightest truth
galaxies on the chip against 10^(-0.4 (r - 30)).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

inputs, sim, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
e = pd.read_csv(inputs / "exposures.csv").set_index("label")
rms = e.loc[label, "rmsExpo_r"]
gals = pd.read_feather(sim / "catalogues" / "input" / f"gals_info_tile{label}.feather")
d = sim / "images" / "original" / f"chips_tile{label}_bandr_rot0"
files = sorted(d.glob("exp0chip_*OFCS.fits"), key=lambda p: int(p.stem.split("_")[1][:-4]))
print(f"{label}: {len(files)} chips, rmsExpo {rms:.3f}, {len(gals)} input galaxies in the 2x2 deg box")
for f in files[::11]:
    data, h = fits.getdata(f, header=True)
    w = WCS(h)
    cd = w.pixel_scale_matrix * 3600
    x, y = w.all_world2pix(gals.RA_input, gals.DEC_input, 0)
    on = (x > 20) & (x < data.shape[1] - 20) & (y > 20) & (y < data.shape[0] - 20)
    yy, xx = np.mgrid[:data.shape[0], :data.shape[1]]
    near = np.zeros(data.shape, bool)
    for xi, yi in zip(x[on], y[on]):
        near[max(0, int(yi) - 15):int(yi) + 16, max(0, int(xi) - 15):int(xi) + 16] = True
    bg = data[~near]
    s = 1.4826 * np.median(np.abs(bg - np.median(bg)))
    g = gals[on].assign(x=x[on], y=y[on]).sort_values("r_input").head(5)
    ratios = []
    for _, r in g.iterrows():
        cut = data[int(r.y) - 20:int(r.y) + 21, int(r.x) - 20:int(r.x) + 21]
        ratios.append(cut.sum() / 10 ** (-0.4 * (r.r_input - 30)))
    print(f"  {f.name}: CD (arcsec) {np.round(cd.ravel(), 5)}, det {np.linalg.det(cd):+.5f}, "
          f"galaxies on chip {on.sum()}, noise sigma {s:.3f} ({s / rms:.3f} x rmsExpo), "
          f"bright-galaxy flux / truth {np.round(ratios, 3)}")
psf = d.parent / f"psf_tile{label}_bandr" / "exp0chip.fits"
print(f"saved PSF images: {psf.exists()} ({len(fits.open(psf)) - 1 if psf.exists() else 0} HDUs)")
