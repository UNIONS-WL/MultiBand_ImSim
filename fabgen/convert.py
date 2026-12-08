"""His native output -> the ShapePipe input layout (the lost copy_exposures_SP.py).

    python convert.py <inputs_dir> <sim_dir> [-j N]

<sim_dir> is one shear branch, `Run.py 1` and `Run.py 2` done:
    images/original/chips_tile<label>_bandr_rot0/exp0chip_<n>OFCS.fits  n = 1..44
    images/THELI/tile<XXX.YYY>_bandr_rot0.fits (+ .weight.fits)
It writes
    images/SP_exp/simu_image-<exp>.fits   empty primary (the real exposure's)
                                          + 40 HDUs ccd00..ccd39: CFIS CCD c is his
                                          chip FULL_PLANE_KIDS[c], header his WCS +
                                          FSCALE 1, PHOTZP 30, GAIN, SATURATE
    images/SP_exp/simu_{weight,flag}-<exp>.fits  every pixel good (weight 1, flag 0),
                                          hard links to <sim_dir>/../fabgen_1_shared
    images/SP_tiles/CFIS_simu_{image,weight}-XXX-YYY.fits  his coadd, plus one
                                          HISTORY card per exposure whose chips he
                                          coadded into the tile
    tiles.txt
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from build_inputs import CAMPAIGN, FULL_PLANE_KIDS

SHARED = "fabgen_1_shared"


def exposure(task):
    sim, label, exp = task
    out = sim / "images" / "SP_exp" / f"simu_image-{exp}.fits"
    if out.exists():
        return
    chips = sim / "images" / "original" / f"chips_tile{label}_bandr_rot0"
    with fits.open(CAMPAIGN / "exposures" / f"{exp}p.fits.fz") as real:
        primary = fits.PrimaryHDU(header=real[0].header)
        gain = [real[c + 1].header["GAIN"] for c in range(40)]
        sat = [real[c + 1].header["SATURATE"] for c in range(40)]
    primary.header["NEXTEND"] = 40
    hdus = [primary]
    wcs_headers = []
    for c in range(40):
        with fits.open(chips / f"exp0chip_{FULL_PLANE_KIDS[c]}OFCS.fits") as f:
            data, h = f[0].data.astype(np.float32), f[0].header
        h = h.copy()
        h["EXTNAME"] = f"ccd{c:02d}"
        h["FSCALE"] = 1.0
        h["PHOTZP"] = 30.0
        h["GAIN"] = gain[c]
        h["SATURATE"] = sat[c]
        h["KIDSCHIP"] = (int(FULL_PLANE_KIDS[c]), "MultiBand_ImSim chip exp0chip_<n>OFCS")
        for k in ("SIMPLE", "EXTEND", "FLAG_SIM"):
            h.remove(k, ignore_missing=True)
        hdus.append(fits.ImageHDU(data, h))
        wcs_headers.append(h)
    tmp = out.with_suffix(".tmp")
    fits.HDUList(hdus).writeto(tmp, overwrite=True)

    shared = sim.parent / SHARED / "SP_exp"
    shared.mkdir(parents=True, exist_ok=True)
    for kind, value, dtype in (("weight", 1, np.int16), ("flag", 0, np.int16)):
        s = shared / f"simu_{kind}-{exp}.fits"
        if not s.exists():
            parts = [fits.PrimaryHDU(header=primary.header)]
            for h in wcs_headers:
                parts.append(fits.ImageHDU(np.full((h["NAXIS2"], h["NAXIS1"]), value, dtype), h))
            tmp_s = s.with_suffix(f".{os.getpid()}.tmp")
            fits.HDUList(parts).writeto(tmp_s, overwrite=True)
            os.replace(tmp_s, s)
        dst = sim / "images" / "SP_exp" / s.name
        if not dst.exists():
            os.link(s, dst)
    os.replace(tmp, out)


def chip_crvals(task):
    sim, label, exp = task
    d = sim / "images" / "original" / f"chips_tile{label}_bandr_rot0"
    return [(exp, *(fits.getheader(f)[k] for k in ("CRVAL1", "CRVAL2"))) for f in sorted(d.glob("*.fits"))]


def coadd_inputs(crval, tile_ra, tile_dec):
    """Exposures (and chip counts) his Run.py task 2 coadded into a tile:
    chips whose CRVAL lies within 0.4 deg in Dec and 0.4/cos(Dec/180) in RA of
    the tile centre (Run.py:492, Dec/180 read as radians, verbatim)."""
    half_ra = 0.4 / np.cos(tile_dec / 180.)
    sel = crval[(crval.RA > tile_ra - half_ra) & (crval.RA < tile_ra + half_ra)
                & (crval.DEC > tile_dec - 0.4) & (crval.DEC < tile_dec + 0.4)]
    return list(sel.groupby("EXP").size().items())


def tile(task):
    sim, name, ra, dec, crval = task
    xxx, yyy = name.split(".")
    out = sim / "images" / "SP_tiles" / f"CFIS_simu_image-{xxx}-{yyy}.fits"
    if out.exists():
        return
    src = sim / "images" / "THELI" / f"tile{name}_bandr_rot0.fits"
    used = coadd_inputs(crval, ra, dec)
    with fits.open(src) as f:
        data, h = f[0].data, f[0].header.copy()
    h.remove("HISTORY", ignore_missing=True, remove_all=True)
    for exp, n in used:
        h.add_history(f"input image simu_image-{exp}.fits {n} extension(s)")
    fits.PrimaryHDU(data, h).writeto(out.with_suffix(".tmp"), overwrite=True)
    with fits.open(src.with_name(src.name.replace(".fits", ".weight.fits"))) as f:
        fits.PrimaryHDU(f[0].data, f[0].header).writeto(
            out.with_name(f"CFIS_simu_weight-{xxx}-{yyy}.fits"), overwrite=True)
    os.replace(out.with_suffix(".tmp"), out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inputs")
    p.add_argument("sim")
    p.add_argument("-j", type=int, default=8)
    a = p.parse_args()
    inputs, sim = Path(a.inputs), Path(a.sim)
    (sim / "images" / "SP_exp").mkdir(parents=True, exist_ok=True)
    (sim / "images" / "SP_tiles").mkdir(parents=True, exist_ok=True)
    e = pd.read_csv(inputs / "exposures.csv")
    exposures = list(zip(e.label, e.EXPNUM))
    tc = np.load(inputs / "tile_centers.npy")
    with Pool(a.j) as pool:
        pool.map(exposure, [(sim, l, x) for l, x in exposures], chunksize=1)
        crval = pd.DataFrame([r for rows in pool.map(chip_crvals, [(sim, l, x) for l, x in exposures]) for r in rows],
                             columns=["EXP", "RA", "DEC"])
        pool.map(tile, [(sim, n, float(r), float(d), crval) for r, d, n in tc.T], chunksize=1)
    names = [n for n in tc[2] if (sim / "images" / "SP_tiles" / f"CFIS_simu_image-{n.replace('.', '-')}.fits").exists()]
    (sim / "tiles.txt").write_text("\n".join(names) + "\n")
    print(f"{sim.name}: {len(exposures)} exposures, {len(names)} tiles")


if __name__ == "__main__":
    main()
