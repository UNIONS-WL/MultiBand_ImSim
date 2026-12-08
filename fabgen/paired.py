"""Paired m of one simulation: objects selected in both the +g and the -g branch
(noise and intrinsic shape shared), m = sum(e+ - e-) / (g sum(R+ + R-)) - 1, by
pair-mean noshear S/N bin, tile jackknife. The estimator of crossrung_cuts.py
(archive/work-psfex), for a single simulation.

Selections: v2 (v2.0.0: FLAGS ignoring bit 16 <= 2, 0.707 < T/T_PSF < 9) and
october (strict FLAGS <= 2, T/T_PSF < 3); both with overlap, N_EPOCH >= 2,
15 <= mag <= 30, ngmix fit and PSF valid, 10 < S/N < 500 on each branch's noshear.

    python paired.py <measure root> <sim suffix> <truth (fits/feather, RA/DEC or ra/dec)> <out> [<tiles.txt>]
"""

import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.spatial import cKDTree
from sp_validation import response

root, suffix, truth_path, out = sys.argv[1:5]
want = [f"{float(t):.3f}" for t in open(sys.argv[5]).read().split()] if len(sys.argv) > 5 else None
G = 0.025
SELECTIONS = {"v2": (lambda f: (f & ~16) <= 2, 9.0), "october": (lambda f: f <= 2, 3.0)}
BINS = [(10, 20), (20, 50), (50, 500), (10, 500)]

if truth_path.endswith(".feather"):
    t = pd.read_feather(truth_path, columns=["ra", "dec"])
    tra, tdec = t.ra.to_numpy(), t.dec.to_numpy()
else:
    t = fits.getdata(truth_path)
    tra, tdec = t["RA"], t["DEC"]
ra, dec = np.radians(tra), np.radians(tdec)
tree = cKDTree(np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def load(b):
    d = fits.getdata(f"{root}/{b}_{suffix}/shape_catalog_comprehensive_ngmix.fits")
    r, de = np.radians(d["RA"]), np.radians(d["Dec"])
    dist, idx = tree.query(np.c_[np.cos(de) * np.cos(r), np.cos(de) * np.sin(r), np.sin(de)])
    tile = np.array([f"{float(x):.3f}" for x in np.asarray(d["TILE_ID"])])
    pre = ((np.degrees(dist) * 3600 < 1.0) & (d["overlap"] == 1) & (d["N_EPOCH"] >= 2)
           & (d["mag"] >= 15) & (d["mag"] <= 30) & (d["NGMIX_MCAL_TYPES_FAIL"] == 0)
           & (d["NGMIX_N_EPOCH"] >= 1) & (d["NGMIX_G1_PSF_ORIG_NOSHEAR"] != -10)
           & (d["NGMIX_G2_PSF_ORIG_NOSHEAR"] != -10))
    if want is not None:
        pre &= np.isin(tile, want)
    ns = response.branch_columns(d, "ns")
    res = {}
    for name, (flags_ok, size_max) in SELECTIONS.items():
        ok = pre & flags_ok(d["FLAGS"]) & response.select(ns, response.Cuts(10, 500, 0.707, size_max, False))
        k = np.flatnonzero(ok)
        _, first = np.unique(idx[k], return_index=True)
        k = k[first]
        res[name] = {"id": idx[k], "tile": tile[k], "snr": ns["snr"][k],
                     "e": np.c_[d["NGMIX_G1_NOSHEAR"][k], d["NGMIX_G2_NOSHEAR"][k]],
                     "R": np.c_[(d["NGMIX_G1_1P"][k] - d["NGMIX_G1_1M"][k]) / 0.02,
                                (d["NGMIX_G2_2P"][k] - d["NGMIX_G2_2M"][k]) / 0.02]}
    return res


cats = {b: load(b) for b in ("1p2z", "1m2z", "1z2p", "1z2m")}
lines = [f"# {suffix}: paired m on objects selected in both +g and -g; tile jackknife; m in 1e-3",
         "cuts comp snr N n_tiles m m_err"]
for sel in SELECTIONS:
    for comp, (p, m) in ((0, ("1p2z", "1m2z")), (1, ("1z2p", "1z2m"))):
        P, M = cats[p][sel], cats[m][sel]
        _, ip, im = np.intersect1d(P["id"], M["id"], return_indices=True)
        de = P["e"][ip, comp] - M["e"][im, comp]
        rs = P["R"][ip, comp] + M["R"][im, comp]
        snr = 0.5 * (P["snr"][ip] + M["snr"][im])
        tile = P["tile"][ip]
        tiles = np.unique(tile)
        for lo, hi in BINS:
            s = (snr > lo) & (snr < hi)
            num = np.array([de[s & (tile == x)].sum() for x in tiles])
            den = np.array([rs[s & (tile == x)].sum() for x in tiles]) * G
            used = np.flatnonzero(den != 0)
            full = num.sum() / den.sum() - 1
            jk = np.array([(num.sum() - num[j]) / (den.sum() - den[j]) - 1 for j in used])
            n = len(used)
            err = np.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
            lines.append(f"{sel} m{comp + 1} {lo}-{hi} {int(s.sum())} {n} {full * 1e3:+.2f} {err * 1e3:.2f}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
