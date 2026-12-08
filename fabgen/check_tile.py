"""One-tile checks of fabgen_1 through ShapePipe: detections against the truth
lattice, centroid registration, epochs, and the paired shear response of the
1p2z / 1m2z branches.

    python check_tile.py <galaxies.feather> <final_cat 1p2z> <final_cat 1m2z> [g]
"""

import sys

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

truth = pd.read_feather(sys.argv[1])
g_in = float(sys.argv[4]) if len(sys.argv) > 4 else 0.025


def load(path):
    with h5py.File(path) as f:
        parts = []
        f.visititems(lambda n, o: parts.append(o[()]) if hasattr(o, "dtype") and o.dtype.names else None)
    return pd.DataFrame(np.concatenate(parts))


def match(cat):
    dec0 = np.radians(cat.YWIN_WORLD.median())
    t = truth[(truth.dec.between(cat.YWIN_WORLD.min() - 0.01, cat.YWIN_WORLD.max() + 0.01))
              & (truth.ra.between(cat.XWIN_WORLD.min() - 0.01, cat.XWIN_WORLD.max() + 0.01))]
    tree = cKDTree(np.c_[t.ra * np.cos(dec0), t.dec])
    d, i = tree.query(np.c_[cat.XWIN_WORLD * np.cos(dec0), cat.YWIN_WORLD], distance_upper_bound=1 / 3600)
    ok = np.isfinite(d)
    cat = cat[ok].copy()
    tm = t.iloc[i[ok]]
    cat["tid"] = tm["index"].to_numpy()
    cat["r_true"] = tm.r_CFHT.to_numpy()
    cat["dra"] = (cat.XWIN_WORLD - tm.ra.to_numpy()) * np.cos(dec0) * 3600
    cat["ddec"] = (cat.YWIN_WORLD - tm.dec.to_numpy()) * 3600
    return cat, t, ok


for name, path in (("1p2z", sys.argv[2]), ("1m2z", sys.argv[3])):
    c = load(path)
    m, t, ok = match(c)
    inside = t[t.ra.between(c.XWIN_WORLD.min(), c.XWIN_WORLD.max()) & t.dec.between(c.YWIN_WORLD.min(), c.YWIN_WORLD.max())]
    comp = [(lo, (m.r_true.between(lo, lo + 0.5)).sum() / max(1, inside.r_CFHT.between(lo, lo + 0.5).sum()))
            for lo in (20, 22, 23, 23.5, 24, 24.5, 25)]
    print(f"{name}: {len(c)} detections, {ok.mean():.3f} within 1\" of a truth galaxy; "
          f"completeness by r: " + ", ".join(f"{lo}: {v:.2f}" for lo, v in comp))
    print(f"   centroid - truth (r < 22): dRA {m[m.r_true < 22].dra.median():+.4f}\", "
          f"dDec {m[m.r_true < 22].ddec.median():+.4f}\" (pixel 0.185\"); "
          f"N_EPOCH: " + str(np.bincount(c.N_EPOCH.astype(int))))
    if name == "1p2z":
        P = m
    else:
        M = m

pair = P.merge(M, on="tid", suffixes=("_p", "_m"))
sel = ((pair.NGMIX_MCAL_FLAGS_p == 0) & (pair.NGMIX_MCAL_FLAGS_m == 0)
       & (pair.NGMIX_FLUX_NOSHEAR_p / pair.NGMIX_FLUX_ERR_NOSHEAR_p).between(10, 500)
       & (pair.NGMIX_T_NOSHEAR_p / pair.NGMIX_T_PSF_RECONV_NOSHEAR_p > 0.707))
s = pair[sel]
R = {}
for i in (1, 2):
    R[i] = 0.5 * (((s[f"NGMIX_G{i}_{i}P_p"] - s[f"NGMIX_G{i}_{i}M_p"]) / 0.02).mean()
                  + ((s[f"NGMIX_G{i}_{i}P_m"] - s[f"NGMIX_G{i}_{i}M_m"]) / 0.02).mean())
dg1 = (s.NGMIX_G1_NOSHEAR_p - s.NGMIX_G1_NOSHEAR_m) / 2
dg2 = (s.NGMIX_G2_NOSHEAR_p - s.NGMIX_G2_NOSHEAR_m) / 2
m1 = dg1.mean() / (g_in * R[1]) - 1
err = dg1.std() / np.sqrt(len(s)) / (g_in * R[1])
print(f"paired common objects {len(s)} (of {len(pair)} matched in both): R11 {R[1]:.3f}, R22 {R[2]:.3f}; "
      f"<dg1>/R11 = {dg1.mean() / R[1]:+.5f} (input {g_in}), m1 = {m1 * 1e3:+.1f} +- {err * 1e3:.1f} e-3; "
      f"cross-talk <dg2>/R22 = {dg2.mean() / R[2]:+.5f}")
print(f"pair correlation of g1 (noise and shape shared): {np.corrcoef(s.NGMIX_G1_NOSHEAR_p, s.NGMIX_G1_NOSHEAR_m)[0, 1]:.3f}")
