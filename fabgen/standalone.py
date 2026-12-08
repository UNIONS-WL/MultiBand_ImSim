"""Standalone m of a simulation with the full estimator (each shear branch its own
selection and shear + selection response), tile jackknife, under v2.0.0 cuts and
October cuts (strict FLAGS <= 2, T/T_PSF < 3, otherwise v2.0.0), with the v2 weight
table and unit weights, in S/N bins 10-20, 20-50, 50-500 and 10-500. Also the
no-S/N-no-size-cut, unit-weight m under strict FLAGS (October's (-32.1, -21.7)).

    python standalone.py <measure root> <sim suffix, e.g. fabgen_1> <out.txt> [<weight table>] [<tiles.txt>]

With <tiles.txt>, only objects in those tiles (XXX.YYY) count.

<measure root> is an sp_validation im_results run directory (manifest.yaml and
<branch>_<suffix>/shape_catalog_comprehensive_ngmix.fits per branch).
"""

import sys

import numpy as np
import yaml

sys.path.insert(0, "/scratch/cdaley/imsim/wt-spv-psfex/workflow/scripts")
from im_measure import read  # noqa: E402
from sp_validation import response  # noqa: E402

root, suffix, out = sys.argv[1:4]
manifest = yaml.safe_load(open(f"{root}/manifest.yaml"))
branches = list(manifest["branches"])
g_in = manifest["shear_amplitude"]
data = {}
for b in branches:
    rows, pre, tiles, config = read(f"{root}/{b}_{suffix}/shape_catalog_comprehensive_ngmix.fits",
                                    f"{root}/{b}_{suffix}/config_mask.yaml")
    data[b] = (rows, pre, tiles, np.asarray(rows["FLAGS"]) <= 2)
if len(sys.argv) > 5:
    want = [f"{float(t):.3f}" for t in open(sys.argv[5]).read().split()]
    for b, (rows, pre, tiles, ok) in data.items():
        data[b] = (rows, pre & np.isin([f"{float(t):.3f}" for t in tiles], want), tiles, ok)
labels = np.unique(np.concatenate([d[2][d[1]] for d in data.values()]))
metacal = config["metacal"]
v2 = response.Cuts.from_config(metacal)
table = response.read_table(sys.argv[4] if len(sys.argv) > 4 else metacal["weight_table"])
edges = table[:2]
unit = response.unit_table(edges)

lines = [f"# {suffix}: full estimator, m and c in 1e-3, jackknife over {len(labels)} tiles",
         "cuts snr weights comp N m m_err c c_err"]
cases = [("v2.0.0", v2, False), ("october", v2._replace(size_max=3.0), True)]
for cname, base, strict in cases:
    for lo, hi in ((10, 500), (10, 20), (20, 50), (50, 500)):
        cuts = base._replace(snr_min=float(lo), snr_max=float(hi))
        s = {b: response.accumulate(rows, cuts, edges, preselection=pre & (ok if strict else True), groups=tiles,
                                    labels=labels, step=metacal.get("step", 0.01))
             for b, (rows, pre, tiles, ok) in data.items()}
        dels = {b: list(v.deletions()) for b, v in s.items()}
        for wname, tab in (("v2table", table), ("unit", unit)):
            def mc(get):
                r = response.shear_bias({p["component"]: (get(p["plus"]), get(p["minus"]))
                                         for p in manifest["pairs"]}, g_in, tab)
                return np.array([r["m1"], r["m2"], r["c1"], r["c2"]])
            full = mc(lambda b: s[b])
            jk = np.array([mc(lambda b: dels[b][j]) for j in range(len(labels))])
            err = np.sqrt((len(labels) - 1) / len(labels) * ((jk - jk.mean(0)) ** 2).sum(0))
            n = int(s[manifest["reference"]].total().arrays["count"][0].sum())
            lines += [f"{cname} {lo}-{hi} {wname} {i + 1} {n} {full[i] * 1e3:+.2f} {err[i] * 1e3:.2f} "
                      f"{full[i + 2] * 1e3:+.2f} {err[i + 2] * 1e3:.2f}" for i in (0, 1)]

# no S/N or size cut, unit weights, strict FLAGS
cuts = v2._replace(snr_min=0.0, snr_max=1e9, size_min=-1e9, size_max=1e9)
s = {b: response.accumulate(rows, cuts, edges, preselection=pre & ok, groups=tiles, labels=labels,
                            step=metacal.get("step", 0.01)) for b, (rows, pre, tiles, ok) in data.items()}
dels = {b: list(v.deletions()) for b, v in s.items()}


def m_unit(get):
    r = response.shear_bias({p["component"]: (get(p["plus"]), get(p["minus"])) for p in manifest["pairs"]}, g_in, unit)
    return np.array([r["m1"], r["m2"]])


full = m_unit(lambda b: s[b])
jk = np.array([m_unit(lambda b: dels[b][j]) for j in range(len(labels))])
err = np.sqrt((len(labels) - 1) / len(labels) * ((jk - jk.mean(0)) ** 2).sum(0))
lines += [f"nocut-strictflags all unit {i + 1} - {full[i] * 1e3:+.2f} {err[i] * 1e3:.2f} nan nan" for i in (0, 1)]
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
