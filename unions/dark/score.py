"""Score every finished tile: m, c and alpha overall and in true-redshift bins, and the health of the PSF fits and shape fits.
Usage: score.py OUT NPROC RESULT.json [--edges .1,.38,.55,.75,1.2] [--size-min 0.4]
m: each arm's mean shear over its own selection with its own response (selection part included), one DES weight table from all arms,
jackknife over tiles (sp_validation.response). alpha: slope of the unweighted shape on the PSF ellipticity, over the response."""
import argparse, glob, io, json, os, tarfile
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd, yaml
from sp_validation import response
from sp_validation.image_sims.truth import assign_bins_true_z
from sp_validation.sample import pipeline
ARMS = ["1p2z", "1m2z", "1z2p", "1z2m"]; SEL = "/project/rrg-kyi/cdaley/unions/code/wt-spv-dark/config/calibration/mask_v2.0_im_sim.yaml"
def one(path, sel, edges):
    cuts = response.Cuts.from_config(sel["metacal"]); grid = response.table_edges(cuts, sel["metacal"]["des_num_bins"]); S, A, q = {}, {}, {}
    with tarfile.open(path) as t:
        read = lambda n, **k: pd.read_parquet(io.BytesIO(t.extractfile(n).read()), **k)
        for a in ARMS:
            d = read(a + ".parquet"); r = d.to_records(index=False); key = pipeline.tile_key(r["TILE_ID"]); c, kept = pipeline.preselect(r, sel, None)
            keep = kept[-1] & ~r["STAR_MASK4"]; z = assign_bins_true_z(r["Z_TRUE"], edges); ns = response.branch_columns(r, "ns"); gal = keep & response.select(ns, cuts)
            P = np.stack([r["NGMIX_G1_PSF_ORIG_NOSHEAR"], r["NGMIX_G2_PSF_ORIG_NOSHEAR"]]).astype(float); e = np.stack([ns["g1"], ns["g2"]]).astype(float)
            for s in range(len(edges)):
                k = keep if s == 0 else keep & (z == s); g = gal if s == 0 else gal & (z == s)
                S[a, s] = response.accumulate(r, cuts, grid, preselection=k, groups=key)
                A[a, s] = np.array([[g.sum(), P[j, g].sum(), e[j, g].sum(), (P[j, g] ** 2).sum(), (P[j, g] * e[j, g]).sum()] for j in (0, 1)])
            q[a] = dict(rows=len(r), unflagged=float((r["NGMIX_MCAL_FLAGS"] == 0).mean()), primary=float(r["PRIMARY"].mean()), starmasked=float(r["STAR_MASK4"].mean()),
                        selected=int(gal.sum()), matched=float((r["N_TRUTH"][gal] > 0).mean()), star=float((~np.isnan(r["STAR_MAG"][gal])).mean()))
        p = read("psf.parquet"); p = p[p.ARM == ARMS[0]]
    return key[0], S, A, q, p
def alpha(M, R): x = M[:, 4] - M[:, 1] * M[:, 2] / M[:, 0]; return x.sum() / (M[:, 3] - M[:, 1] ** 2 / M[:, 0]).sum() / R
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("nproc", type=int); ap.add_argument("result"); ap.add_argument("--edges", default=".1,.38,.55,.75,1.2"); ap.add_argument("--size-min", type=float, default=0.4)
    o = ap.parse_args(); edges = np.array([float(x) for x in o.edges.split(",")]); sel = yaml.safe_load(open(SEL)); sel["metacal"]["gal_rel_size_min"] = o.size_min
    paths = sorted(p[:-5] + ".tar" for p in glob.glob(o.out + "/tiles/*.DONE"))
    with Pool(o.nproc) as pool: X = sorted(pool.map(partial(one, sel=sel, edges=edges), paths, chunksize=1), key=lambda x: x[0])
    lab = np.array([x[0] for x in X]); n = len(lab); tot = {(a, s): response.Sums.gather([x[1][a, s] for x in X if x[1][a, s].labels.size], lab) for a in ARMS for s in range(len(edges))}
    table = response.fit_table(sum(tot[a, 0] for a in ARMS), 3); res = dict(tiles=n, z_edges=edges.tolist(), size_min=o.size_min, units="1e-3 for m, c", samples={})
    for s in range(len(edges)):
        pairs = {0: (tot["1p2z", s], tot["1m2z", s]), 1: (tot["1z2p", s], tot["1z2m", s])}; v = response.shear_bias(pairs, .025, table)
        R = float(np.mean([np.trace(response.estimate(tot[a, s], table)["total"]) / 2 for a in ARMS])); M = np.array([sum(x[2][a, s] for a in ARMS) for x in X]); al = alpha(M.sum(0), R)
        r = dict(v, m=(v["m1"] + v["m2"]) / 2); row = {k: [round(1e3 * float(q), 3), None] for k, q in r.items()}; row["alpha"] = [round(float(al), 5), None]; row["R"] = round(R, 4); row["n"] = int(M.sum(0)[0, 0] / 4)
        if n > 1:
            D = response.shear_bias_jackknife(pairs, .025, table)[1]; D["m"] = (D["m1"] + D["m2"]) / 2; D["alpha"] = np.array([alpha(M.sum(0) - M[i], R) for i in range(n)])
            for k, d in D.items(): row[k][1] = round(float(np.sqrt((n - 1) / n * ((d - d.mean()) ** 2).sum())) * (1 if k == "alpha" else 1e3), 5 if k == "alpha" else 3)
        name = "all" if s == 0 else f"{edges[s-1]:g}<z<{edges[s]:g}"; res["samples"][name] = row; print(f"{name:14s}", row, flush=True)
    res["catalogue"] = {k: float(np.mean([x[3][a][k] for x in X for a in ARMS])) for k in X[0][3][ARMS[0]]}; p = pd.concat([x[4] for x in X]).drop_duplicates(["EXPOSURE", "CCD", "X", "Y"])
    ccd = p.drop_duplicates(["EXPOSURE", "CCD"]); good = p[(p.ACCEPTED >= 22) & (p.CHI2 <= 2) & p.RSV_OK]
    res["psf"] = dict(ccds=len(ccd), gated=int(((ccd.ACCEPTED < 22) | (ccd.CHI2 > 2) | ~ccd.RSV_OK).sum()), accepted_stars_p5_p50_p95=np.percentile(ccd.ACCEPTED, [5, 50, 95]).tolist(),
        dT_over_T_1e3=[round(1e3 * float(f(good["T"] / good.T_TRUE - 1)), 3) for f in (np.nanmean, np.nanstd)], dg1_1e3=[round(1e3 * float(f(good.G1 - good.G1_TRUE)), 3) for f in (np.nanmean, np.nanstd)], dg2_1e3=[round(1e3 * float(f(good.G2 - good.G2_TRUE)), 3) for f in (np.nanmean, np.nanstd)])
    print("catalogue", res["catalogue"]); print("psf (mean, scatter)", res["psf"]); json.dump(res, open(o.result, "w"), indent=1)
