"""One tar per tile from a finished block, and one for the block. Usage: pack.py BLOCK WORKDIR OUT NPROC TILE ...
OUT/tiles/<tile>.tar: <arm>.parquet (every detection of the arm, the columns of ShapePipe's cfis_image_sims/final_cat.param plus the truth
columns below), psf.parquet (PSF model against the PSF the images were drawn with, 45 positions per CCD) and info.json.
OUT/blocks/<block>-<job>.tar: truth, stars, CCD table, configs, star catalogues, run status and logs."""
import glob, hashlib, io, json, os, re, sys, tarfile
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import galsim, h5py, numpy as np, pandas as pd, yaml
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from shapepipe.modules.psfex_interp_package.psfex_interp import PSFExInterpolator
from sp_validation.galaxy import classification_galaxy_overlap_ra_dec
from sp_validation.image_sims import truth as T
b, w, out, nproc, tiles = int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
U = "/project/rrg-kyi/cdaley/unions"; CFG = yaml.safe_load(open(w / "twin.yaml")); ARMS = CFG["branches"]; SH = w / f"sims/skills_{CFG['sim_num']}_shared"
BLOCK = json.load(open(U + "/analyses/image-sims-dark/config/blocks.json"))[b]["tiles"]
COLS = [l.strip() for l in open(U + "/code/wt-sp-dark/workflow/config/cfis_image_sims/final_cat.param") if l.strip() and l[0] != "#"]
SIGN = dict(z=0, p=1, m=-1)
tr = Table.read(SH / "truth.fits"); st = Table.read(SH / "stars.fits")
TREE = cKDTree(T._unit_xyz(tr["RA"], tr["DEC"])); STREE = cKDTree(T._unit_xyz(st["RA"], st["DEC"])); ARC = np.radians(1 / 3600)
MASK = T._build_star_mask_trees(np.array(st["RA"]), np.array(st["DEC"]), np.array(st["MAG_R"]), T._resolve_star_mask_bins("mask4"))
def final_cat(a, t): return glob.glob(f"{w}/runs/{a}/products/tiles/*/{t}/final_cat-{t}.hdf5")
def objects(a, t):
    with h5py.File(final_cat(a, t)[0]) as f:
        src = {}; f.visititems(lambda n, o: src.__setitem__(n.split("/")[-1], o) if isinstance(o, h5py.Dataset) else None)
        d = {c: src[c][:] for c in COLS}
    d = {c: v.astype("f4") if c.startswith("NGMIX_") and v.dtype == "f8" else v for c, v in d.items()}
    ra, dec = d["XWIN_WORLD"], d["YWIN_WORLD"]; m = T.match_truth(ra, dec, tr["RA"], tr["DEC"], tr["Z_TRUE"], tr["FLUX_ZP30"], max_radius_arcsec=1.0, tree=TREE)
    i = m["brightest_idx"]; ok = i >= 0; pick = lambda c, bad: np.where(ok, np.asarray(tr[c])[i], bad)
    sd, si = STREE.query(T._unit_xyz(ra, dec))
    rec = np.rec.fromarrays([d["TILE_ID"], ra, dec], names="TILE_ID,XWIN_WORLD,YWIN_WORLD")
    d.update(PRIMARY=np.asarray(classification_galaxy_overlap_ra_dec(rec, tiles=BLOCK), bool),             # the object's own tile in the block's overlaps
             G1_TRUE=np.full(len(ra), SIGN[a[1]] * CFG["shear"], "f4"), G2_TRUE=np.full(len(ra), SIGN[a[3]] * CFG["shear"], "f4"),
             TRUTH_ID=i, SKILLS_INDEX=pick("SKILLS_INDEX", -1), Z_TRUE=pick("Z_TRUE", np.nan).astype("f4"), MAG_TRUE=pick("MAG_R", np.nan).astype("f4"),  # brightest galaxy within 1"
             N_TRUTH=m["n_within"], FLUX_FRAC=m["flux_frac_primary"].astype("f4"), Z_FLUX_WEIGHTED=m["z_flux_weighted"].astype("f4"),
             STAR_MAG=np.where(sd < ARC, np.asarray(st["MAG_R"])[si], np.nan).astype("f4"),                # input star within 1"
             STAR_MASK4=~T.apply_star_mask(ra, dec, None, None, None, trees=MASK))                          # inside a bright star's mask
    return pd.DataFrame(d)
GATE = SimpleNamespace(_star_thresh=0, _chi2_thresh=np.inf, _w_log=None)
GRID = np.column_stack([a.ravel() for a in np.meshgrid(np.linspace(100, 1948, 5), np.linspace(150, 4462, 9))])
def moments(path):
    o = np.full((len(GRID), 3), np.nan, "f4")
    for i, s in enumerate(PSFExInterpolator.interpsfex(GATE, str(path), GRID)):
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(s, dtype=float)), strict=False)
        if not m.error_message: o[i] = m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma**2
    return o
def psf(exp):
    rows, true = [], {}; tmp = w / "psf-tmp"; tmp.mkdir(exist_ok=True)
    for a in ARMS:
        for p in glob.glob(f"{w}/runs/{a}/products/exp/**/psf/{exp}.tar", recursive=True):
            with tarfile.open(p) as t:
                for k in t.getnames():
                    if not k.endswith(".psf"): continue
                    c = int(k[:-4].split("-")[-1]); q = tmp / f"{a}-{exp}-{c}.psf"; q.write_bytes(t.extractfile(k).read()); h = fits.getheader(q, 1)
                    if c not in true: true[c] = moments(next((SH / "psfex").glob(f"*-{exp}-{c}.psf")))
                    m = moments(q); q.unlink()
                    rows.append(pd.DataFrame(dict(ARM=a, EXPOSURE=int(exp), CCD=c, X=GRID[:, 0], Y=GRID[:, 1], G1_TRUE=true[c][:, 0], G2_TRUE=true[c][:, 1], T_TRUE=true[c][:, 2],
                        G1=m[:, 0], G2=m[:, 1], T=m[:, 2], ACCEPTED=h["ACCEPTED"], CHI2=h["CHI2"], RSV_OK=bool(h.get("RSV_OK", True)))))
    return pd.concat(rows, ignore_index=True) if rows else None
def add(t, name, data): i = tarfile.TarInfo(name); i.size = len(data); i.mtime = int(os.path.getmtime(w / "twin.yaml")); t.addfile(i, io.BytesIO(data))
def pq(df): f = io.BytesIO(); df.to_parquet(f, compression="zstd", index=False); return f.getvalue()
def close(tmp, dst):
    h = hashlib.sha256(open(tmp, "rb").read()).hexdigest(); os.replace(tmp, dst); Path(f"{dst}.sha256").write_text(f"{h}  {dst.name}\n"); return h
def tile(t):
    if not all(final_cat(a, t) for a in ARMS): return f"{t} missing in " + " ".join(a for a in ARMS if not final_cat(a, t))
    h = fits.getheader(w / f"campaign/tiles/CFIS.{t}.r.fits"); exps = sorted({re.search(r"(\d{7})p\.fits", str(q)).group(1) for q in h["HISTORY"]})
    n = {}; dst = out / f"tiles/{t}.tar"; tmp = Path(f"{dst}.tmp")
    with tarfile.open(tmp, "w") as f:
        for a in ARMS: d = objects(a, t); n[a] = len(d); add(f, f"{a}.parquet", pq(d))
        add(f, "psf.parquet", pq(PSF[PSF.EXPOSURE.isin([int(e) for e in exps])]))
        add(f, "info.json", json.dumps(dict(tile=t, block=b, block_tiles=BLOCK, exposures=exps, rows=n, seed=CFG["seed"], patch_centre=CFG["patch_centre"], job=os.environ.get("SLURM_JOB_ID")), indent=1).encode())
    (out / f"tiles/{t}.DONE").write_text(close(tmp, dst) + "\n"); return f"{t} done, rows {n}"
if __name__ == "__main__":
    (w / "psf-tmp").mkdir(exist_ok=True)
    with Pool(nproc) as p: psf_parts = [q for q in p.map(psf, sorted({re.search(r"-(\d+)-\d+\.psf", q).group(1) for q in glob.glob(f"{SH}/psfex/*.psf")}), chunksize=1) if q is not None]
    PSF = pd.concat(psf_parts, ignore_index=True) if psf_parts else pd.DataFrame(columns=["EXPOSURE"])
    with Pool(min(nproc, 20)) as p:
        for r in p.imap_unordered(tile, tiles): print(r, flush=True)
    dst = out / f"blocks/{b:02d}-{os.environ.get('SLURM_JOB_ID')}.tar"; tmp = Path(f"{dst}.tmp")
    with tarfile.open(tmp, "w") as f:
        for q in [SH / "truth.fits", SH / "stars.fits", SH / "ccds.parquet", w / "twin.yaml", w / "draw.log", *(w / f"{a}.{x}" for a in ARMS for x in ("yaml", "log"))]: f.add(q, q.name)
        for a in ARMS:
            for q in [*glob.glob(f"{w}/runs/{a}/*.json"), *glob.glob(f"{w}/runs/{a}/logs/sp.log"), *glob.glob(f"{w}/runs/{a}/products/full_starcat_*")]: f.add(q, f"{a}/{Path(q).name}")
    close(tmp, dst); print("block record", dst, flush=True)
