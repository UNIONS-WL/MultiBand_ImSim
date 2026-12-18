"""Which real tiles can be simulated from what is on Fir: raw pixels on /scratch and a run-1 PSF tar for every exposure.
Writes psf_index.csv (exposure, batch tar, offset, size) and tiles.json (tile -> centre, size, exposures, ready)."""
import glob, json, os, re, tarfile
from concurrent.futures import ProcessPoolExecutor
from astropy.io import fits
from astropy.wcs import WCS
I = "/scratch/cdaley/shapepipe/inputs"; G = "/scratch/cdaley/imsim/staging/g2-253-246"
B = "/project/rrg-kyi/cdaley/unions/data/run1-fir-batches"
def index(t):
    out = []
    with tarfile.open(t) as f:
        for m in f:
            q = re.search(r"/psf/(\d{7})\.tar$", m.name)
            if q: out.append((q.group(1), t, m.offset_data, m.size))
    return out
def tile(p):
    h = fits.getheader(p); w = WCS(h); c = w.all_pix2world([[h["NAXIS1"] / 2, h["NAXIS2"] / 2]], 1)[0]
    e = sorted({m.group(1) for s in h["HISTORY"] if (m := re.search(r"(\d{7})p\.fits", str(s)))})
    return re.search(r"CFIS\.(\d{3}\.\d{3})\.r\.fits", p).group(1), dict(ra=float(c[0]), dec=float(c[1]), path=p, exps=e)
if __name__ == "__main__":
    n = int(os.environ["SLURM_CPUS_PER_TASK"])
    with ProcessPoolExecutor(n) as pool:
        psf = {}
        for r in pool.map(index, sorted(glob.glob(B + "/fir-b*.tar"))):
            for q in r: psf.setdefault(q[0], q)
        tiles = {}
        for d in (I, G):
            for k, v in pool.map(tile, sorted(glob.glob(d + "/tiles/CFIS.*.r.fits")), chunksize=8): tiles.setdefault(k, v | dict(inputs=d))
    have = {d: set(os.listdir(d + "/exposures")) for d in (I, G)}
    for v in tiles.values():
        v["raw"] = all(f"{e}p{k}.fits.fz" in have[v["inputs"]] for e in v["exps"] for k in ("", ".weight", ".flag")); v["psf"] = all(e in psf for e in v["exps"])
    open("psf_index.csv", "w").write("".join(",".join(map(str, q)) + "\n" for q in sorted(psf.values())))
    json.dump(tiles, open("tiles.json", "w"))
    print("psf tars", len(psf), "tiles", len(tiles), "raw", sum(v["raw"] for v in tiles.values()), "psf", sum(v["psf"] for v in tiles.values()), "both", sum(v["raw"] and v["psf"] for v in tiles.values()))
