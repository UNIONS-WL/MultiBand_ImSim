"""Copy what the blocks need to /project: exposure pixels, weights and flags, tile headers, run-1 PSF tars."""
import csv, json, os, shutil
from concurrent.futures import ThreadPoolExecutor
B = json.load(open("../config/blocks.json")); T = json.load(open("tiles.json")); I = "../inputs"
src = {e: T[k]["inputs"] for b in B for k in b["tiles"] for e in T[k]["exps"]}
psf = {r[0]: r for r in csv.reader(open("psf_index.csv"))}
def put(dst, write):
    if not os.path.exists(dst): write(dst + ".tmp"); os.replace(dst + ".tmp", dst)
def header(k):
    def w(out):
        with open(T[k]["path"], "rb") as f, open(out, "wb") as o:
            while True:
                b = f.read(2880); o.write(b)
                if any(b[i:i + 8] == b"END     " for i in range(0, 2880, 80)): break
    put(f"{I}/tiles/CFIS.{k}.r.fits", w)
def tar(e):
    _, p, off, n = psf[e]
    def w(out):
        with open(p, "rb") as f, open(out, "wb") as o: f.seek(int(off)); o.write(f.read(int(n)))
    put(f"{I}/psf/{e}.tar", w)
def pixels(a): e, k = a; put(f"{I}/exposures/{e}p{k}.fits.fz", lambda out: shutil.copyfile(f"{src[e]}/exposures/{e}p{k}.fits.fz", out))
with ThreadPoolExecutor(int(os.environ["SLURM_CPUS_PER_TASK"])) as p:
    list(p.map(header, [k for b in B for k in b["tiles"]])); list(p.map(tar, src)); print("headers, psf done", flush=True)
    list(p.map(pixels, [(e, k) for b in B for e in b["exposures"] for k in ("", ".weight", ".flag")]))
bad = [f"{e}p{k}" for e in src for k in ("", ".weight", ".flag") if os.path.getsize(f"{I}/exposures/{e}p{k}.fits.fz") != os.path.getsize(f"{src[e]}/exposures/{e}p{k}.fits.fz")]
print("exposures", len(src), "size mismatches", bad); open(f"{I}/STAGED", "w").write(f"{len(src)} exposures\n")
