"""Twenty compact blocks of twenty real tiles, far apart: 5 x 4 windows of tile IDs, every tile with raw pixels, a run-1 PSF model
for each exposure and at least 4 exposures. Farthest-point choice on the sky, first block the one nearest the sample's centre. Writes ../config/blocks.json."""
import json, math
t = json.load(open("tiles.json"))
r = {tuple(map(int, k.split("."))): v for k, v in t.items() if v["raw"] and v["psf"] and len(v["exps"]) >= 4 and v["inputs"].endswith("shapepipe/inputs")}
g2 = {e for k, v in t.items() if "g2-253" in v["inputs"] for e in v["exps"]}          # the Nibi 40's neighbourhood
W = []
for (x, y) in r:
    c = [(x + i, y + j) for i in range(5) for j in range(4)]
    if all(k in r for k in c):
        e = {q for k in c for q in r[k]["exps"]}
        if e & g2: continue
        W.append(dict(tiles=["%03d.%03d" % k for k in c], keys=set(c), exps=sorted(e), ra=sum(r[k]["ra"] for k in c) / 20, dec=sum(r[k]["dec"] for k in c) / 20))
def xyz(w): a, d = math.radians(w["ra"]), math.radians(w["dec"]); return (math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d))
for w in W: w["p"] = xyz(w)
m = [sum(w["p"][i] for w in W) / len(W) for i in range(3)]
B = [min(W, key=lambda w: math.dist(w["p"], m))]
while len(B) < 20:
    used = set().union(*[b["keys"] for b in B])
    C = [w for w in W if not w["keys"] & used]
    if not C: break
    B.append(max(C, key=lambda w: min(math.dist(w["p"], b["p"]) for b in B)))
print("windows", len(W), "blocks", len(B), "tiles", len({k for b in B for k in b["keys"]}), "exposures", len({e for b in B for e in b["exps"]}), "draws", sum(len(b["exps"]) for b in B))
for i, b in enumerate(B): print(i, b["tiles"][0], "ra %.1f dec %.1f" % (b["ra"], b["dec"]), "exps", len(b["exps"]), "nearest %.1f deg" % min(math.degrees(math.dist(b["p"], c["p"])) for c in B if c is not b))
json.dump([dict(block=i, tiles=b["tiles"], exposures=b["exps"], ra=b["ra"], dec=b["dec"]) for i, b in enumerate(B)], open("../config/blocks.json", "w"), indent=1)
