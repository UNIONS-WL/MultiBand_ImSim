"""Reconstructed October inputs for Fabian Hervas-Peters' generator
(MultiBand_ImSim galaxy_pos-unions ab1220f0, config_UNIONS_to_im_grid_1.ini),
on the twin's sky (run 2, staging/g2-253-246).

    python build_inputs.py <tiles.txt> <out_dir> <psf_dict.pickle> [--exposures N]

Writes into <out_dir>:
  exposures.csv       his NoiseInfo table: `label` (RRR.RRR-DDD.DDD, the
                      exposure's footprint centre), `rmsExpo_r` (noise at ZP 30),
                      plus EXPNUM and the twin's own depth for the record
  tile_centers.npy    3 x N string array (RA, Dec, tile name), as Run.py reads it
  tiles.txt           the tiles, `XXX.YYY`
  galaxies.feather    the lattice catalogue in his column names
  psf_files/tile<label>_bandr/psfIma_exp0_chip<i>.fits, i = 0..43
and <psf_dict.pickle>: "<exp>-<ccd>" -> {"VIGNET", "SHAPES"}, the same arrays.
"""

import argparse
import json
import pickle
import sys
import tarfile
import tempfile
from pathlib import Path

import galsim
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "modules"))
import fabpsf  # noqa: E402  (rung-psf-stamps' stamp builder, vendored)
import ImSimKiDS  # noqa: E402  (his camera)
from shapepipe.modules.psfex_interp_package.psfex_interp import _hsm_columns, _hsm_row  # noqa: E402

CAMPAIGN = Path("/scratch/cdaley/imsim/staging/g2-253-246")
CCDS = "/scratch/cdaley/imsim/sims/grid_2_shared/ccds.parquet"
EXP_PSF = Path("/project/rrg-kyi/cdaley/unions/analyses/image-sims/inputs/exp_psf")
SKILLS = sorted(Path("/scratch/cdaley/imsim/inputs/skills/galaxies").glob("skills_v07Ds_input_part*.feather"))

# CFIS CCD c (0..39) is his chip exp0chip_{FULL_PLANE_KIDS[c]}OFCS (renderer
# index FULL_PLANE_KIDS[c] - 1): create_exposure_SP.py:build_full_plane_kids,
# as recorded in pando psf-input-fidelity-verified/psf_keying_check.py.
LINE_1 = np.array([8, 12, 16, 20, 24, 28, 32, 36, 40])
FULL_PLANE_KIDS = np.concatenate([LINE_1, LINE_1 - 1, LINE_1 - 2, LINE_1 - 3, [3, 43, 2, 42]])
# His four corner chips have no CFIS CCD: they take the PSF of the CCD beside
# them in the same row (kids 1 <- 5, 4 <- 8, 41 <- 37, 44 <- 40).
CORNERS = {1: 5, 4: 8, 41: 37, 44: 40}

# October depth: per-exposure sigma 3.8-5.9 at zero point 30 (archaeology s1).
OCT_RMS = (3.8, 5.9)
# Lattice: N-S step 15" (the catalogue's name); E-W step 15" in raw RA degrees
# at October's Dec (no cos(Dec): "aspect"), realised there as 7.85-9.66".
# Transplanted to this sky at the same median on-sky E-W spacing.
STEP_DEC = 15.0
OCT_DEC_MID = 54.5
MAG_RANGE = (18.5, 25.5)
SEED = 20261208


def ccd_centres(exp):
    """Real CCD centres (RA, Dec), FSCALE, GAIN, SATURATE of an exposure."""
    rows = []
    with fits.open(CAMPAIGN / "exposures" / f"{exp}p.fits.fz") as f:
        for c in range(40):
            h = f[c + 1].header
            ra, dec = WCS(h).all_pix2world([[32 + 1024.5, 2306.5]], 1)[0]
            rows.append((c, ra, dec, h["FSCALE"], h["GAIN"], h["SATURATE"]))
    return pd.DataFrame(rows, columns=["CCD", "RA", "DEC", "FSCALE", "GAIN", "SATURATE"])


def mean_direction(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    v = np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]).mean(1)
    return np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2] / np.linalg.norm(v)))


def stamps_for(exp, label, ccd_xy):
    """His 44 chip stamps and the 40 dictionary entries of one exposure."""
    canvases = ImSimKiDS.getKiDScanvases(float(label[0:7]), float(label[8:15]), id_exposure=0)
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(EXP_PSF / f"{exp}.tar") as t:
        t.extractall(tmp, filter="data")
        models = {int(p.stem.rsplit("-", 1)[1]): p for p in Path(tmp).rglob(f"star_split_ratio_80-{exp}-*.psf")}
        have = sorted(models)
        st = {}
        for c in range(40):
            src = c if c in models else min(have, key=lambda k: np.hypot(*(ccd_xy[k] - ccd_xy[c])))
            st[c] = fabpsf.stamp(models[src])[0].astype(np.float32)
    chips = {FULL_PLANE_KIDS[c]: st[c] for c in range(40)}
    for corner, beside in CORNERS.items():
        chips[corner] = chips[beside]
    entries = {}
    for c in range(40):
        canvas = canvases[FULL_PLANE_KIDS[c] - 1]
        local = canvas.wcs.local(canvas.true_center)
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(st[c], wcs=local), strict=False, use_sky_coords=True)
        entries[f"{exp}-{c}"] = {"VIGNET": st[c], "SHAPES": _hsm_columns(_hsm_row(st[c], m, local), "PSF")}
    missing = [c for c in range(40) if c not in models]
    return chips, entries, missing


def lattice(ra_lo, ra_hi, dec_lo, dec_hi, dec_mid):
    step_ra = STEP_DEC * np.cos(np.radians(OCT_DEC_MID)) / np.cos(np.radians(dec_mid)) / 3600
    ra = np.arange(ra_lo, ra_hi, step_ra)
    dec = np.arange(dec_lo, dec_hi, STEP_DEC / 3600)
    ra, dec = np.meshgrid(ra, dec)
    return ra.ravel(), dec.ravel(), step_ra * 3600


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tiles")
    p.add_argument("out")
    p.add_argument("psf_dict")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tiles = Path(a.tiles).read_text().split()
    ready = json.loads((CAMPAIGN / "READY.json").read_text())["tiles"]
    exps = sorted({int(e) for t in tiles for e in ready[t]})
    print(f"{len(tiles)} tiles, {len(exps)} exposures")

    # tiles: the real tile centres
    cen = []
    for t in tiles:
        h = fits.getheader(CAMPAIGN / "tiles" / f"CFIS.{t}.r.fits")
        ra, dec = WCS(h).all_pix2world([[h["NAXIS1"] / 2 + 0.5, h["NAXIS2"] / 2 + 0.5]], 1)[0]
        cen.append((f"{ra:.6f}", f"{dec:.6f}", t))
    np.save(out / "tile_centers.npy", np.array(cen, dtype=str).T)
    (out / "tiles.txt").write_text("\n".join(tiles) + "\n")

    # exposures: footprint centre, depth
    ccds = pd.read_parquet(CCDS)
    rows, geo = [], {}
    for e in exps:
        g = ccd_centres(e)
        ra, dec = mean_direction(g.RA, g.DEC)
        label = f"{ra:07.3f}-{dec:07.3f}"
        c = ccds[ccds.EXPOSURE == e].merge(g, on="CCD")
        rows.append(dict(label=label, EXPNUM=e, RA=ra, DEC=dec,
                         rms_twin_zp30=float(np.median(c.RMS * c.FSCALE))))
        geo[e] = g
    d = pd.DataFrame(rows)
    assert d.label.str.len().eq(15).all() and d.label.is_unique
    lo, hi = d.rms_twin_zp30.min(), d.rms_twin_zp30.max()
    d["rmsExpo_r"] = OCT_RMS[0] + (d.rms_twin_zp30 - lo) * (OCT_RMS[1] - OCT_RMS[0]) / (hi - lo)
    seeds = d.label.str.findall(r"\d+").apply(lambda x: sum(int(i) for i in x))
    d["seed_sum"] = seeds
    d[["label", "rmsExpo_r", "EXPNUM", "RA", "DEC", "rms_twin_zp30", "seed_sum"]].to_csv(out / "exposures.csv", index=False)
    print(d.describe())
    print(f"exposures sharing a noise seed (same digit sum): {int(seeds.duplicated(keep=False).sum())}")

    # PSF stamps and dictionary
    psf_dir = out / "psf_files"
    psf_dict, missing = {}, {}
    for _, r in d.iterrows():
        g = geo[r.EXPNUM]
        xy = {c: np.array([(g.RA[c] - r.RA) * np.cos(np.radians(r.DEC)), g.DEC[c] - r.DEC]) for c in range(40)}
        chips, entries, miss = stamps_for(r.EXPNUM, r.label, xy)
        dd = psf_dir / f"tile{r.label}_bandr"
        dd.mkdir(parents=True, exist_ok=True)
        for kids, s in chips.items():
            fits.PrimaryHDU(s).writeto(dd / f"psfIma_exp0_chip{kids - 1}.fits", overwrite=True)
        psf_dict.update(entries)
        if miss:
            missing[int(r.EXPNUM)] = miss
    with open(a.psf_dict, "wb") as f:
        pickle.dump(psf_dict, f)
    print(f"{len(psf_dict)} dictionary stamps; CCDs without a PSFEx model (filled from the nearest CCD): {missing}")

    # galaxy lattice over the tiles (each 0.51 deg square) and a margin
    tra = np.array([float(c[0]) for c in cen])
    tdec = np.array([float(c[1]) for c in cen])
    cosd = np.cos(np.radians(tdec))
    ra_lo, ra_hi = (tra - 0.32 / cosd).min(), (tra + 0.32 / cosd).max()
    dec_lo, dec_hi = tdec.min() - 0.32, tdec.max() + 0.32
    ra, dec, step_ra = lattice(ra_lo, ra_hi, dec_lo, dec_hi, np.median(tdec))
    print(f"lattice {ra.size} points, RA step {step_ra:.3f}\" raw "
          f"(E-W {step_ra * np.cos(np.radians(dec_hi)):.2f}-{step_ra * np.cos(np.radians(dec_lo)):.2f}\" on sky), Dec step {STEP_DEC}\"")
    cols = ["index", "zobs", "Re_arcsec", "BA", "shape/sersic_n", "PA_random", "g_SDSS_apparent_corr", "r_SDSS_apparent_corr"]
    sk = pd.concat([pd.read_feather(f, columns=cols) for f in SKILLS], ignore_index=True)
    # r_CFHT: MegaCam r from SDSS g, r (r_Mega = r_SDSS - 0.024 (g - r)_SDSS)
    sk["r_CFHT"] = sk.r_SDSS_apparent_corr - 0.024 * (sk.g_SDSS_apparent_corr - sk.r_SDSS_apparent_corr)
    sk = sk[sk.r_CFHT.between(*MAG_RANGE)].reset_index(drop=True)
    print(f"SKiLLS pool {len(sk)}; r_CFHT {sk.r_CFHT.min():.2f}-{sk.r_CFHT.max():.2f}")
    replace = ra.size > len(sk)
    print(f"drawing {ra.size} of {len(sk)}, with replacement: {replace}")
    pick = sk.iloc[np.random.default_rng(SEED).choice(len(sk), size=ra.size, replace=replace)].reset_index(drop=True)
    cat = pd.DataFrame({
        "index": np.arange(ra.size), "skills_index": pick["index"].to_numpy(),
        "ra": ra, "dec": dec, "r_CFHT": pick.r_CFHT.to_numpy(),
        "Re_arcsec": pick.Re_arcsec.to_numpy(), "shape/sersic_n": pick["shape/sersic_n"].to_numpy(),
        "BA": pick.BA.to_numpy(), "PA_random": pick.PA_random.to_numpy(), "zobs": pick.zobs.to_numpy(),
    })
    cat.to_feather(out / "galaxies.feather")
    print(f"catalogue {len(cat)} rows -> {out / 'galaxies.feather'}")


if __name__ == "__main__":
    main()
