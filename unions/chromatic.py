"""Colour-dependent PSF for the twin simulations (`chromatic:` in the config).

Each galaxy and star is drawn through the photon-weighted sum of copies of its
CCD's PSFEx model at a few wavelengths across MegaCam r, each copy dilated,
sheared and shifted as the PSF changes with wavelength: seeing, the MegaCam
wide-field-corrector optics tensor fitted on 716 real UNIONS exposures, and
Maunakea refraction toward the zenith at the exposure's airmass and parallactic
angle. The PSFEx model stands for the PSF at the reference wavelength 644.20 nm.

With `chromatic: {draw: false}` the spectra and truth_sed.parquet are written but
every object is drawn through the colour-blind PSF, for the colour-off half of a pair.

This is narcissus's `SpectralPsf` (narcissus.images.psf.chromatic, branch
feat/chromatic-image-sims) without its jax dependency: galaxy spectra are
non-negative mixes of the five Blanton & Roweis templates fitted to the SKiLLS
SDSS ugriz magnitudes at the true redshift, star spectra the Pickles template
nearest in SDSS ugri colour, both read from data/chromatic_lut.npz
(`unions.make_chromatic_lut`). Each object's spectral moments on ShapePipe's
scale (b_ln = -<ln(lam / 644.20 nm)>, V_DCR = variance of the refraction at
z = 45 deg over its photons) go to truth_sed.parquet, which ShapePipe's
colour-corrected PSF reads through SP_TRUTH_SED.
"""

import math
import os
from pathlib import Path

import galsim
import numpy as np
from scipy.optimize import nnls

LUT = Path(__file__).parent / "data" / "chromatic_lut.npz"
LAM_REF_NM = 644.20
LATITUDE_DEG = 19.825252
AIR = dict(pressure=61.5, temperature=275.0, H2O_pressure=0.2)  # Maunakea, kPa / K

# MegaCam r.MP9602 chromatic PSF fitted on 716 real UNIONS exposures (CosmoStat/shapepipe
# MEGACAM_CALIBRATED_PHYS); narcissus MEGACAM_R_OPTICS. With l = ln(lam / LAM_REF_NM):
# T(lam) = T_ref exp(-SIZE_SLOPE l) - t_opt l, g(lam) = -(m1_opt, m2_opt) l / T_ref, and
# refraction sqrt(DCR_SCALE) times the textbook value. Tensors [arcsec^2] are
# (constant, per deg of focal-plane x, per deg of focal-plane y).
SIZE_SLOPE = 0.9504
T_OPT = (-0.00125, 0.04149, 0.03618)
M1_OPT = (-0.00632, 0.01715, 0.00155)
M2_OPT = (-0.00179, -0.00735, 0.00717)
DCR_SCALE = 1.13


def refraction_arcsec(lam_nm, zenith_deg):
    """Atmospheric refraction [arcsec] at Maunakea."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    return galsim.dcr.get_refraction(lam, zenith_deg * galsim.degrees, **AIR) * (
        galsim.radians / galsim.arcsec)


def galaxy_weights(lut, z, mags, frac_err=0.05):
    """Photon weights (N, K) of galaxies with redshifts z and SDSS ugriz AB mags (N, 5)."""
    flux = 10.0 ** (-0.4 * np.asarray(mags, dtype=np.float64))
    iz = np.clip(np.rint(np.asarray(z) / 0.01).astype(int) - 1, 0, lut["z"].size - 1)
    gal_flux, rates = lut["gal_flux"], lut["gal_rates"]
    out = np.empty((len(flux), rates.shape[2]), dtype=np.float32)
    for i in range(len(flux)):
        coef, _ = nnls(gal_flux[:, iz[i], :].T / (frac_err * flux[i])[:, None], np.ones(flux.shape[1]))
        w = coef @ rates[:, iz[i], :]
        out[i] = w / w.sum()
    return out


def star_templates(lut, mags):
    """Index of the Pickles template nearest each star's SDSS ugri colours (mags (N, 4))."""
    m = np.asarray(mags, dtype=np.float64)
    c = lut["star_colours"]
    d = (m - m.mean(1, keepdims=True))[:, None, :] - (c - c.mean(1, keepdims=True))[None]
    return np.argmin(np.sum(d**2, axis=-1), axis=1)


def spectral_moments(lam, weights):
    """ShapePipe's (b_ln, V_DCR) of each row of photon weights over wavelengths lam."""
    b_ln = -(weights @ np.log(lam / LAM_REF_NM))
    r = refraction_arcsec(lam, 45.0) - refraction_arcsec(LAM_REF_NM, 45.0)
    mean = weights @ r
    return b_ln, weights @ r**2 - mean**2


def focal_plane_deg(ccd, x, y):
    """Focal-plane position [deg] of 1-based trimmed pixel (x, y) on MegaCam CCD ccd,
    in ShapePipe's frame (narcissus megacam_focal_plane_deg)."""
    nx, ny, gap_x, gap_y = 2048.0, 4612.0, 70.0, 425.0
    row, col = divmod(ccd, 9) if ccd < 36 else (1 + (ccd - 36) // 2, 9 * (ccd % 2) - (ccd + 1) % 2)
    cx = (col - 4) * (gap_x + nx) + 1024.5
    cy = (1 - row) * (gap_y + ny) + 2306.5
    sign = -1.0 if (ccd < 18 or ccd in (36, 37)) else 1.0
    deg = 0.187 / 3600.0
    return (cx + sign * (x - 1024.5)) * deg, (cy + sign * (y - 2306.5)) * deg


def _hours(value):
    s = str(value).strip()
    sign = -1.0 if s.startswith("-") else 1.0
    parts = [float(p) for p in s.lstrip("+-").split(":")]
    return sign * (parts[0] + sum(p / 60.0 ** (k + 1) for k, p in enumerate(parts[1:])))


def geometry(header):
    """(zenith, parallactic angle North through East) [deg] of an exposure, from its
    AIRMASS, HA [hours, sexagesimal] and DEC_DEG."""
    zenith = math.degrees(math.acos(1.0 / max(float(header["AIRMASS"]), 1.0)))
    ha = math.radians(15.0 * _hours(header["HA"]))
    dec, lat = math.radians(float(header["DEC_DEG"])), math.radians(LATITUDE_DEG)
    q = math.atan2(math.sin(ha) * math.cos(lat),
                   math.sin(lat) * math.cos(dec) - math.cos(lat) * math.sin(dec) * math.cos(ha))
    return zenith, math.degrees(q)


class SpectralPsf:
    """Per-object PSF: the reference PSF summed over each object's spectrum.

    ``weights`` (S, K) are photon weights per spectrum on the LUT's K wavelength bins;
    each spectrum is drawn at ``n_render`` wavelengths, the photon-weighted means of
    ``n_render`` contiguous groups of bins.
    """

    def __init__(self, lam, weights, n_render=5):
        w = np.asarray(weights, dtype=np.float64)
        groups = np.array_split(np.arange(w.shape[1]), n_render)
        self.w = np.stack([w[:, g].sum(1) for g in groups], axis=1)
        self.lam = np.stack([w[:, g] @ lam[g] for g in groups], axis=1) / np.where(self.w > 0, self.w, 1.0)

    def render(self, psf_ref, sed, t_ref, zenith_deg, parallactic_deg, fp_deg):
        """Unit-flux PSF of spectrum ``sed`` in sky coordinates (+West, +North) [arcsec].

        ``psf_ref`` is the PSF at the reference wavelength, ``t_ref`` its adaptive
        trace [arcsec^2], ``fp_deg`` the focal-plane position for the optics tensor.
        """
        keep = self.w[sed] > 0
        lam, w = self.lam[sed][keep], self.w[sed][keep]
        ell = np.log(lam / LAM_REF_NM)

        def tensor(c):
            return c[0] + c[1] * fp_deg[0] + c[2] * fp_deg[1]

        scale = np.sqrt(np.exp(-SIZE_SLOPE * ell) - tensor(T_OPT) * ell / t_ref)
        g1 = -tensor(M1_OPT) * ell / t_ref
        g2 = -tensor(M2_OPT) * ell / t_ref
        shift = math.sqrt(DCR_SCALE) * (refraction_arcsec(lam, zenith_deg) - refraction_arcsec(LAM_REF_NM, zenith_deg))
        shift -= np.sum(w * shift)
        q = math.radians(parallactic_deg)
        parts = [psf_ref.shear(g1=a, g2=b).dilate(c).shift(-s * math.sin(q), s * math.cos(q)) * f
                 for a, b, c, s, f in zip(g1, g2, scale, shift, w)]
        return parts[0] if len(parts) == 1 else galsim.Add(parts)


def setup(cfg, truth, stars, shared):
    """The SpectralPsf of a run and each galaxy's and star's row in it.

    Galaxies take rows 0..N-1, stars the 28 Pickles rows after them. Writes
    shared/seds.npz and shared/truth_sed.parquet (RA, DEC, MAG_R, IS_STAR, B_LN, V_DCR
    of every galaxy then every star) on first use.
    """
    import pandas as pd

    lut = dict(np.load(cfg.get("lut") or LUT))
    path = shared / "seds.npz"
    if path.exists():
        with np.load(path) as f:
            weights, gal_sed, star_sed = f["weights"], f["gal_sed"], f["star_sed"]
    else:
        mags = np.column_stack([np.asarray(truth[f"SDSS_{b}"]) for b in "UGRIZ"])
        gal_w = galaxy_weights(lut, np.asarray(truth["Z_TRUE"]), mags)
        star_rates = lut["star_rates"] / lut["star_rates"].sum(1, keepdims=True)
        weights = np.concatenate([gal_w, star_rates.astype(np.float32)])
        gal_sed = np.arange(len(truth), dtype=np.int64)
        star_sed = len(truth) + (
            star_templates(lut, np.column_stack([np.asarray(stars[f"SDSS_{b}"]) for b in "UGRI"]))
            if stars is not None else np.empty(0, dtype=np.int64))
        b_ln, v_dcr = spectral_moments(lut["lam"], weights.astype(np.float64))
        rows = [(truth, gal_sed, False)] + ([(stars, star_sed, True)] if stars is not None else [])
        pd.DataFrame({
            "RA": np.concatenate([np.asarray(t["RA"]) for t, _, _ in rows]),
            "DEC": np.concatenate([np.asarray(t["DEC"]) for t, _, _ in rows]),
            "MAG_R": np.concatenate([np.asarray(t["MAG_R"]) for t, _, _ in rows]),
            "IS_STAR": np.concatenate([np.full(len(t), s) for t, _, s in rows]),
            "B_LN": np.concatenate([b_ln[i] for _, i, _ in rows]),
            "V_DCR": np.concatenate([v_dcr[i] for _, i, _ in rows]),
        }).to_parquet(shared / "truth_sed.parquet")
        tmp = shared / f"seds.{os.getpid()}.npz"
        np.savez(tmp, weights=weights, gal_sed=gal_sed, star_sed=star_sed)
        tmp.replace(path)
    return SpectralPsf(lut["lam"], weights, int(cfg.get("n_render", 5))), gal_sed, star_sed
