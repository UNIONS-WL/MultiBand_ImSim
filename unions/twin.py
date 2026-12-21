"""UNIONS twin image simulations.

Re-simulate a real ShapePipe campaign with known shear. Every CCD of every real
exposure keeps its WCS (overscan trimmed), zero point, weight and flag maps,
and gets SKiLLS galaxies built by MultiBand_ImSim's own galaxy construction,
sheared, convolved with the PSFEx model ShapePipe fitted to the real exposure
on that CCD, plus Gaussian noise at the CCD's measured sky rms on zero
background. The noise depends on exposure and CCD only, so all shear branches
share it. Exposures are coadded onto the real tiles' pixel grids with SWarp,
as the real tiles are. The output is ShapePipe's image-simulation input layout
(see README.md).

    python -m unions.twin unions/config.yaml [-j N] [--tiles 205.239 206.239]
        [--shard I N]

`--shard I N` draws only every N-th exposure (offset I) and stops; shards can
run at once on separate machines, and a final run without it coadds the tiles
and writes the PSF dictionary.
"""

import argparse
import glob
import os
import pickle
import re
import shutil
import subprocess
import tarfile
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import galsim
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import yaml
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree
from shapepipe.modules.psfex_interp_package.psfex_interp import (
    PSFExInterpolator,
    _hsm_columns,
    _hsm_row,
)

from modules.ImSimObject import (
    Q_MAX,
    Q_MIN,
    SERSIC_N_MAX,
    SERSIC_N_MIN,
    TRUNC_FACTOR,
    _build_galaxy_model,
)

warnings.simplefilter("ignore", FITSFixedWarning)

N_CCD = 40
CCD_NX, CCD_NY = 2048, 4612
OVERSCAN_X = 32  # DATASEC [33:2080,1:4612] of the raw 2112x4644 CCDs
STAMP_MAX = 256  # galaxy stamp size cap, pixels


# --- configuration and layout ---------------------------------------------

def branch_shear(name, shear):
    """(g1, g2) of a branch named 1{z,p,m}2{z,p,m}."""
    sign = {"z": 0.0, "p": 1.0, "m": -1.0}
    return sign[name[1]] * shear, sign[name[3]] * shear


class BranchSpec(NamedTuple):
    """Shear specification of one branch.

    When ``z_range`` is ``None``, every galaxy receives ``g``. Otherwise galaxies
    with ``z_lo <= z < z_hi`` receive ``g`` and all other galaxies receive ``g_bg``.
    """

    g: tuple[float, float]
    g_bg: tuple[float, float] = (0.0, 0.0)
    z_range: tuple[float, float] | None = None


def galaxy_shear(spec, z):
    """Shear ``(g1, g2)`` applied to a galaxy at redshift ``z`` under ``spec``."""
    if spec.z_range is None:
        return spec.g
    z_lo, z_hi = spec.z_range
    return spec.g if (z_lo <= z < z_hi) else spec.g_bg


def parse_branches(cfg):
    """Map branch names to :class:`BranchSpec` from ``cfg``.

    Constant-shear branches come from ``cfg["branches"]``. When ``cfg["z_slices"]``
    is present (a list of ``[z_lo, z_hi]`` pairs), redshift-sliced branches are
    added for each slice ``a``:

    - ``slice_background: minus`` (default, DES Y3 style): ``1p2z_z{a}`` with
      ``(+g, 0)`` in the slice and ``(-g, 0)`` outside, and ``1z2p_z{a}`` with
      ``(0, +g)`` in the slice and ``(0, -g)`` outside.
    - ``slice_background: zero`` (paired ±g around zero): ``1p2z_z{a}``,
      ``1m2z_z{a}``, ``1z2p_z{a}``, ``1z2m_z{a}`` with ``(0, 0)`` outside.
    """
    shear = float(cfg["shear"])
    branches = {b: BranchSpec(branch_shear(b, shear)) for b in cfg["branches"]}
    z_slices = cfg.get("z_slices")
    if z_slices:
        bg_mode = cfg.get("slice_background", "minus")
        if bg_mode not in ("minus", "zero"):
            raise ValueError(f"slice_background must be 'minus' or 'zero', got {bg_mode!r}")
        for idx, pair in enumerate(z_slices):
            z_range = (float(pair[0]), float(pair[1]))
            if z_range[0] >= z_range[1]:
                raise ValueError(f"z_slices[{idx}] must have z_lo < z_hi, got {pair!r}")
            if bg_mode == "minus":
                branches[f"1p2z_z{idx}"] = BranchSpec((shear, 0.0), (-shear, 0.0), z_range)
                branches[f"1z2p_z{idx}"] = BranchSpec((0.0, shear), (0.0, -shear), z_range)
            else:
                for base in ("1p2z", "1m2z", "1z2p", "1z2m"):
                    branches[f"{base}_z{idx}"] = BranchSpec(
                        branch_shear(base, shear), (0.0, 0.0), z_range
                    )
    return branches


class Run:
    """Paths and campaign inputs of one run."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.campaign = Path(cfg["campaign_dir"])
        self.root = Path(cfg["output_root"])
        tag = f"{cfg['layout']}_{cfg['sim_num']}"
        self.shared = self.root / f"{tag}_shared"
        self.work_id = f"run-{os.getpid()}"
        self.branches = parse_branches(cfg)
        self.sim = {b: self.root / f"{b}_{tag}" for b in self.branches}
        # tile ID -> (real header, exposures it coadds)
        self.tiles = {}
        for path in sorted(glob.glob(str(self.campaign / "tiles/CFIS.*.r.fits"))):
            tile = re.search(r"CFIS\.(\d{3}\.\d{3})\.r\.fits", path).group(1)
            header = fits.getheader(path)
            history = [str(h).strip() for h in header["HISTORY"]]
            exps = [re.search(r"(\d{7})p\.fits", h).group(1) for h in history]
            self.tiles[tile] = (header, exps)
        self.build = cfg.get("tiles") or list(self.tiles)  # the tiles simulated
        self.exposures = sorted({e for t in self.build for e in self.tiles[t][1]})

    def exp_path(self, exp, kind=""):
        return self.campaign / "exposures" / f"{exp}p{kind}.fits.fz"


def tile_name(tile):
    return tile.replace(".", "-")


# --- truth catalogue -----------------------------------------------------------

def footprint(run, scale):
    """Tangent-plane WCS at the campaign centre with pixel `scale` (deg), each
    tile's (WCS, nx, ny), and the footprint's bounding box in that plane."""
    centres = []
    walls = {}
    for tile, (header, _) in run.tiles.items():
        w = WCS(header)
        walls[tile] = (w, header["NAXIS1"], header["NAXIS2"])
        centres.append(w.all_pix2world([[header["NAXIS1"] / 2, header["NAXIS2"] / 2]], 1)[0])
    centres = np.array(centres)
    lat = WCS(naxis=2)
    lat.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    lat.wcs.crval = [np.median(centres[:, 0]), np.median(centres[:, 1])]
    lat.wcs.crpix = [0.0, 0.0]
    lat.wcs.cdelt = [-scale, scale]
    corners = []
    for w, nx, ny in walls.values():
        c = w.all_pix2world([[0.5, 0.5], [nx + 0.5, 0.5], [0.5, ny + 0.5], [nx + 0.5, ny + 0.5]], 1)
        corners.append(lat.all_world2pix(c, 1))
    corners = np.concatenate(corners)
    return lat, walls, np.floor(corners.min(0)), np.ceil(corners.max(0))


def in_footprint(walls, ra, dec):
    keep = np.zeros(np.size(ra), bool)
    for w, nx, ny in walls.values():
        x, y = w.all_world2pix(ra, dec, 1)
        keep |= (x > 0.5) & (x < nx + 0.5) & (y > 0.5) & (y < ny + 0.5)
    return keep


def lattice(run):
    """Sky lattice over the union of the tiles, as (ra, dec) in degrees."""
    lat, walls, lo, hi = footprint(run, run.cfg["grid_spacing_arcsec"] / 3600)
    i, j = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
    ra, dec = lat.all_pix2world(i.ravel(), j.ravel(), 1)
    keep = in_footprint(walls, ra, dec)
    return ra[keep], dec[keep]


def exposure_hulls(run, lat, margin=30 / 3600):
    """Each exposure's CCDs as a convex hull in the tangent plane of `lat`,
    as its half-plane equations (a, b, c: a x + b y + c <= 0 inside) grown by
    `margin` (deg) on every side, and the corners of the box around them all."""
    hulls, corners = [], []
    for exp in run.exposures:
        with fits.open(run.exp_path(exp)) as f:
            ccds = [WCS(ccd_header(f[c + 1].header)) for c in range(N_CCD)]
        sky = np.concatenate([w.all_pix2world([[0.5, 0.5], [CCD_NX + 0.5, 0.5], [0.5, CCD_NY + 0.5],
                                               [CCD_NX + 0.5, CCD_NY + 0.5]], 1) for w in ccds])
        xy = lat.all_world2pix(sky, 1)
        hull = ConvexHull(xy).equations.copy()
        hull[:, 2] -= margin / abs(lat.wcs.cdelt[1])
        hulls.append(hull)
        corners.append(xy)
    corners = np.concatenate(corners)
    pad = margin / abs(lat.wcs.cdelt[1])
    return hulls, corners.min(0) - pad, corners.max(0) + pad


def in_hulls(hulls, x, y):
    keep = np.zeros(np.size(x), bool)
    for h in hulls:
        keep |= np.all([a * x + b * y + c <= 0 for a, b, c in h], axis=0)
    return keep


def transplant(run, ra, dec):
    """Move sky positions from their own patch onto the campaign: the offsets
    in the tangent plane at the patch centre become offsets in the tangent
    plane at the campaign centre, so separations are kept. `patch_centre:`
    ([ra, dec], deg) names the point of the patch that lands on the campaign
    centre; the default is the middle of the patch. Returns the moved (ra, dec)
    and which of them fall on the exposures."""
    lat, *_ = footprint(run, 1 / 3600)
    src = lat.deepcopy()
    src.wcs.crval = run.cfg.get("patch_centre") or [
        0.5 * (ra.min() + ra.max()), 0.5 * (dec.min() + dec.max())]
    x, y = src.all_world2pix(ra, dec, 1)
    ra2, dec2 = lat.all_pix2world(x, y, 1)
    hulls, *_ = exposure_hulls(run, lat)
    return ra2, dec2, in_hulls(hulls, x, y)


def read_skills(cfg, cols):
    parts = []
    for path in sorted(glob.glob(cfg["skills"])):
        t = feather.read_table(path, columns=cols).to_pandas()
        mag = t[cfg["mag_column"]]
        parts.append(t[(mag >= cfg["mag_range"][0]) & (mag < cfg["mag_range"][1])])
    return pd.concat(parts, ignore_index=True)


def group_offsets(ra, dec, link):
    """Offsets (du, dv) in arcsec (+u West, +v North) of each galaxy from the
    centroid of its friends-of-friends group with linking length ``link`` arcsec."""
    ra, dec = np.radians(ra), np.radians(dec)
    xyz = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    i, j = cKDTree(xyz).query_pairs(2 * np.sin(np.radians(link / 3600) / 2), output_type="ndarray").T
    n = len(ra)
    n_grp, grp = connected_components(coo_matrix((np.ones(len(i), bool), (i, j)), (n, n)), directed=False)
    size = np.bincount(grp, minlength=n_grp)
    c = np.column_stack([np.bincount(grp, v, n_grp) for v in xyz.T])
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    d = np.degrees(xyz - c[grp]) * 3600
    west = np.column_stack([np.sin(ra), -np.cos(ra), np.zeros(n)])
    north = np.column_stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    du, dv = (d * west).sum(1), (d * north).sum(1)
    print(f"shear_positions: {n} galaxies in {n_grp} groups, largest {size.max()}, "
          f"{(size[grp] == 1).mean():.3f} alone, offsets rms {np.sqrt((du**2 + dv**2).mean()):.2f} "
          f"max {np.hypot(du, dv).max():.1f} arcsec", flush=True)
    return du, dv


def make_truth(run):
    """Input galaxies. `layout: grid`: lattice positions with SKiLLS galaxies
    drawn at random and random position angles. `layout: skills`: every SKiLLS
    galaxy in `mag_range` at its own position and position angle, its patch
    moved onto the campaign and kept over the exposures (`transplant`), so blending is SKiLLS's.
    With `shear_positions: {link_arcsec: L}` each branch also shears the positions of the
    galaxies within a friends-of-friends group about its centroid, as lensing does: GRP_DU
    and GRP_DV hold the unsheared offsets, and RA, DEC stay unsheared."""
    cfg = run.cfg
    z_col = cfg.get("z_column", "zobs")
    cols = ["index", "Re_arcsec", "BA", "shape/sersic_n", cfg["mag_column"], z_col]
    rng = np.random.default_rng([cfg["seed"], 0])
    if cfg["layout"] == "grid":
        ra, dec = lattice(run)
        skills = read_skills(cfg, cols)
        pick = skills.iloc[rng.choice(len(skills), size=ra.size, replace=False)]
        pa = rng.uniform(0, 180, ra.size)
    else:
        skills = read_skills(cfg, cols + ["ra", "dec", "PA_random"])
        ra, dec, on = transplant(run, skills["ra"].to_numpy(), skills["dec"].to_numpy())
        pick, ra, dec = skills[on], ra[on], dec[on]
        pa = pick["PA_random"].to_numpy()
    q = np.clip(pick["BA"].to_numpy(), Q_MIN, Q_MAX)
    g = (1 - q) / (1 + q)
    mag = pick[cfg["mag_column"]].to_numpy()
    grp = {}
    if cfg.get("shear_positions"):
        grp = dict(zip(("GRP_DU", "GRP_DV"), group_offsets(ra, dec, cfg["shear_positions"]["link_arcsec"])))
    return Table(
        {
            "ID": np.arange(ra.size),
            "RA": ra,
            "DEC": dec,
            "SKILLS_INDEX": pick["index"].to_numpy().astype(np.int64),
            "Z_TRUE": pick[z_col].to_numpy().astype(np.float64),
            "MAG_R": mag,
            "FLUX_ZP30": 10 ** (-0.4 * (mag - 30)),
            "SERSIC_N": np.clip(pick["shape/sersic_n"].to_numpy(), SERSIC_N_MIN, SERSIC_N_MAX),
            "RE_ARCSEC": pick["Re_arcsec"].to_numpy(),
            "HLR_ARCSEC": pick["Re_arcsec"].to_numpy() * np.sqrt(q),
            "Q": q,
            "PA_DEG": pa,
            "G1_INT": g * np.cos(np.radians(2 * pa)),
            "G2_INT": g * np.sin(np.radians(2 * pa)),
            **grp,
        },
        meta={
            "LAYOUT": cfg["layout"],
            "MAGCOL": cfg["mag_column"],
            "SEED": cfg["seed"],
            "COMMENT": [
                "Shapes are reduced shears g in GalSim's local sky frame:"
                " +u West, +v North; PA_DEG is measured from +u toward +v.",
                "Galaxies are built by MultiBand_ImSim's _build_galaxy_model:"
                " HLR_ARCSEC = RE_ARCSEC * sqrt(Q) is the circularised Sersic"
                f" half-light radius, truncated at {TRUNC_FACTOR} HLR; FLUX_ZP30 is"
                " the untruncated profile's flux, so the drawn flux is the part"
                " inside the truncation.",
            ],
        },
    )


def _load_star_catalogues(cfg):
    """Load one or more TRILEGAL star catalogues filtered to ``cfg['mag_range']``.

    Returns a list of ``(name, native_density_per_deg2, DataFrame)`` tuples
    sorted by ``native_density_per_deg2``.
    """
    raw = cfg.get("catalogues")
    if raw is None:
        raw = [cfg["catalogue"]]
    elif isinstance(raw, str):
        raw = [raw]
    paths = []
    for entry in raw:
        matched = sorted(glob.glob(str(entry)))
        paths.extend(matched if matched else [str(entry)])
    if not paths:
        raise ValueError("star_population matched no catalogues")
    lo_m, hi_m = cfg["mag_range"]
    cats = []
    for p in paths:
        df = feather.read_table(p).to_pandas()
        m_area = re.search(r"_([\d.]+)deg2_", Path(p).name)
        if not m_area:
            raise ValueError(f"Cannot parse area in deg^2 from star catalogue name: {p}")
        area = float(m_area.group(1))
        df = df[(df["r"] >= lo_m) & (df["r"] < hi_m)]
        cats.append((Path(p).name, len(df) / area, df))
    cats.sort(key=lambda item: item[1])
    return cats


def _sample_tile_densities(spec, n_tiles, rng):
    """Draw ``n_tiles`` stellar densities (stars / deg^2) from ``spec``."""
    if np.ndim(spec) == 0:
        return np.full(n_tiles, float(spec), dtype=float)
    vals = np.sort(np.asarray(spec, dtype=float))
    if vals.size == 0 or np.any(vals < 0):
        raise ValueError(f"tile_density_per_deg2 must be non-negative, got {spec!r}")
    if vals.size == 1:
        return np.full(n_tiles, float(vals[0]), dtype=float)
    knots = np.linspace(0.0, 1.0, vals.size)
    return np.interp(rng.uniform(0.0, 1.0, size=n_tiles), knots, vals)


def make_stars(run):
    """Input stars (`star_population:` in the config).

    With a single ``catalogue:`` and no ``tile_density_per_deg2:``, places stars
    uniformly at random over the exposures at the catalogue's native density.
    With ``tile_density_per_deg2:`` (a scalar or quantile sequence, paired with
    ``catalogue:`` or ``catalogues:``), draws one stellar density per tile from
    that distribution, thins a uniform Poisson process on each tile's Voronoi
    cell to hit that density exactly, and draws each tile's magnitudes from the
    catalogue whose native density is closest to the tile's drawn density.
    """
    cfg = run.cfg["star_population"]
    cats = _load_star_catalogues(cfg)
    lat, walls, *_ = footprint(run, 1 / 3600)
    hulls, lo, hi = exposure_hulls(run, lat)
    box = np.prod(hi - lo) / 3600 ** 2  # deg^2, tangent plane
    rng = np.random.default_rng([run.cfg["seed"], 1])

    density_spec = cfg.get("tile_density_per_deg2")
    if density_spec is None:
        if len(cats) != 1:
            raise ValueError(
                "star_population with multiple catalogues requires tile_density_per_deg2"
            )
        name, dens, cat = cats[0]
        n = rng.poisson(dens * box)
        x, y = rng.uniform(lo[0], hi[0], n), rng.uniform(lo[1], hi[1], n)
        ra, dec = lat.all_pix2world(x, y, 1)
        on = in_hulls(hulls, x, y)
        pick = cat.iloc[rng.choice(len(cat), size=on.sum())]
        mag = pick["r"].to_numpy()
        return Table(
            {
                "ID": np.arange(on.sum()),
                "RA": ra[on],
                "DEC": dec[on],
                "CATALOGUE_INDEX": pick["index"].to_numpy().astype(np.int64),
                "MAG_R": mag,
                "FLUX_ZP30": 10 ** (-0.4 * (mag - 30)),
                "TILE_DENSITY": np.full(on.sum(), dens, dtype=np.float64),
            },
            meta={"CATALOG": name, "SEED": run.cfg["seed"]},
        )

    tile_names = sorted(walls)
    tile_centres_sky = np.array([
        walls[t][0].all_pix2world([[walls[t][1] / 2.0, walls[t][2] / 2.0]], 1)[0]
        for t in tile_names
    ])
    tile_xy = lat.all_world2pix(tile_centres_sky, 1)
    tile_dens = _sample_tile_densities(density_spec, len(tile_names), rng)
    rho_max = float(tile_dens.max())

    n_cand = rng.poisson(rho_max * box) if rho_max > 0 else 0
    x, y = rng.uniform(lo[0], hi[0], n_cand), rng.uniform(lo[1], hi[1], n_cand)
    on = in_hulls(hulls, x, y)
    x, y = x[on], y[on]

    if len(x):
        _, tile_idx = cKDTree(tile_xy).query(np.column_stack((x, y)), k=1)
        keep = rng.uniform(0.0, 1.0, size=len(x)) < (tile_dens[tile_idx] / rho_max)
        x, y, tile_idx = x[keep], y[keep], tile_idx[keep]
    else:
        tile_idx = np.empty(0, dtype=np.int64)

    n_keep = len(x)
    ra, dec = lat.all_pix2world(x, y, 1) if n_keep else (np.empty(0), np.empty(0))
    native_dens = np.array([c[1] for c in cats], dtype=float)
    cat_for_tile = np.argmin(np.abs(tile_dens[:, None] - native_dens[None, :]), axis=1)

    mag = np.empty(n_keep, dtype=np.float64)
    cat_idx = np.empty(n_keep, dtype=np.int64)
    star_tile_dens = tile_dens[tile_idx] if n_keep else np.empty(0, dtype=np.float64)
    for ci, (_, _, df) in enumerate(cats):
        mask = (cat_for_tile[tile_idx] == ci) if n_keep else np.zeros(0, dtype=bool)
        m_n = int(mask.sum())
        if m_n:
            pick = df.iloc[rng.choice(len(df), size=m_n)]
            mag[mask] = pick["r"].to_numpy()
            cat_idx[mask] = pick["index"].to_numpy().astype(np.int64)

    return Table(
        {
            "ID": np.arange(n_keep),
            "RA": ra,
            "DEC": dec,
            "CATALOGUE_INDEX": cat_idx,
            "MAG_R": mag,
            "FLUX_ZP30": 10 ** (-0.4 * (mag - 30)),
            "TILE_DENSITY": star_tile_dens,
        },
        meta={
            "CATALOG": ",".join(c[0] for c in cats),
            "SEED": run.cfg["seed"],
            "RHOMEAN": float(tile_dens.mean()),
        },
    )


# --- PSF --------------------------------------------------------------------
#
# Each CCD's PSF is a CcdPsf built from the PSFEx model ShapePipe fitted to the
# real exposure's stars on that CCD (`psf.psfex_models` in the config). Its
# basis already holds the pixel response (PSF_SAMP = 1), so it is drawn without
# one (`method="no_pixel"`). `vary: false` takes the model at the CCD centre as
# the PSF everywhere on the CCD (the dictionary stamp is then exact);
# `vary: true` (default) evaluates it at each galaxy, as ShapePipe's
# multi-epoch psfex_interp does, and ShapePipe is handed `{shared}/psfex/` or
# fits PSFEx to simulated stars.

PSFEX_PATTERN = "star_split_ratio_80"  # ShapePipe's ME_DOT_PSF_PATTERN
PSF_CHUNK = 256  # positions per PSFEx evaluation
PSFEX_STAR_THRESH, PSFEX_CHI2_THRESH = 22, 2  # ShapePipe's v2 psfex_interp gate


def hsm_sky(stamp, local):
    """HSM moments in the sky frame, as ShapePipe measures PSFs and stars."""
    return galsim.hsm.FindAdaptiveMom(
        galsim.Image(stamp, wcs=local), strict=False, use_sky_coords=True)


def psfex_name(exp, ccd):
    return f"{PSFEX_PATTERN}-{int(exp)}-{ccd}.psf"


def read_psfex(source, exp, ccd):
    """A real exposure's PSFEx model for one CCD, from the exposure's persisted
    PSF tar (`{source}/{exp}.tar`, as ShapePipe's exp_persist writes it)."""
    with tarfile.open(Path(source) / f"{int(exp)}.tar") as t:
        return fits.HDUList.fromstring(t.extractfile(psfex_name(exp, ccd)).read())


def psfex_in_sim_frame(hdul):
    """The model with its polynomial origin moved from the real CCD's pixel
    frame (overscan included, where ShapePipe fitted it) to the trimmed CCD's."""
    hdul[1].header["POLZERO1"] -= OVERSCAN_X
    return hdul


def psfex_stamps(path, x, y):
    """The PSFEx model in `path` at pixels (x, y) of its frame, by ShapePipe's
    own interpolation (PSFExInterpolator.interpsfex), ungated, unit sum."""
    gate = SimpleNamespace(_star_thresh=0, _chi2_thresh=np.inf, _w_log=None)
    stamps = PSFExInterpolator.interpsfex(gate, str(path), np.column_stack([x, y]))
    return stamps / stamps.sum(axis=(1, 2), keepdims=True)


def pixel_profile(stamp):
    """A stamp as a profile in pixel units, centred on its central pixel.

    Uses ``Lanczos(15)`` rather than GalSim's default ``Quintic`` interpolant:
    ``Quintic`` attenuates high-k modes anisotropically (axis vs diagonal),
    biasing ``no_pixel`` metacalibration ``m_1`` by ``-1.7e-3`` (``m_2`` by
    ``-0.6e-3``), whereas ``Lanczos(15)`` matches the analytic PSF to ``< 1e-4``.
    """
    return galsim.InterpolatedImage(
        galsim.Image(stamp, scale=1.0),
        normalization="flux",
        x_interpolant=galsim.Lanczos(15),
    )


class CcdPsf:
    """The PSF of one CCD: the dictionary stamp, the drawing method, metadata
    for the CCD table, and `at`, the PSF at image positions in sky units."""

    def __init__(self, stamp, method, row, pixel=None, model=None):
        self.stamp, self.method, self.row = stamp, method, row
        self._pixel, self._model = pixel, model

    def at(self, x, y, locals_):
        """Yield the PSF profile at each 1-based image position (x, y), through
        its local WCS. One position's profile is held at a time: an interpolated
        stamp's cached Fourier transform is of order a megabyte."""
        if self._model is None:
            yield from (lw.toWorld(self._pixel) for lw in locals_)
            return
        for k in range(0, len(locals_), PSF_CHUNK):
            c = slice(k, k + PSF_CHUNK)
            # ShapePipe's multi-epoch interpolation evaluates at 0-based pixels
            stamps = psfex_stamps(self._model, np.asarray(x[c]) - 1, np.asarray(y[c]) - 1)
            yield from (lw.toWorld(pixel_profile(st)) for st, lw in zip(stamps, locals_[c]))


def passes_gate(header):
    """Whether ShapePipe's v2 gate accepts a PSFEx model, from its header."""
    return header["ACCEPTED"] >= PSFEX_STAR_THRESH and header["CHI2"] <= PSFEX_CHI2_THRESH


def gated_psfex(run, exp, ccd):
    """The PSFEx model of `ccd`, or of the nearest CCD of the exposure whose
    model passes the gate when its own is missing or fails. Returns (model, CCD
    it was fitted on)."""
    source = run.cfg["psf"]["psfex_models"]
    with tarfile.open(Path(source) / f"{int(exp)}.tar") as t:
        have = set(t.getnames())
    if psfex_name(exp, ccd) in have:
        hdul = read_psfex(source, exp, ccd)
        if passes_gate(hdul[1].header):
            return hdul, ccd
    with fits.open(run.exp_path(exp)) as f:
        centres = np.array([WCS(ccd_header(f[c + 1].header)).all_pix2world(
            [[CCD_NX / 2, CCD_NY / 2]], 1)[0] for c in range(N_CCD)])
    d = centres - centres[ccd]
    d[:, 0] *= np.cos(np.radians(centres[ccd, 1]))
    for c in np.argsort(np.hypot(*d.T), kind="stable"):
        if psfex_name(exp, c) in have:
            hdul = read_psfex(source, exp, c)
            if passes_gate(hdul[1].header):
                return hdul, int(c)
    raise ValueError(f"exposure {exp}: no CCD has a PSFEx model that passes the gate")


def ccd_psf(run, exp, ccd, centre):
    """This CCD's real PSFEx model under the run's `psf` config. With
    `nearest_passing: true`, a CCD whose model is missing or fails the gate
    takes the nearest passing CCD's (`gated_psfex`)."""
    cfg = run.cfg["psf"]
    model = cfg.get("model", "psfex")
    if model != "psfex":
        raise ValueError(f"unsupported psf.model {model!r}; only 'psfex' is supported")
    if cfg.get("nearest_passing"):
        hdul, source_ccd = gated_psfex(run, exp, ccd)
    else:
        hdul, source_ccd = read_psfex(cfg["psfex_models"], exp, ccd), ccd
    hdul = psfex_in_sim_frame(hdul)
    path = run.shared / "psfex" / psfex_name(exp, ccd)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        hdul.writeto(tmp, overwrite=True)
        os.replace(tmp, path)
    h = hdul[1].header
    row = {"PSFEX_ACCEPTED": h["ACCEPTED"], "PSFEX_CHI2": h["CHI2"],
           "PSFEX_GATE": passes_gate(h), "PSFEX_CCD": source_ccd}
    stamp = psfex_stamps(path, [centre.x - 1], [centre.y - 1])[0]
    if cfg.get("vary", True):
        return CcdPsf(stamp, "no_pixel", row, model=path)
    return CcdPsf(stamp, "no_pixel", row, pixel=pixel_profile(stamp))


# --- exposures --------------------------------------------------------------

def ccd_header(real):
    """Real CCD header with the overscan trimmed off."""
    h = real.copy()
    for key in ("BZERO", "BSCALE", "BLANK"):
        h.remove(key, ignore_missing=True)
    h["CRPIX1"] = h["CRPIX1"] - OVERSCAN_X
    h["DATASEC"] = f"[1:{CCD_NX},1:{CCD_NY}]"
    h["TRIMSEC"] = f"[1:{CCD_NX},1:{CCD_NY}]"
    return h


def trim(a):
    return a[:CCD_NY, OVERSCAN_X:OVERSCAN_X + CCD_NX]


def sky_rms(data, good, mesh=128):
    """Sky noise rms: mesh-median background removed, 3-sigma clipped std."""
    ny, nx = (s // mesh * mesh for s in data.shape)
    d = np.where(good, data, np.nan)[:ny, :nx]
    bkg = np.nanmedian(d.reshape(ny // mesh, mesh, nx // mesh, mesh), axis=(1, 3))
    r = d - np.repeat(np.repeat(bkg, mesh, 0), mesh, 1)
    r = r[np.isfinite(r)]
    sigma = 1.4826 * np.median(np.abs(r - np.median(r)))
    for _ in range(5):
        c = r[np.abs(r - np.median(r)) < 3 * sigma]
        sigma = c.std() / 0.986572  # std of a Gaussian clipped at 3 sigma
    return float(sigma)


def gal_info(row, flux):
    """A truth row as MultiBand_ImSim's galaxy record (`_build_galaxy_model`)."""
    return {"r": flux, "position_angle": row["PA_DEG"], "sersic_n": row["SERSIC_N"],
            "Re": row["RE_ARCSEC"], "axis_ratio": row["Q"]}


def draw_galaxies(cand, x, y, locals_, psf_iter, zp, branches, psf_method, nx=CCD_NX, ny=CCD_NY):
    """Draw ``cand`` galaxies onto per-branch canvases of shape ``(ny, nx)``.

    Each galaxy is rendered once per distinct shear ``(g1, g2)`` it receives
    across ``branches`` and accumulated onto every branch that assigns that
    shear. All shears of a galaxy share the same stamp size ``n``. A catalogue
    with GRP_DU and GRP_DV has each galaxy moved by the same shear about its
    group's centroid.
    """
    grouped = "GRP_DU" in getattr(cand, "colnames", ())
    canvases = {b: galsim.ImageF(nx, ny) for b in branches}
    has_z = "Z_TRUE" in cand.colnames if hasattr(cand, "colnames") else (
        len(cand) > 0 and "Z_TRUE" in cand[0]
    )
    for row, xi, yi, lw, psf_here in zip(cand, x, y, locals_, psf_iter):
        pos = galsim.PositionD(xi, yi)
        info = gal_info(row, 10 ** (-0.4 * (row["MAG_R"] - zp)))
        z_val = float(row["Z_TRUE"]) if has_z else None
        by_shear = {}
        for b, spec in branches.items():
            if spec.z_range is not None and z_val is None:
                raise ValueError(f"Branch {b!r} requires Z_TRUE in truth table")
            g = galaxy_shear(spec, z_val)
            by_shear.setdefault(g, []).append(b)
        # One stamp size per galaxy, from its unsheared image, so a branch
        # drawn alone matches the same branch drawn with the others.
        unsheared = _build_galaxy_model(info, "r", 0.0, (0.0, 0.0), True, psf_here)
        n = min(unsheared.getGoodImageSize(lw.minLinearScale()), STAMP_MAX)
        for g, b_list in by_shear.items():
            obj = (
                unsheared
                if g == (0.0, 0.0)
                else _build_galaxy_model(info, "r", 0.0, g, True, psf_here)
            )
            at = pos
            if grouped:
                off = galsim.PositionD(row["GRP_DU"], row["GRP_DV"])
                at = pos + lw.toImage(off.shear(galsim.Shear(g1=g[0], g2=g[1])) - off)
            st = obj.drawImage(nx=n, ny=n, wcs=lw, center=at, method=psf_method)
            for b in b_list:
                overlap = st.bounds & canvases[b].bounds
                if overlap.isDefined():
                    canvases[b][overlap] += st[overlap]
    return canvases


TRUTH = STARS = None  # set before the worker pool forks


def draw_ccd(task):
    """Draw one CCD in every branch; write image, weight and flag arrays."""
    run, exp, ccd = task
    work = run.shared / "work" / run.work_id / exp
    with fits.open(run.exp_path(exp)) as f:
        real = f[ccd + 1]
        header = ccd_header(real.header)
        data = trim(real.data).astype(np.float32)
    weight = trim(fits.getdata(run.exp_path(exp, ".weight"), ccd + 1))
    flag = trim(fits.getdata(run.exp_path(exp, ".flag"), ccd + 1))
    rms = sky_rms(data, (weight > 0) & (flag == 0))

    wcs = WCS(header)
    gwcs = galsim.GSFitsWCS(header=header)
    zp = header["PHOTZP"]

    centre = galsim.PositionD((CCD_NX + 1) / 2, (CCD_NY + 1) / 2)
    local = gwcs.local(centre)
    psf = ccd_psf(run, exp, ccd, centre)
    shapes = _hsm_columns(_hsm_row(psf.stamp, hsm_sky(psf.stamp, local), local), "PSF")

    def on_ccd(table):
        """Rows whose stamp may touch the CCD, their pixel positions and local WCSs."""
        ra0, dec0 = wcs.all_pix2world([[centre.x, centre.y]], 1)[0]
        near = (np.abs(table["DEC"] - dec0) < 0.16) & (
            np.abs((table["RA"] - ra0) * np.cos(np.radians(dec0))) < 0.16)
        t = table[near]
        x, y = wcs.all_world2pix(t["RA"], t["DEC"], 1)
        m = STAMP_MAX / 2
        on = (x > -m) & (x < CCD_NX + m) & (y > -m) & (y < CCD_NY + m)
        t, x, y = t[on], x[on], y[on]
        locals_ = [gwcs.local(galsim.PositionD(xi, yi)) for xi, yi in zip(x, y)]
        return t, x, y, locals_

    cand, x, y, locals_ = on_ccd(TRUTH)
    canvases = draw_galaxies(cand, x, y, locals_, psf.at(x, y, locals_), zp,
                             run.branches, psf.method)

    stars = galsim.ImageF(CCD_NX, CCD_NY)
    n_star = 0
    if STARS is not None:
        cand_s, xs, ys, locals_s = on_ccd(STARS)
        n_star = len(cand_s)
        for row, xi, yi, lw, psf_here in zip(cand_s, xs, ys, locals_s, psf.at(xs, ys, locals_s)):
            star = psf_here.withFlux(10 ** (-0.4 * (row["MAG_R"] - zp)))
            n = min(star.getGoodImageSize(lw.minLinearScale()), STAMP_MAX)
            st = star.drawImage(nx=n, ny=n, wcs=lw, center=galsim.PositionD(xi, yi),
                                method=psf.method)
            overlap = st.bounds & stars.bounds
            if overlap.isDefined():
                stars[overlap] += st[overlap]

    # the same in every branch: noise, and the stars
    common = np.random.default_rng([run.cfg.get("noise_seed", run.cfg["seed"]), int(exp), ccd]).normal(
        0.0, rms, (CCD_NY, CCD_NX)).astype(np.float32) + stars.array
    work.mkdir(parents=True, exist_ok=True)
    for b in run.branches:
        np.save(work / f"{ccd:02d}-{b}.npy", canvases[b].array + common)
    np.save(work / f"{ccd:02d}-weight.npy", weight)
    np.save(work / f"{ccd:02d}-flag.npy", flag)
    return {"EXPOSURE": int(exp), "CCD": ccd, "RMS": rms, "N_GAL": len(cand), "N_STAR": n_star,
            "PSF_MODEL": "psfex", **psf.row,
            "HEADER": header.tostring(), "VIGNET": psf.stamp, "SHAPES": shapes}


def parallel(func, tasks, jobs):
    """Results of func over tasks in forked workers, as they finish. A task that
    fails, or a worker the kernel kills, raises here."""
    with ProcessPoolExecutor(jobs, mp_context=get_context("fork")) as pool:
        futures = [pool.submit(func, t) for t in tasks]
        try:
            for f in as_completed(futures):
                yield f.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def exp_file(kind, exp):
    return f"simu_{kind}-{exp}.fits"


def assemble(task):
    """Write one exposure's per-branch images and shared weight and flag."""
    run, exp, rows = task
    work = run.shared / "work" / run.work_id / exp
    primary = fits.getheader(run.exp_path(exp), 0)
    headers = [fits.Header.fromstring(r["HEADER"]) for r in sorted(rows, key=lambda r: r["CCD"])]

    def write(path, part):
        hdus = [fits.PrimaryHDU(header=primary)]
        for ccd, h in enumerate(headers):
            hdus.append(fits.ImageHDU(np.load(work / f"{ccd:02d}-{part}.npy"), header=h))
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        fits.HDUList(hdus).writeto(tmp, overwrite=True)
        os.replace(tmp, path)

    shared_exp = run.shared / "SP_exp"
    shared_exp.mkdir(parents=True, exist_ok=True)
    for kind in ("weight", "flag"):
        dst = shared_exp / exp_file(kind, exp)
        if not dst.exists():
            write(dst, kind)
    for b, sim in run.sim.items():
        d = sim / "images" / "SP_exp"
        d.mkdir(parents=True, exist_ok=True)
        write(d / exp_file("image", exp), b)
        for kind in ("weight", "flag"):
            link(shared_exp / exp_file(kind, exp), d / exp_file(kind, exp))
    psf_pkl = run.shared / "psf" / f"{exp}.pickle"
    if not psf_pkl.exists():
        tmp = psf_pkl.with_suffix(f".{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            pickle.dump([{k: v for k, v in r.items() if k != "HEADER"} for r in rows], f)
        os.replace(tmp, psf_pkl)
    shutil.rmtree(work)


def link(src, dst):
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError as exc:
            if exc.errno != 18:  # EXDEV: cross-device link (e.g. /scratch -> /local/scratch)
                raise
            os.symlink(os.path.realpath(src), dst)


# --- tiles ------------------------------------------------------------------

def coadd(task):
    """SWarp one branch's exposures onto a real tile's pixel grid."""
    run, tile, branch, nthreads = task
    header, exps = run.tiles[tile]
    sim = run.sim[branch]
    out = sim / "images" / "SP_tiles"
    out.mkdir(parents=True, exist_ok=True)
    tmp = run.shared / "work" / "swarp" / f"{tile}-{branch}"
    tmp.mkdir(parents=True, exist_ok=True)
    img = tmp / f"CFIS_simu_image-{tile_name(tile)}.fits"
    wht = tmp / f"CFIS_simu_weight-{tile_name(tile)}.fits"
    geometry = ["NAXIS", "NAXIS1", "NAXIS2", "EQUINOX", "RADESYS", "CTYPE1", "CUNIT1",
                "CRVAL1", "CRPIX1", "CD1_1", "CD1_2", "CTYPE2", "CUNIT2", "CRVAL2",
                "CRPIX2", "CD2_1", "CD2_2"]
    head = fits.Header([(k, header[k]) for k in geometry])
    img.with_suffix(".head").write_text(head.tostring(sep="\n", endcard=True) + "\n")
    sp_exp = sim / "images" / "SP_exp"
    cmd = [
        run.cfg.get("swarp") or "swarp",
        ",".join(str(sp_exp / exp_file("image", e)) for e in exps),
        "-IMAGEOUT_NAME", str(img), "-WEIGHTOUT_NAME", str(wht),
        "-WEIGHT_TYPE", "MAP_WEIGHT",
        "-WEIGHT_IMAGE", ",".join(str(sp_exp / exp_file("weight", e)) for e in exps),
        "-COMBINE_TYPE", "WEIGHTED", "-RESAMPLING_TYPE", "LANCZOS3",
        "-SUBTRACT_BACK", "N", "-FSCALE_KEYWORD", "FSCALE", "-GAIN_KEYWORD", "GAIN",
        "-COPY_KEYWORDS", "OBJECT,FILTER",
        "-RESAMPLE_DIR", str(tmp), "-VMEM_DIR", str(tmp),
        "-MEM_MAX", "4096", "-COMBINE_BUFSIZE", "4096",
        "-NTHREADS", str(nthreads), "-WRITE_XML", "N", "-VERBOSE_TYPE", "QUIET",
    ]
    subprocess.run(cmd, check=True, cwd=tmp)
    with fits.open(img, mode="update") as f:
        h = f[0].header
        h.remove("HISTORY", ignore_missing=True, remove_all=True)
        for line in header["HISTORY"]:
            h.add_history(re.sub(r"(\d{7})p\.fits", r"simu_image-\1.fits", str(line).strip()))
    os.replace(wht, out / wht.name)
    os.replace(img, out / img.name)
    shutil.rmtree(tmp)


# --- driver -----------------------------------------------------------------

def done_exposure(run, exp):
    return all((s / "images" / "SP_exp" / exp_file("image", exp)).exists()
               for s in run.sim.values())


def done_tile(run, tile):
    return all((s / "images" / "SP_tiles" / f"CFIS_simu_weight-{tile_name(tile)}.fits").exists()
               for s in run.sim.values())


def finish(run):
    """PSF dictionary, CCD table, tile lists and per-sim metadata from what exists."""
    rows = []
    for path in sorted((run.shared / "psf").glob("*.pickle")):
        with open(path, "rb") as f:
            rows += pickle.load(f)
    psf_dict = {f"{r['EXPOSURE']}-{r['CCD']}": {"VIGNET": r["VIGNET"], "SHAPES": r["SHAPES"]}
                for r in rows}
    tmp = Path(f"{run.cfg['psf_dict']}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(psf_dict, f)
    os.replace(tmp, run.cfg["psf_dict"])
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("VIGNET", "SHAPES")}
                          | {k: r["SHAPES"][k] for k in ("HSM_T_PSF", "HSM_G1_PSF", "HSM_G2_PSF")}
                          for r in rows])
    tmp_pq = run.shared / f"ccds.{os.getpid()}.parquet.tmp"
    table.to_parquet(tmp_pq)
    os.replace(tmp_pq, run.shared / "ccds.parquet")

    tiles = [t for t in run.tiles if done_tile(run, t)]
    for b, sim in run.sim.items():
        sim.mkdir(parents=True, exist_ok=True)
        (sim / "tiles.txt").write_text("".join(f"{t}\n" for t in tiles))
        spec = run.branches[b]
        g1, g2 = spec.g
        info_lines = [
            f"g_cosmic = {g1} {g2}",
            f"branch = {b}",
            f"campaign_dir = {run.campaign}",
            f"psf_dict = {run.cfg['psf_dict']}",
        ]
        if spec.z_range is not None:
            info_lines.append(f"z_range = {spec.z_range[0]} {spec.z_range[1]}")
            info_lines.append(f"g_bg = {spec.g_bg[0]} {spec.g_bg[1]}")
        (sim / "basic_info.txt").write_text("\n".join(info_lines) + "\n")
        cat = sim / "catalogues" / "input"
        cat.mkdir(parents=True, exist_ok=True)
        link(run.shared / "truth.fits", cat / "truth.fits")
        if (run.shared / "stars.fits").exists():
            link(run.shared / "stars.fits", cat / "stars.fits")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("-j", "--jobs", type=int, default=os.cpu_count())
    p.add_argument("--tiles", nargs="+", help="build only these tiles and their exposures")
    p.add_argument("--branches", nargs="+", help="build only this subset of configured branches")
    p.add_argument("--shard", nargs=2, type=int, metavar=("I", "N"),
                   help="draw only exposures I, I+N, ... and stop before the tiles")
    args = p.parse_args()

    with open(args.config) as f:
        run = Run(yaml.safe_load(f))
    if args.branches:
        unknown = [b for b in args.branches if b not in run.branches]
        if unknown:
            raise SystemExit(f"Unknown branches: {unknown} (configured: {list(run.branches)})")
        run.branches = {b: run.branches[b] for b in args.branches}
        run.sim = {b: run.sim[b] for b in args.branches}
    tiles = args.tiles or run.build
    exps = sorted({e for t in tiles for e in run.tiles[t][1]})
    run.shared.mkdir(parents=True, exist_ok=True)
    (run.shared / "psf").mkdir(exist_ok=True)

    global TRUTH, STARS
    truth_path = run.shared / "truth.fits"
    if not truth_path.exists():
        make_truth(run).write(str(truth_path) + ".tmp", format="fits")
        os.replace(str(truth_path) + ".tmp", truth_path)
    TRUTH = Table.read(truth_path)
    print(f"truth: {len(TRUTH)} galaxies", flush=True)
    if "star_population" in run.cfg:
        stars_path = run.shared / "stars.fits"
        if not stars_path.exists():
            make_stars(run).write(str(stars_path) + ".tmp", format="fits")
            os.replace(str(stars_path) + ".tmp", stars_path)
        STARS = Table.read(stars_path)
        print(f"stars: {len(STARS)}", flush=True)

    if args.shard:
        exps = exps[args.shard[0]::args.shard[1]]
    todo = [e for e in exps if not done_exposure(run, e)]
    if todo:
        tasks = [(run, e, c) for e in todo for c in range(N_CCD)]
        rows = {e: [] for e in todo}
        for r in parallel(draw_ccd, tasks, args.jobs):
            rows[f"{r['EXPOSURE']}"].append(r)
            print(f"drew {r['EXPOSURE']}-{r['CCD']}: {r['N_GAL']} galaxies, "
                  f"rms {r['RMS']:.2f}", flush=True)
            e = f"{r['EXPOSURE']}"
            if len(rows[e]) == N_CCD:
                assemble((run, e, rows.pop(e)))
        print(f"exposures written: {todo}", flush=True)
    if args.shard:
        return

    todo = [(t, b) for t in tiles if not done_tile(run, t) for b in run.branches]
    if todo:
        nthreads = 4
        for _ in parallel(coadd, [(run, t, b, nthreads) for t, b in todo],
                          max(1, args.jobs // nthreads)):
            pass
        print(f"tiles written: {sorted({t for t, _ in todo})}", flush=True)

    finish(run)


if __name__ == "__main__":
    main()
