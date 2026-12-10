"""Unit tests for stellar population sampling in unions.twin."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.feather as feather
import pytest
from astropy.wcs import WCS

from unions.twin import _load_star_catalogues, _sample_tile_densities, make_stars


def _make_tile_header(ra0, dec0, nx=200, ny=200, scale_deg=0.5 / 200):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra0, dec0]
    w.wcs.crpix = [nx / 2.0, ny / 2.0]
    w.wcs.cdelt = [-scale_deg, scale_deg]
    h = w.to_header()
    h["NAXIS"] = 2
    h["NAXIS1"] = nx
    h["NAXIS2"] = ny
    return h


def _write_trilegal(path, mags, start_idx=0):
    df = pd.DataFrame({"index": np.arange(start_idx, start_idx + len(mags)), "r": mags})
    feather.write_feather(df, path)


def test_sample_tile_densities_scalar_and_quantiles():
    rng = np.random.default_rng(7)
    assert np.all(_sample_tile_densities(9000.0, 5, rng) == 9000.0)
    draws = _sample_tile_densities([6000.0, 10000.0, 18000.0], 5000, rng)
    assert draws.min() >= 6000.0 and draws.max() <= 18000.0
    # Mean of piecewise linear [6k, 10k, 18k] on [0, 0.5, 1] is 0.5*(8k + 14k) = 11k
    assert abs(draws.mean() - 11000.0) < 300.0


def test_make_stars_per_tile_density_and_catalogue_selection(tmp_path, monkeypatch):
    # Two synthetic TRILEGAL catalogues: sparse (500/deg2, r~20) and dense (2000/deg2, r~24)
    p_sparse = tmp_path / "trilegal_9band_45.0_-31.0_10deg2_default.feather"
    p_dense = tmp_path / "trilegal_9band_135.0_0.0_10deg2_default.feather"
    _write_trilegal(p_sparse, np.full(5000, 20.0), start_idx=0)
    _write_trilegal(p_dense, np.full(20000, 24.0), start_idx=100000)

    # 4 tiles in a 2x2 deg^2 square (each 0.5 x 0.5 deg)
    tiles = {
        "100.100": (_make_tile_header(180.0, 30.0), ["1"]),
        "100.101": (_make_tile_header(180.0, 30.5), ["1"]),
        "101.100": (_make_tile_header(180.58, 30.0), ["1"]),
        "101.101": (_make_tile_header(180.58, 30.5), ["1"]),
    }

    # Patch exposure_hulls to a single 1x1 deg square covering all 4 tiles exactly
    def fake_hulls(run, lat, margin=0):
        # 1 deg x 1 deg square centred on (0, 0) in 1"/px tangent plane -> [-1800, 1800]
        lo = np.array([-1800.0, -1800.0])
        hi = np.array([1800.0, 1800.0])
        # Half-planes for [-1800, 1800]^2
        hull = np.array([
            [1.0, 0.0, -1800.0],
            [-1.0, 0.0, -1800.0],
            [0.0, 1.0, -1800.0],
            [0.0, -1.0, -1800.0],
        ])
        return [hull], lo, hi

    import unions.twin as twin_mod
    monkeypatch.setattr(twin_mod, "exposure_hulls", fake_hulls)

    # Single-catalogue backward-compatible path
    run_single = SimpleNamespace(
        cfg={
            "seed": 42,
            "star_population": {"catalogue": str(p_sparse), "mag_range": [17.5, 26.0]},
        },
        tiles=tiles,
        exposures=["1"],
    )
    t_single = make_stars(run_single)
    assert 350 <= len(t_single) <= 650
    assert np.all(t_single["MAG_R"] == 20.0)
    assert np.allclose(t_single["TILE_DENSITY"], 500.0)

    # Multi-catalogue with per-tile density distribution
    run_dist = SimpleNamespace(
        cfg={
            "seed": 42,
            "star_population": {
                "catalogues": [str(p_sparse), str(p_dense)],
                "mag_range": [17.5, 26.0],
                "tile_density_per_deg2": [500.0, 2000.0],
            },
        },
        tiles=tiles,
        exposures=["1"],
    )
    t1 = make_stars(run_dist)
    t2 = make_stars(run_dist)
    assert len(t1) == len(t2)
    assert np.array_equal(t1["RA"], t2["RA"])
    # Check deterministic nearest-catalogue mapping: low-density tiles get r=20, high-density get r=24
    for row in t1:
        expected_mag = 20.0 if abs(row["TILE_DENSITY"] - 500.0) < abs(row["TILE_DENSITY"] - 2000.0) else 24.0
        assert row["MAG_R"] == expected_mag
    # Total count should agree with mean drawn tile density over 1 deg^2 (within 5 sigma Poisson)
    expected_n = t1.meta["RHOMEAN"] * 1.0
    assert abs(len(t1) - expected_n) < 5 * np.sqrt(expected_n)


def test_load_star_catalogues_rejects_bad_area(tmp_path):
    p = tmp_path / "stars_no_area.feather"
    _write_trilegal(p, np.array([20.0, 21.0]))
    with pytest.raises(ValueError, match="Cannot parse area"):
        _load_star_catalogues({"catalogue": str(p), "mag_range": [17.5, 26.0]})
