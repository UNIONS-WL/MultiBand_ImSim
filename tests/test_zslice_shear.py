"""Stamp-level unit tests for redshift-sliced shear in unions.twin."""

import galsim
import numpy as np
import pytest
from astropy.table import Table

from unions.twin import BranchSpec, draw_galaxies, galaxy_shear, parse_branches

SLICES = [
    [0.0, 0.38],
    [0.38, 0.55],
    [0.55, 0.75],
    [0.75, 1.05],
    [1.05, 3.0],
]


def _make_blended_catalog():
    """Ten galaxies spanning all five slices, including overlapping blends and exact edges."""
    return Table(
        {
            "ID": np.arange(10),
            "Z_TRUE": [0.15, 0.379, 0.38, 0.50, 0.55, 0.70, 0.75, 0.95, 1.05, 2.20],
            "MAG_R": [20.5, 22.0, 21.3, 23.1, 22.4, 21.8, 23.5, 22.9, 24.0, 23.8],
            "PA_DEG": [12.0, 45.0, 88.0, 120.0, 160.0, 5.0, 33.0, 72.0, 111.0, 145.0],
            "SERSIC_N": [1.0, 2.5, 1.2, 3.8, 1.5, 0.8, 2.0, 1.1, 4.0, 1.7],
            "RE_ARCSEC": [0.6, 0.4, 0.5, 0.35, 0.45, 0.55, 0.3, 0.4, 0.25, 0.3],
            "Q": [0.7, 0.5, 0.8, 0.6, 0.4, 0.9, 0.55, 0.65, 0.75, 0.5],
        }
    )


def _draw_setup(n_gal):
    """Overlapping positions on a 128x128 patch with a shared elliptical Moffat PSF."""
    # Place several pairs within ~4 pixels (<1 arcsec) to test blended stamps.
    x = np.array([40.0, 43.0, 64.2, 66.5, 65.0, 85.0, 87.5, 50.0, 52.0, 95.0])[:n_gal]
    y = np.array([40.0, 42.0, 64.8, 66.0, 67.2, 50.0, 52.0, 85.0, 86.5, 90.0])[:n_gal]
    wcs = galsim.PixelScale(0.187)
    locals_ = [wcs.local(galsim.PositionD(xi, yi)) for xi, yi in zip(x, y)]
    psf = galsim.Moffat(beta=3.0, fwhm=0.7).shear(g1=0.02, g2=-0.015)
    psfs = [psf] * n_gal
    return x, y, locals_, psfs


def test_parse_branches_constant_only():
    cfg = {"shear": 0.025, "branches": ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]}
    branches = parse_branches(cfg)
    assert list(branches) == ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]
    assert branches["1p2z"] == BranchSpec((0.025, 0.0))
    assert branches["1z2m"] == BranchSpec((0.0, -0.025))


def test_parse_branches_minus_and_zero():
    cfg_minus = {
        "shear": 0.025,
        "branches": ["1p2z", "1m2z", "1z2p", "1z2m"],
        "z_slices": SLICES,
        "slice_background": "minus",
    }
    bm = parse_branches(cfg_minus)
    assert len(bm) == 4 + 2 * len(SLICES)
    assert bm["1p2z_z1"] == BranchSpec((0.025, 0.0), (-0.025, 0.0), (0.38, 0.55))
    assert bm["1z2p_z4"] == BranchSpec((0.0, 0.025), (0.0, -0.025), (1.05, 3.0))

    cfg_zero = {**cfg_minus, "slice_background": "zero"}
    bz = parse_branches(cfg_zero)
    assert len(bz) == 4 + 4 * len(SLICES)
    assert bz["1m2z_z2"] == BranchSpec((-0.025, 0.0), (0.0, 0.0), (0.55, 0.75))


def test_galaxy_shear_boundary_partition():
    """Half-open intervals [z_lo, z_hi) partition redshift with no double-counting."""
    specs = [BranchSpec((0.025, 0.0), (0.0, 0.0), tuple(s)) for s in SLICES]
    for z in [0.0, 0.2, 0.38, 0.55, 0.75, 1.05, 2.5]:
        hits = [galaxy_shear(s, z) == (0.025, 0.0) for s in specs]
        assert sum(hits) == 1, f"z={z} hit {sum(hits)} slices"


def test_stamp_sum_reproduces_constant_shear_minus_bg():
    """DES Y3 design: sum_alpha (I_{slice alpha} - I_{const-}) == I_{const+} - I_{const-}."""
    cat = _make_blended_catalog()
    x, y, locals_, psfs = _draw_setup(len(cat))
    cfg = {
        "shear": 0.025,
        "branches": ["1p2z", "1m2z", "1z2p", "1z2m"],
        "z_slices": SLICES,
        "slice_background": "minus",
    }
    branches = parse_branches(cfg)
    canvases = draw_galaxies(cat, x, y, locals_, psfs, zp=30.0, branches=branches,
                             psf_method="auto", nx=128, ny=128)

    # Component 1: sum_a (I(1p2z_z{a}) - I(1m2z)) == I(1p2z) - I(1m2z)
    diff_const_1 = canvases["1p2z"].array - canvases["1m2z"].array
    diff_sum_1 = sum(canvases[f"1p2z_z{a}"].array - canvases["1m2z"].array for a in range(len(SLICES)))
    assert np.max(np.abs(diff_const_1)) > 0
    np.testing.assert_allclose(diff_sum_1, diff_const_1, rtol=1e-5, atol=1e-5)

    # Component 2: sum_a (I(1z2p_z{a}) - I(1z2m)) == I(1z2p) - I(1z2m)
    diff_const_2 = canvases["1z2p"].array - canvases["1z2m"].array
    diff_sum_2 = sum(canvases[f"1z2p_z{a}"].array - canvases["1z2m"].array for a in range(len(SLICES)))
    assert np.max(np.abs(diff_const_2)) > 0
    np.testing.assert_allclose(diff_sum_2, diff_const_2, rtol=1e-5, atol=1e-5)


def test_stamp_sum_reproduces_constant_shear_zero_bg():
    """Paired +-g around zero: sum_a (I_{a+} - I_{a-}) == I_{const+} - I_{const-}."""
    cat = _make_blended_catalog()
    x, y, locals_, psfs = _draw_setup(len(cat))
    cfg = {
        "shear": 0.025,
        "branches": ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"],
        "z_slices": SLICES,
        "slice_background": "zero",
    }
    branches = parse_branches(cfg)
    canvases = draw_galaxies(cat, x, y, locals_, psfs, zp=30.0, branches=branches,
                             psf_method="auto", nx=128, ny=128)

    for plus, minus in [("1p2z", "1m2z"), ("1z2p", "1z2m")]:
        diff_const = canvases[plus].array - canvases[minus].array
        diff_sum = sum(
            canvases[f"{plus}_z{a}"].array - canvases[f"{minus}_z{a}"].array
            for a in range(len(SLICES))
        )
        np.testing.assert_allclose(diff_sum, diff_const, rtol=1e-5, atol=1e-5)

        diff_from_zero = canvases[plus].array - canvases["1z2z"].array
        diff_sum_zero = sum(
            canvases[f"{plus}_z{a}"].array - canvases["1z2z"].array
            for a in range(len(SLICES))
        )
        np.testing.assert_allclose(diff_sum_zero, diff_from_zero, rtol=1e-5, atol=1e-5)


def test_missing_z_true_raises_for_sliced_branch():
    cat = _make_blended_catalog()
    cat.remove_column("Z_TRUE")
    x, y, locals_, psfs = _draw_setup(len(cat))
    branches = {"1p2z_z0": BranchSpec((0.025, 0.0), (-0.025, 0.0), (0.0, 0.38))}
    with pytest.raises(ValueError, match="Z_TRUE"):
        draw_galaxies(cat, x, y, locals_, psfs, zp=30.0, branches=branches,
                      psf_method="auto", nx=128, ny=128)


def test_single_branch_matches_multi_branch_draw():
    """Drawing one sheared branch alone gives identical pixels to drawing all branches."""
    cat = _make_blended_catalog()
    x, y, locals_, psfs = _draw_setup(len(cat))
    cfg = {"shear": 0.05, "branches": ["1z2z", "1p2z", "1m2z"]}
    branches = parse_branches(cfg)
    full = draw_galaxies(cat, x, y, locals_, psfs, zp=30.0, branches=branches,
                         psf_method="auto", nx=128, ny=128)
    solo = draw_galaxies(cat, x, y, locals_, psfs, zp=30.0,
                         branches={"1p2z": branches["1p2z"]},
                         psf_method="auto", nx=128, ny=128)
    np.testing.assert_array_equal(solo["1p2z"].array, full["1p2z"].array)
