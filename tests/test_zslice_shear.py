"""Stamp-level unit tests for redshift-sliced shear in unions.twin."""

import galsim
import numpy as np
import pytest
from astropy.table import Table

from unions.twin import (
    BranchSpec,
    draw_galaxies,
    galaxy_shear,
    parse_branches,
    pixel_profile,
)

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


def test_pixel_profile_metacal_matches_analytic():
    """Noise-free metacal m from pixel_profile(stamp) + no_pixel matches analytic auto to < 1e-4.

    Regression guard against GalSim's default Quintic interpolant, which adds a
    square-symmetric high-k kernel that biases m1 by ~-1.7e-3 and m2 by ~-0.6e-3.
    """
    ngmix = pytest.importorskip("ngmix")

    scale = 0.187
    wcs = galsim.PixelScale(scale)
    psf_size = 51
    gal_size = 64
    g_in = 0.025

    psf_analytic = galsim.Moffat(beta=3.0, fwhm=0.65)
    psf_stamp = psf_analytic.drawImage(nx=psf_size, ny=psf_size, scale=scale).array
    psf_stamp /= psf_stamp.sum()
    psf_from_stamp = wcs.toWorld(pixel_profile(psf_stamp))

    base_gal = galsim.Exponential(half_light_radius=0.35, flux=1e5)
    psf_jac = ngmix.DiagonalJacobian(
        row=(psf_size - 1) / 2.0, col=(psf_size - 1) / 2.0, scale=scale
    )
    gal_jac = ngmix.DiagonalJacobian(
        row=(gal_size - 1) / 2.0, col=(gal_size - 1) / 2.0, scale=scale
    )
    psf_obs = ngmix.Observation(
        image=psf_stamp.astype(np.float64),
        weight=np.ones_like(psf_stamp, dtype=np.float64),
        jacobian=psf_jac,
    )
    fitter = ngmix.gaussmom.GaussMom(fwhm=1.2)
    step = 0.01

    def measure_g(psf_obj, method, g1, g2):
        img = (
            galsim.Convolve(base_gal.shear(g1=g1, g2=g2), psf_obj)
            .drawImage(nx=gal_size, ny=gal_size, scale=scale, method=method)
            .array.astype(np.float64)
        )
        obs = ngmix.Observation(
            image=img,
            weight=np.ones_like(img, dtype=np.float64),
            jacobian=gal_jac,
            psf=psf_obs,
        )
        res = ngmix.metacal.get_all_metacal(
            obs, step=step, psf="gauss", fixnoise=False
        )
        e_ns = fitter.go(res["noshear"])["e"]
        r11 = (fitter.go(res["1p"])["e"][0] - fitter.go(res["1m"])["e"][0]) / (2 * step)
        r22 = (fitter.go(res["2p"])["e"][1] - fitter.go(res["2m"])["e"][1]) / (2 * step)
        return np.array([e_ns[0] / r11, e_ns[1] / r22])

    def measure_m(psf_obj, method):
        g1p = measure_g(psf_obj, method, +g_in, 0.0)[0]
        g1m = measure_g(psf_obj, method, -g_in, 0.0)[0]
        g2p = measure_g(psf_obj, method, 0.0, +g_in)[1]
        g2m = measure_g(psf_obj, method, 0.0, -g_in)[1]
        return (g1p - g1m) / (2 * g_in) - 1.0, (g2p - g2m) / (2 * g_in) - 1.0

    m1_auto, m2_auto = measure_m(psf_analytic, "auto")
    m1_stamp, m2_stamp = measure_m(psf_from_stamp, "no_pixel")
    assert abs(m1_stamp - m1_auto) < 1e-4, f"dm1={m1_stamp - m1_auto:+.3e}"
    assert abs(m2_stamp - m2_auto) < 1e-4, f"dm2={m2_stamp - m2_auto:+.3e}"
