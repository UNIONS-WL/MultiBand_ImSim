"""Sheared positions in unions.twin: a drawn pair equals the sheared scene."""

import galsim
import numpy as np
from astropy.table import Table

from unions.twin import BranchSpec, _build_galaxy_model, draw_galaxies, gal_info, group_offsets


def test_pair_equals_sheared_scene():
    wcs = galsim.JacobianWCS(-0.02, 0.186, 0.185, 0.015)
    psf = galsim.Moffat(beta=3.0, fwhm=0.7).shear(g1=0.02, g2=-0.015)
    du, dv = np.array([0.5, -0.5]), np.array([-0.3, 0.3])
    cat = Table(dict(ID=[0, 1], MAG_R=[21.0, 22.0], PA_DEG=[12.0, 80.0], SERSIC_N=[1.0, 1.0],
                     RE_ARCSEC=[0.4, 0.3], Q=[0.7, 0.5], GRP_DU=du, GRP_DV=dv))
    centre = galsim.PositionD(64.3, 64.8)
    p = [centre + wcs.toImage(galsim.PositionD(u, v)) for u, v in zip(du, dv)]
    for g in ((0.025, 0.0), (0.0, -0.025)):
        got = draw_galaxies(cat, [q.x for q in p], [q.y for q in p], [wcs] * 2, [psf] * 2, 30.0,
                            {"b": BranchSpec(g)}, "auto", nx=128, ny=128)["b"].array
        none = galsim.DeltaFunction()
        scene = galsim.Add([
            _build_galaxy_model(gal_info(r, 10 ** (-0.4 * (r["MAG_R"] - 30.0))), "r", 0.0, (0.0, 0.0), True, none)
            .shift(r["GRP_DU"], r["GRP_DV"]) for r in cat]).shear(g1=g[0], g2=g[1])
        want = galsim.Convolve(scene, psf).drawImage(nx=128, ny=128, wcs=wcs, center=centre).array
        core = np.s_[30:100, 30:100]
        assert np.abs(got - want)[core].max() < 2e-3 * want.max()
        fixed = draw_galaxies(cat[["ID", "MAG_R", "PA_DEG", "SERSIC_N", "RE_ARCSEC", "Q"]], [q.x for q in p],
                              [q.y for q in p], [wcs] * 2, [psf] * 2, 30.0, {"b": BranchSpec(g)}, "auto",
                              nx=128, ny=128)["b"].array
        assert np.abs(fixed - want)[core].max() > 5 * np.abs(got - want)[core].max()


def test_group_offsets():
    a = 1 / 3600
    dec = np.array([30.0, 30.0, 30.0 + 2 * a, 30.01])
    ra = np.array([0.0, -2 * a / np.cos(np.radians(30.0)), 0.0, 0.0]) % 360
    du, dv = group_offsets(ra, dec, 3.0)
    np.testing.assert_allclose(du, [-2 / 3, 4 / 3, -2 / 3, 0], atol=1e-3)
    np.testing.assert_allclose(dv, [-2 / 3, -2 / 3, 4 / 3, 0], atol=1e-3)
