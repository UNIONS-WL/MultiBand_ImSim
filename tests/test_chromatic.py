"""Unit tests for the twin's colour-dependent PSF (unions.chromatic)."""

import galsim
import numpy as np

from unions import chromatic as C


def lut():
    return dict(np.load(C.LUT))


def test_spectrum_at_reference_wavelength_returns_the_reference_psf():
    lam = np.array([C.LAM_REF_NM, 700.0])
    sp = C.SpectralPsf(lam, np.array([[1.0, 0.0]]), n_render=2)
    ref = galsim.Moffat(beta=3.5, fwhm=0.7)
    got = sp.render(ref, 0, 0.3, 0.0, 20.0, (0.1, 0.1))
    a = got.drawImage(nx=48, ny=48, scale=0.1, method="no_pixel").array
    b = ref.drawImage(nx=48, ny=48, scale=0.1, method="no_pixel").array
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_bluer_light_makes_a_larger_psf_and_refraction_stretches_it_toward_the_zenith():
    t = lut()
    w = np.zeros((2, t["lam"].size))
    w[0, :4] = 1  # blue end of r
    w[1, -4:] = 1  # red end
    sp = C.SpectralPsf(t["lam"], w / w.sum(1, keepdims=True), n_render=4)
    ref = galsim.Gaussian(fwhm=0.7)
    t_ref = 2 * (0.7 / 2.3548) ** 2

    def moments(sed, zenith):
        img = sp.render(ref, sed, t_ref, zenith, 0.0, (0.0, 0.0)).drawImage(nx=96, ny=96, scale=0.05)
        return galsim.hsm.FindAdaptiveMom(img)

    blue, red = moments(0, 0.0), moments(1, 0.0)
    assert blue.moments_sigma > red.moments_sigma
    # parallactic angle 0: the zenith is North, so refraction elongates along v (g1 < 0)
    assert moments(0, 50.0).observed_shape.g1 < -1e-3


def test_spectral_moments_on_shapepipes_scale():
    t = lut()
    stars = t["star_rates"] / t["star_rates"].sum(1, keepdims=True)
    b_ln, v_dcr = C.spectral_moments(t["lam"], stars)
    # ShapePipe's Pickles locus (bpz_chromatic.PICKLES_BLN, PICKLES_VDCR) spans these
    assert abs(b_ln.min() + 0.0208) < 5e-4 and abs(b_ln.max() - 0.0182) < 5e-4
    assert 0.0040 < v_dcr.min() < v_dcr.max() < 0.0052


def test_galaxy_weights_are_normalised_photon_distributions():
    t = lut()
    w = C.galaxy_weights(t, np.array([0.3, 1.2]), np.array([[23.5, 22.4, 21.8, 21.5, 21.3]] * 2))
    np.testing.assert_allclose(w.sum(1), 1.0, rtol=1e-5)
    assert np.all(w >= 0)
