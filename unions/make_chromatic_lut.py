"""Write the lookup table `unions.chromatic` draws spectra from (data/chromatic_lut.npz).

Run once with narcissus installed (it needs jax; the simulation itself does not):

    python -m unions.make_chromatic_lut

The table holds, on narcissus's grid (z = 0.01 ... 4.00, step 0.01): the SDSS ugriz
fluxes of the five Blanton & Roweis (2007) templates (Madau IGM included) and their
in-band MegaCam r photon rates on 32 equal-width wavelength bins; and for the 28
Pickles stellar templates their SDSS ugri colours and photon rates. These are exactly
the arrays narcissus.images.psf.chromatic.galaxy_photon_weights and
star_photon_weights compute internally.
"""
from pathlib import Path

import numpy as np
from narcissus.galaxies.population import (
    _GALAXY_REFERENCE_BAND,
    _band_mean,
    _bandpass,
    _library,
    sed_tables,
)
from narcissus.images.psf.chromatic import _binned_photon_rates, fine_band_grid

BAND = "cfht_megacam-r"
N_FINE = 32
GAL_BANDS = [f"sdss2010-{b}" for b in "ugriz"]
STAR_BANDS = [f"sdss2010-{b}" for b in "ugri"]


def main():
    lib = _library()
    tables = sed_tables(GAL_BANDS, z_max=4.0, dz=0.01)
    z = np.asarray(tables.z)
    wave = lib["galaxy_wavelength"].astype(np.float64)
    flam = lib["galaxy_templates"].astype(np.float64)
    ref = _band_mean(wave, flam * wave**2, _bandpass(_GALAXY_REFERENCE_BAND), np.zeros(1), igm=False)[:, 0]
    edges, lam = fine_band_grid(BAND, N_FINE)
    gal_rates = _binned_photon_rates(wave / 10.0, flam / ref[:, None], BAND, edges, z)
    star_colours = np.asarray(sed_tables(STAR_BANDS, z_max=0.02, dz=0.01).star)
    star_rates = _binned_photon_rates(
        lib["star_wavelength"].astype(np.float64) / 10.0,
        lib["star_templates"].astype(np.float64), BAND, edges, np.zeros(1))[:, 0]
    out = Path(__file__).parent / "data" / "chromatic_lut.npz"
    np.savez_compressed(
        out, z=z, gal_flux=np.asarray(tables.galaxy), gal_rates=gal_rates,
        star_colours=star_colours, star_rates=star_rates, edges=edges, lam=lam,
    )
    print(out, z.shape, np.asarray(tables.galaxy).shape, gal_rates.shape, star_colours.shape)


if __name__ == "__main__":
    main()
