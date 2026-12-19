"""Write what one block needs on node-local disk: its campaign directory (links), the simulator config and one ShapePipe run config per
shear arm. Usage: setup.py BLOCK WORKDIR TILE ..."""
import json, sys
from pathlib import Path
import numpy as np, yaml
b, w, tiles = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
U = "/project/rrg-kyi/cdaley/unions"; R = Path(U + "/analyses/image-sims-dark"); S = U + "/data/image-sims/skills"
block = json.load(open(R / "config/blocks.json"))[b]
for d in ("tiles", "exposures"): (w / "campaign" / d).mkdir(parents=True, exist_ok=True)
names = [f"tiles/CFIS.{t}.r.fits" for t in block["tiles"]] + [f"exposures/{e}p{k}.fits.fz" for e in block["exposures"] for k in ("", ".weight", ".flag")]
for n in names:
    if not (w / "campaign" / n).exists(): (w / "campaign" / n).symlink_to(R / "inputs" / n)
ARMS = ["1p2z", "1m2z", "1z2p", "1z2m"]; num = f"dark{b:02d}"
yaml.safe_dump(dict(
    campaign_dir=str(w / "campaign"), skills=S + "/skills_v07Ds_input_part*.feather", mag_column="r_SDSS_apparent_corr", mag_range=[15.0, 27.0], layout="skills",
    patch_centre=[round(215.3 + 1.1 * (b % 5), 2), round(-2.95 + 1.9 * (b // 5), 2)],  # 5 x 4 inside SKiLLS [211.5,223.5]x[-4.5,4.5] with >=0.54 deg margin for high-Dec shear
    star_population=dict(catalogues=[f"{S}/stars/trilegal_9band_{q}_10deg2_default.feather" for q in ("45.0_-31.0", "10.0_-31.0", "180.0_0.0", "-25.0_-31.0", "135.0_0.0")],
                         mag_range=[17.5, 26.0], tile_density_per_deg2=[5800, 6400, 7000, 7900, 9050, 10400, 12100, 14100, 15900, 18200]),
    shear=0.025, branches=ARMS, seed=100 + b, output_root=str(w / "sims"), sim_num=num, psf_dict=str(w / "psf_dict.pickle"),
    psf=dict(model="psfex", psfex_models=str(R / "inputs/psf"), vary=True, nearest_passing=True), psf_stamp=51,
    swarp=U + "/data/image-sims/tools/swarp/bin/swarp"), open(w / "twin.yaml", "w"), sort_keys=False)
(w / "tiles.txt").write_text("".join(t + "\n" for t in tiles))
np.savez(w / "no_gaia_binaries.npz", ra=np.empty(0), dec=np.empty(0))      # simulated stars have no binaries
for a in ARMS:
    im = f"{w}/sims/{a}_skills_{num}/images"; out = f"{w}/runs/{a}"
    yaml.safe_dump(dict(
        run=f"{num}_{a}", input_type="image_sims", machine="fir", psf_model="psfex", tile_list=str(w / "tiles.txt"), retrieve="symlink",
        inputs=dict(tiles=im + "/SP_tiles", exposures=im + "/SP_exp", masks="/scratch/cdaley/v2-1-0-edge/assets/masks"),
        container="/project/def-waerbeke/cdaley/fir-assets/shapepipe-develop-240b37e4.sif", outputs=dict(products_dir=out), shards=dict(publish_exp=True),
        clean=True, clean_tiles=True, persist_exp=["psf_model"], single_epoch=False, psfex_config="default_0p7.psfex", stamp_phase=True, metacal_noise="fusion", metacal_psf="fitgauss",
        psf_star_selection="star_selection_hsm_gaia_90", psfex_reg_prior="joint_stars", psf_reserve_ref_n=12, psfex_reg_lambda=120, psfex_reg_lambda_lin=40,
        ngmix_backend="numba", gaia_binary_cat=str(w / "no_gaia_binaries.npz"), pythonpath=U + "/analyses/gpu-ngmix/stack1-site",
        apptainer_args=f"--bind {w} --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1"), open(w / f"{a}.yaml", "w"), sort_keys=False)
