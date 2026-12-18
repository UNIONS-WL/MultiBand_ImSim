import glob, numpy as np, pyarrow.feather as f
R, D, Z, M = [np.concatenate([f.read_table(p, columns=[c])[c].to_numpy() for p in sorted(glob.glob("/project/rrg-kyi/cdaley/unions/data/image-sims/skills/skills_v07Ds_input_part*.feather"))]) for c in ("ra", "dec", "zobs", "r_SDSS_apparent_corr")]
print(len(R), R.min(), R.max(), D.min(), D.max()); k = (M > 15) & (M < 24)
H, x, y = np.histogram2d(R[k], D[k], bins=(22, 22)); print(np.round(x, 2)); print(np.round(y, 2)); print(H.astype(int).T[::-1])
