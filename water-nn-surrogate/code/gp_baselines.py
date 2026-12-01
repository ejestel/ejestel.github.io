"""Gaussian-process and linear baselines on the same splits as the neural networks.
GP: Constant x Matern(nu=2.5, one length scale per input) + White noise, fit by maximum marginal likelihood
(scikit-learn), inputs scaled to [0, 1], target standardized. Usage: python gp_baselines.py"""
import json, numpy as np, pandas as pd, warnings
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.linear_model import LinearRegression
warnings.filterwarnings("ignore")
XS = ["sigma_O_nm_scaled", "epsilon_O_kJ_mol_scaled", "q_H_e_scaled", "T_K_scaled"]
YS = ["density_kg_m3", "lnD_PBC"]

def gp_fit_predict(Xtr, ytr, Xte, restarts=5):
    m, s = ytr.mean(), ytr.std()
    k = C(1.0, (1e-2, 1e2)) * Matern(length_scale=[1] * 4, length_scale_bounds=(1e-2, 1e2), nu=2.5) + WhiteKernel(1e-3, (1e-8, 1e0))
    g = GPR(k, n_restarts_optimizer=restarts, random_state=0).fit(Xtr, (ytr - m) / s)
    mu, sd = g.predict(Xte, return_std=True)
    return mu * s + m, sd * s

df = pd.read_csv("../data/nn_dataset_clean.csv")
reg = df[(df.liquid == 1) & df.phase.isin(["initial", "adaptive"])].reset_index(drop=True)
rows = []
for sp in json.load(open("splits.json"))["splits"]:      # 5 folds x training sizes 10..52
    tr, te = np.array(sp["train"]), np.array(sp["test"])
    for y in YS:
        gm, gs = gp_fit_predict(reg[XS].values[tr], reg[y].values[tr], reg[XS].values[te], restarts=3)
        lm = LinearRegression().fit(reg[XS].values[tr], reg[y].values[tr]).predict(reg[XS].values[te])
        for i, j in enumerate(te):
            rows.append(dict(fold=sp["fold"], n=sp["n"], run_id=reg.run_id[j], y=y, true=reg[y].values[j],
                             gp=gm[i], gp_sd=gs[i], linear=lm[i], mean=reg[y].values[tr].mean()))
pd.DataFrame(rows).to_csv("baseline_predictions.csv", index=False)
rows = []
for R in range(4):                                         # prospective: train <= round R, predict batch R+1
    tr = reg[(reg.phase == "initial") | ((reg.phase == "adaptive") & (reg.batch <= R))]
    te = reg[(reg.phase == "adaptive") & (reg.batch == R + 1)]
    for y in YS:
        gm, gs = gp_fit_predict(tr[XS].values, tr[y].values, te[XS].values)
        rows += [dict(run_id=r, batch=R + 1, y=y, true=t, gp=a, gp_sd=b) for r, t, a, b in zip(te.run_id, te[y], gm, gs)]
pd.DataFrame(rows).to_csv("gp_prospective_predictions.csv", index=False)
