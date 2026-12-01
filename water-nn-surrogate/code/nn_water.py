"""Keras neural-network surrogates for water-model MD data.

Usage:  python nn_water.py <task> [args]
Tasks:  tune2 | cv | prospective | replicate | classify
Inputs: nn_dataset_clean.csv, splits.json, classifier_folds.json (same folder)
"""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, tensorflow as tf, keras

HERE = os.path.dirname(os.path.abspath(__file__))
XS = ["sigma_O_nm_scaled", "epsilon_O_kJ_mol_scaled", "q_H_e_scaled", "T_K_scaled"]
YS = ["density_kg_m3", "lnD_PBC"]
# Final regression hyperparameters (set from tuning on the 41 initial runs; see README)
CFG = dict(width=16, depth=2, wd=float(os.environ.get("NN_WD", 1e-4)), steps=int(os.environ.get("NN_STEPS", 8000)), lr=3e-3)
M_ENS = 10


def load():
    df = pd.read_csv(os.path.join(HERE, "nn_dataset_clean.csv"))
    reg = df[(df.liquid == 1) & df.phase.isin(["initial", "adaptive"])].reset_index(drop=True)
    rep = df[(df.liquid == 1) & df.phase.isin(["reference", "verification"])].reset_index(drop=True)
    return df, reg, rep


# ---------- models ----------
def make_ens(M, width, depth, wd, lr, nout=2, seed=0, act_out=None):
    """M independent MLPs side by side in one Keras model (no shared weights).
    Summing the members' losses leaves each member's gradient equal to its own loss gradient,
    so this is exactly M separate trainings, run in one pass for speed."""
    keras.utils.set_random_seed(seed)
    inp = keras.Input((4,))
    outs = []
    for _ in range(M):
        h = inp
        for _ in range(depth):
            h = keras.layers.Dense(width, activation="tanh", kernel_regularizer=keras.regularizers.l2(wd) if wd > 0 else None)(h)
        outs.append(keras.layers.Dense(nout, activation=act_out, kernel_regularizer=keras.regularizers.l2(wd) if (wd > 0 and depth == 0) else None)(h))
    out = keras.layers.Concatenate()(outs) if M > 1 else outs[0]
    return keras.Model(inp, out)


def compile_reg(m, M, nout, lr):
    def loss(yt, yp):  # sum over members of each member's MSE (averaged over outputs)
        return tf.reduce_sum(tf.reduce_mean(tf.square(yp - tf.tile(yt, [1, M])), axis=0)) / nout
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, steps_per_execution=250)


def compile_cls(m, M, lr):
    def loss(yt, yp):  # yt = [label, class weight]; weighted binary cross-entropy summed over members
        y, w = yt[:, :1], yt[:, 1:2]
        p = tf.clip_by_value(yp, 1e-7, 1 - 1e-7)
        bce = -(y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
        return tf.reduce_sum(tf.reduce_sum(w * bce, axis=0) / tf.reduce_sum(w))
    m.compile(optimizer=keras.optimizers.Adam(lr), loss=loss, steps_per_execution=250)


def fit_steps(m, X, Y, steps):
    """`steps` full-batch gradient steps (each step sees every training point once)."""
    n = len(X)
    m.fit(np.tile(X, (steps, 1)), np.tile(Y, (steps, 1)), batch_size=n, epochs=1, shuffle=False, verbose=0)


def train_reg(Xtr, Ytr, M=M_ENS, seed=0, cfg=CFG, checkpoints=None, Xval=None):
    """Train an M-member ensemble on z-scored targets; return predict(X)->(n,M,2) in original units."""
    mu, sd = Ytr.mean(0), Ytr.std(0)
    Yz = ((Ytr - mu) / sd).astype("float32")
    m = make_ens(M, cfg["width"], cfg["depth"], cfg["wd"], cfg["lr"], nout=2, seed=seed)
    compile_reg(m, M, 2, cfg["lr"])
    hist = []
    if checkpoints:
        done = 0
        for c in checkpoints:
            fit_steps(m, Xtr, Yz, c - done); done = c
            ptr = m.predict(Xtr, verbose=0).reshape(len(Xtr), M, 2)
            row = dict(step=c, train_mse_z=float(((ptr - Yz[:, None, :]) ** 2).mean()))
            if Xval is not None:
                row["val_pred"] = m.predict(Xval, verbose=0).reshape(len(Xval), M, 2) * sd + mu
            hist.append(row)
    else:
        fit_steps(m, Xtr, Yz, cfg["steps"])
    pred = lambda X: m.predict(X.astype("float32"), verbose=0).reshape(len(X), M, 2) * sd + mu
    return pred, hist, m


# ---------- tasks ----------
def task_tune2():
    """Extend the tuning grid at width 16, depth 2 (initial 41 runs, 5-fold CV, 5 members)."""
    from sklearn.model_selection import KFold
    _, reg, _ = load()
    init = reg[reg.phase == "initial"].reset_index(drop=True)
    X, Y = init[XS].values.astype("float32"), init[YS].values
    CK = [int(c) for c in os.environ.get("TUNE_CK", "2000,3000,5000,8000").split(",")]
    rows = []
    for wd in [float(w) for w in os.environ.get("TUNE_WDS", "0,1e-5,1e-4").split(",")]:
        sse = {c: np.zeros(2) for c in CK}
        for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(X)):
            cfg = dict(CFG, wd=wd)
            _, hist, _ = train_reg(X[tr], Y[tr], M=5, seed=100 + f, cfg=cfg, checkpoints=CK, Xval=X[te])
            mu, sd = Y[tr].mean(0), Y[tr].std(0)
            for h in hist:
                sse[h["step"]] += ((((h["val_pred"].mean(1) - Y[te]) / sd)) ** 2).sum(0)
            keras.backend.clear_session()
        for c in CK:
            r = np.sqrt(sse[c] / len(X))
            rows.append(dict(width=16, depth=2, wd=wd, steps=c, rmse_rho_z=r[0], rmse_lnD_z=r[1], rmse_mean_z=r.mean()))
        print("wd", wd, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, os.environ.get("TUNE_OUT", "tuning_extended.csv")), index=False)


def task_cv(n_filter=None):
    """Grouped 5-fold CV and learning-curve subsets from splits.json; also records loss curves (n=52)."""
    _, reg, _ = load()
    sp = json.load(open(os.path.join(HERE, "splits.json")))["splits"]
    if n_filter: sp = [s for s in sp if s["n"] == int(n_filter)]
    X, Y = reg[XS].values.astype("float32"), reg[YS].values
    rows, curves = [], []
    for s in sp:
        tr, te = np.array(s["train"]), np.array(s["test"])
        ck = [250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 8000] if s["n"] == 52 else None
        pred, hist, _ = train_reg(X[tr], Y[tr], seed=10 * s["fold"] + s["n"], checkpoints=ck, Xval=X[te] if ck else None)
        P = pred(X[te])
        if ck:
            P = [h for h in hist if h["step"] == CFG["steps"]][0]["val_pred"]
            for h in hist:
                curves.append(dict(fold=s["fold"], step=h["step"], train_mse_z=h["train_mse_z"],
                                   val_rmse_rho=float(np.sqrt(((h["val_pred"].mean(1)[:, 0] - Y[te, 0]) ** 2).mean())),
                                   val_rmse_lnD=float(np.sqrt(((h["val_pred"].mean(1)[:, 1] - Y[te, 1]) ** 2).mean()))))
        for i, j in enumerate(te):
            for k, y in enumerate(YS):
                rows.append(dict(fold=s["fold"], n=s["n"], run_id=reg.run_id[j], y=y, true=Y[j, k],
                                 nn=P[i, :, k].mean(), nn_sd=P[i, :, k].std(ddof=1)))
        keras.backend.clear_session()
        print("fold", s["fold"], "n", s["n"], flush=True)
    tag = f"_n{n_filter}" if n_filter else ""
    pd.DataFrame(rows).to_csv(os.path.join(HERE, f"nn_cv_predictions{tag}.csv"), index=False)
    if curves: pd.DataFrame(curves).to_csv(os.path.join(HERE, f"nn_loss_curves{tag}.csv"), index=False)


def task_prospective():
    """Train on initial + adaptive batches <= R, predict batch R+1 (R = 0..3)."""
    _, reg, _ = load()
    rows = []
    for R in range(4):
        tr = reg[(reg.phase == "initial") | ((reg.phase == "adaptive") & (reg.batch <= R))]
        te = reg[(reg.phase == "adaptive") & (reg.batch == R + 1)]
        pred, _, _ = train_reg(tr[XS].values.astype("float32"), tr[YS].values, seed=500 + R)
        P = pred(te[XS].values)
        for i, rid in enumerate(te.run_id):
            for k, y in enumerate(YS):
                rows.append(dict(run_id=rid, batch=R + 1, y=y, true=te[y].values[i], nn=P[i, :, k].mean(), nn_sd=P[i, :, k].std(ddof=1)))
        keras.backend.clear_session()
        print("round", R, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "nn_prospective_predictions.csv"), index=False)


def task_replicate():
    """Train on all 65 runs; predict the 18 untouched replicate runs and a 1-D slice along eps_O."""
    df, reg, rep = load()
    pred, _, m = train_reg(reg[XS].values.astype("float32"), reg[YS].values, seed=900)
    P = pred(rep[XS].values)
    out = rep[["run_id", "phase", "T_K"] + YS].copy()
    for k, y in enumerate(YS):
        out["nn_" + y] = P[:, :, k].mean(1); out["nn_sd_" + y] = P[:, :, k].std(1, ddof=1)
    out.to_csv(os.path.join(HERE, "nn_replicate_predictions.csv"), index=False)
    # slice: TIP4P/2005 values for sigma_O and q_H, T = 298 K, eps_O across [-0.25, 1.25] in scaled units
    ref = rep[rep.phase == "reference"].iloc[0]
    e = np.linspace(-0.25, 1.25, 151)
    Xs = np.column_stack([np.full_like(e, ref[XS[0]]), e, np.full_like(e, ref[XS[2]]), np.full_like(e, 0.5)])
    Ps = pred(Xs)
    sl = pd.DataFrame({"eps_scaled": e})
    for k, y in enumerate(YS):
        for j in range(M_ENS): sl[f"m{j}_{y}"] = Ps[:, j, k]
    sl.to_csv(os.path.join(HERE, "nn_slice_eps.csv"), index=False)
    m.save(os.path.join(HERE, "nn_final_ensemble.keras"))


def task_classify():
    """Liquid / non-liquid classifier: MLP 4-8-1 vs logistic regression (no hidden layer), 7 stratified group folds."""
    df, _, _ = load()
    folds = json.load(open(os.path.join(HERE, "classifier_folds.json")))["test_folds"]
    X, y = df[XS].values.astype("float32"), df.liquid.values.astype("float32")
    rows = []
    models = {"mlp": dict(depth=1, width=8), "logistic": dict(depth=0, width=0)}
    Mc, steps, lr, wd = 5, 3000, 1e-2, 1e-3
    for f, te in enumerate(folds):
        te = np.array(te); tr = np.setdiff1d(np.arange(len(df)), te)
        w = np.where(y[tr] == 0, (y[tr] == 1).sum() / (y[tr] == 0).sum(), 1.0)
        Yt = np.column_stack([y[tr], w]).astype("float32")
        for name, a in models.items():
            m = make_ens(Mc, a["width"], a["depth"], wd, lr, nout=1, seed=700 + f, act_out="sigmoid")
            compile_cls(m, Mc, lr); fit_steps(m, X[tr], Yt, steps)
            p = m.predict(X[te], verbose=0).mean(1)
            for i, j in enumerate(te):
                rows.append(dict(fold=f, run_id=df.run_id[j], model=name, liquid=int(y[j]), p_liquid=float(p[i])))
            keras.backend.clear_session()
        print("fold", f, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "classifier_predictions.csv"), index=False)
    # final classifier on all 90 runs -> probability map (sigma_O vs q_H at TIP4P/2005 eps_O, T = 298 K)
    w = np.where(y == 0, (y == 1).sum() / (y == 0).sum(), 1.0)
    out = {}
    for name, a in models.items():
        m = make_ens(Mc, a["width"], a["depth"], wd, lr, nout=1, seed=777, act_out="sigmoid")
        compile_cls(m, Mc, lr); fit_steps(m, X, np.column_stack([y, w]).astype("float32"), steps)
        g = np.linspace(-0.05, 1.05, 111); S, Q = np.meshgrid(g, g)
        eps_ref = df[df.phase == "reference"][XS[1]].iloc[0]
        Xg = np.column_stack([S.ravel(), np.full(S.size, eps_ref), Q.ravel(), np.full(S.size, 0.5)]).astype("float32")
        out[name] = m.predict(Xg, verbose=0).mean(1)
        keras.backend.clear_session()
    pd.DataFrame(dict(sigma_scaled=S.ravel(), qH_scaled=Q.ravel(), p_mlp=out["mlp"], p_logistic=out["logistic"])).to_csv(
        os.path.join(HERE, "classifier_map.csv"), index=False)


if __name__ == "__main__":
    t = time.time()
    {"tune2": task_tune2, "cv": task_cv, "prospective": task_prospective, "replicate": task_replicate, "classify": task_classify}[sys.argv[1]](*sys.argv[2:])
    print("done", sys.argv[1:], round(time.time() - t), "s")
