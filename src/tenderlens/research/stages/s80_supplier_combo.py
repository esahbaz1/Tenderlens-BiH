"""Kombinacija signala za neuobičajenog dobavljača."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
assert "industry_score" in globals() and "VAL" in globals(), "Prvo pokreni faze s60-s62"

TF = ["tf_djel", "tf_bez"]; JED = ["brojanje", "udio_para", "djelatnost"]

def uzorak(ids, gi, seed, n_max):
    """Isto uzorkovanje kao u s62: čisti redovi i zamjene E (slučajna), F (druga) i G (ista djelatnost)."""
    rg = np.random.default_rng(seed)
    r = E1.reindex(ids); has = r.a.notna().values
    a0 = np.where(has, r.a.values, 0).astype(int); s0 = np.where(has, r.s.values, 0).astype(int)
    elig = np.where(has & (SEC_OF[s0] >= 0))[0]
    n = min(n_max, len(elig)); base = rg.choice(elig, n, replace=False)
    pool = sup_nodes[SEC_OF[sup_nodes] >= 0]; p = sdeg[pool].astype(float) + 1; p /= p.sum()
    cand = rg.choice(pool, size=(n, 300), p=p); sec0 = SEC_OF[s0[base]][:, None]
    mF = SEC_OF[cand] != sec0; mG = (SEC_OF[cand] == sec0) & (cand != s0[base][:, None])
    keep = mF.any(1) & mG.any(1); base, cand, mF, mG = base[keep], cand[keep], mF[keep], mG[keep]
    sF = cand[np.arange(len(base)), mF.argmax(1)]; sG = cand[np.arange(len(base)), mG.argmax(1)]
    sE = rg.choice(pool, len(base), p=p)
    return elig, base, a0, s0, {"E": sE, "F": sF, "G": sG}

def osobine(gname, ids, X, rows, s_over, a0, s0, mode):
    a = a0[rows]; s = s0[rows] if s_over is None else np.asarray(s_over)
    P, A = (pc_tr, ac_tr) if mode == "val" else (pc, ac_h)
    cnt = np.array([P.get((x, y), 0) for x, y in zip(a, s)], float)
    tot = np.array([A.get(x, 0) for x in a], float)
    out = {"brojanje": -np.log1p(cnt), "udio_para": -cnt / (tot + 1), "djelatnost": industry_score(a, s)}
    for col, act, model in [("tf_djel", True, FUSE_ACT[gname]), ("tf_bez", False, FUSE_MODELS[(gname, "tabela+tekst+graf")])]:
        M = build_modal2(ids[rows], mode, act=act, s_over=s_over)
        out[col] = fuse_score(model, X[rows], M, [1, 1, 1])["sup"]
    return pd.DataFrame(out).fillna(0)

RES16 = {}
for gi, gname in enumerate(GROUPS):
    D_ = SYN[gname]; nc = D_["n_clean"]; n_max = D_["sets"]["A_vrijednost"]
    vids, vX = VAL[gname]["ids"], VAL[gname]["Xva"]
    elig, base, a0, s0, sets = uzorak(vids, gi, SEED + 900 + gi, n_max)
    neg = osobine(gname, vids, vX, elig, None, a0, s0, "val")
    pos = osobine(gname, vids, vX, base, sets["E"], a0, s0, "val")
    Z_ = pd.concat([neg, pos], ignore_index=True); y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    row = np.r_[elig, base]                                   # isti postupak uvijek na istoj strani podjele
    fit = np.random.default_rng(SEED).random(len(vids))[row] < 0.7

    def nauci(cols):
        kand = {"logisticka": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
                "boosting": HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)}
        for m in kand.values(): m.fit(Z_.loc[fit, cols], y[fit])
        sc = {k: roc_auc_score(y[~fit], m.predict_proba(Z_.loc[~fit, cols])[:, 1]) for k, m in kand.items()}
        best = max(sc, key=sc.get)
        print(f"  {cols}: izabrano {best} (validacija {sc[best]:.3f})")
        return kand[best]

    print(f"\n=== {gname}")
    modeli = {"Kombinacija BEZ TenderFuse-a": (JED, nauci(JED)), "Kombinacija S TenderFuse-om": (JED + TF, nauci(JED + TF))}

    ids = D_["ids_all"][:nc]; X = D_["Xall"][:nc]
    elig, base, a0, s0, sets = uzorak(ids, gi, SEED + 300 + gi, n_max)
    T = {"clean": osobine(gname, ids, X, elig, None, a0, s0, "test")}
    for k, s_ in sets.items(): T[k] = osobine(gname, ids, X, base, s_, a0, s0, "test")
    metode = {"Brojanje parova": lambda d: d["brojanje"].values, "Djelatnost naručioca": lambda d: d["djelatnost"].values,
              "TenderFuse + djelatnost": lambda d: d["tf_djel"].values}
    for nm, (cols, m) in modeli.items():
        metode[nm] = lambda d, c=cols, m=m: m.predict_proba(d[c])[:, 1]
    tab = {}
    for nm, f in metode.items():
        s = {k: f(v) for k, v in T.items()}
        red = {f"{k} protiv čistih": roc_auc_score(np.r_[np.zeros(len(s["clean"])), np.ones(len(s[k]))], np.r_[s["clean"], s[k]]) for k in ("E", "F", "G")}
        red["F protiv G"] = roc_auc_score(np.r_[np.ones(len(s["F"])), np.zeros(len(s["G"]))], np.r_[s["F"], s["G"]])
        tab[nm] = {k: round(float(v), 3) for k, v in red.items()}
    print(pd.DataFrame(tab).T.to_string())
    RES16[gname] = tab

save_json(RES16, "kombinacija_dobavljac_v1.json")
