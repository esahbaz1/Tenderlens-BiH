"""Eksperiment s profilom djelatnosti naručioca."""
assert all(x in globals() for x in ("FUSE_ACT", "VAL", "industry_score")), "Prvo pokreni faze s60-s62"
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
NS = len(SEC)
_tr = E[(E.split == "train")][["proc", "a", "s"]].copy(); _tr["sec"] = SEC_OF[_tr.s.values]; _tr = _tr[_tr.sec >= 0]
CNT = np.zeros((N, NS), "float32"); np.add.at(CNT, (_tr.a.values.astype(int), _tr.sec.values.astype(int)), 1)
OWN = _tr.groupby(["proc", "sec"]).size().unstack(fill_value=0).reindex(columns=range(NS), fill_value=0)

def profil(ids, mode):
    r = E1.reindex(ids); has = r.a.notna().values
    P = CNT[np.where(has, r.a.values, 0).astype(int)].copy()
    if mode == "train": P -= OWN.reindex(ids).fillna(0).values.astype("float32")
    P = np.maximum(P, 0); P[~has] = 0; tot = P.sum(1, keepdims=True)
    return np.c_[P / np.maximum(tot, 1), np.log1p(tot)].astype("float32")

def build_prof(ids, mode, s_over=None):
    M = build_modal2(ids, mode, act=True, s_over=s_over)
    M["mods"][1] = np.c_[M["mods"][1], profil(ids, mode)].astype("float32")
    return M

class TenderFuseProf(TenderFuse):
    DIMS = (32, 64 + NS + 1, 67 + K)

def uzorak(ids, gi, seed, n_max):
    """Isto uzorkovanje zamjena kao u s62."""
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
    q = sdeg[sup_nodes].astype(float) + 1
    sE = rg.choice(sup_nodes, len(base), p=q / q.sum())
    return elig, base, a0, s0, {"E": sE, "F": sF, "G": sG}

def mjere(s):
    """s: ocjene za 'clean', 'E', 'F', 'G' (veće = neobičnije)."""
    def au(neg, pos):
        neg, pos = neg[~np.isnan(neg)], pos[~np.isnan(pos)]
        return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))
    out = {f"{k} protiv čistih": au(s["clean"], s[k]) for k in ("E", "F", "G")}
    out["F protiv G"] = au(s["G"], s["F"])
    return out

def ocijeni(model, builder, ids, X, gi, seed, n_max, mode):
    elig, base, a0, s0, sets = uzorak(ids, gi, seed, n_max)
    f = lambda rows, s_: fuse_score(model, X[rows], builder(ids[rows], mode, s_over=s_), [1, 1, 1])["sup"]
    s = {"clean": f(elig, None)}
    for k, s_ in sets.items(): s[k] = f(base, s_)
    return mjere(s)

build_act = lambda ids, mode, s_over=None: build_modal2(ids, mode, act=True, s_over=s_over)

def treniraj(gi, gname, seed):
    D_ = SYN[gname]
    Mtr = build_prof(D_["ids_tr"], "train"); Mva = build_prof(VAL[gname]["ids"], "val")
    m, h = fuse_train2(D_["Xtr"], Mtr, [1, 1, 1], TenderFuseProf, val=(VAL[gname]["Xva"], Mva), seed=seed)
    f = OUT_DIR / f"tenderfuse_prof_{gi}_s{seed}.pt"; torch.save(m.state_dict(), f); persist(f)
    return m

FUSE_PROF, DALJE = {}, {}
for gi, gname in enumerate(GROUPS):
    print(f"\n=== {gname} | TenderFuse + profil naručioca | seed 0")
    FUSE_PROF[(gname, 0)] = treniraj(gi, gname, 0)
    n_max = SYN[gname]["sets"]["A_vrijednost"]
    a = (VAL[gname]["ids"], VAL[gname]["Xva"], gi, SEED + 900 + gi, n_max, "val")
    staro, novo = ocijeni(FUSE_ACT[gname], build_act, *a), ocijeni(FUSE_PROF[(gname, 0)], build_prof, *a)
    print("VALIDACIJA\n", pd.DataFrame({"s djelatnošću (staro)": staro, "s profilom (novo)": novo}).round(3).to_string())
    DALJE[gname] = novo["F protiv G"] > staro["F protiv G"] + 0.01
    print("-> nastavljam sa seedovima 1 i 2" if DALJE[gname] else "-> nema poboljšanja na validaciji, ostaje stari model")

RES17 = {}
for gi, gname in enumerate(GROUPS):
    if not DALJE[gname]:
        print(f"{gname}: preskočeno, novi model nije bolji na validaciji"); continue
    for seed in (1, 2):
        print(f"\n=== {gname} | seed {seed}")
        FUSE_PROF[(gname, seed)] = treniraj(gi, gname, seed)
    D_ = SYN[gname]; nc = D_["n_clean"]; ids = D_["ids_all"][:nc]; X = D_["Xall"][:nc]
    a = (ids, X, gi, SEED + 300 + gi, D_["sets"]["A_vrijednost"], "test")
    novi = pd.DataFrame([ocijeni(FUSE_PROF[(gname, s)], build_prof, *a) for s in (0, 1, 2)])
    elig, base, a0, s0, sets = uzorak(ids, gi, SEED + 300 + gi, D_["sets"]["A_vrijednost"])
    br = lambda rows, s: -np.log1p([pc.get((x, y), 0) for x, y in zip(a0[rows], s)])
    bro = {"clean": br(elig, s0[elig])}; dj = {"clean": industry_score(a0[elig], s0[elig])}
    for k, s_ in sets.items(): bro[k] = br(base, s_); dj[k] = industry_score(a0[base], s_)
    tab = pd.DataFrame({"Brojanje parova": mjere(bro), "Djelatnost naručioca": mjere(dj),
                        "TenderFuse + djelatnost (1 seed)": ocijeni(FUSE_ACT[gname], build_act, *a),
                        "TenderFuse + profil (srednja, 3 seeda)": novi.mean(),
                        "TenderFuse + profil (std)": novi.std()}).T.round(3)
    print(f"\nTEST — {gname}\n", tab.to_string())
    RES17[gname] = tab.to_dict("index")
save_json(RES17, "profil_results_v1.json")
