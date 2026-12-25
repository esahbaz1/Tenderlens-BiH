"""Test zamjene dobavljača unutar iste i iz druge djelatnosti."""
assert "FUSE_ACT" in globals(), "Prvo pokreni fazu s61"
from sklearn.metrics import roc_auc_score
Etr_s = E[E.split == "train"].assign(sec=lambda d: SEC_OF[d.s.values]); Etr_s = Etr_s[Etr_s.sec >= 0]
a_sec = Etr_s.groupby(["a", "sec"]).size().to_dict(); a_tot = Etr_s.groupby("a").size().to_dict()
glob_p = np.bincount(Etr_s.sec.values, minlength=len(SEC)) + 1.0; glob_p = glob_p / glob_p.sum()

def industry_score(a, s):
    """Baseline: koliko je neobična djelatnost dobavljača za ovog naručioca (-log udjela njegovih ranijih pobjednika iz te sekcije)."""
    sec = SEC_OF[s]; c = np.array([a_sec.get((x, y), 0) for x, y in zip(a, sec)], dtype=float)
    t = np.array([a_tot.get(x, 0) for x in a], dtype=float)
    return -np.log((c + 5 * glob_p[np.maximum(sec, 0)]) / (t + 5))

RES_ACT = {}
for gi, gname in enumerate(GROUPS):
    D_ = SYN[gname]; nc = D_["n_clean"]; ids = D_["ids_all"][:nc]; X = D_["Xall"][:nc]
    rg = np.random.default_rng(SEED + 300 + gi)
    r = E1.reindex(ids); has = r.a.notna().values
    a0 = np.where(has, r.a.values, 0).astype(int); s0 = np.where(has, r.s.values, 0).astype(int)
    elig = np.where(has & (SEC_OF[s0] >= 0))[0]                       # redovi čiji pobjednik ima poznatu djelatnost
    n = min(D_["sets"]["A_vrijednost"], len(elig)); base = rg.choice(elig, n, replace=False)
    pool = sup_nodes[SEC_OF[sup_nodes] >= 0]; p = sdeg[pool].astype(float) + 1; p /= p.sum()
    cand = rg.choice(pool, size=(n, 300), p=p); sec0 = SEC_OF[s0[base]][:, None]
    mF = SEC_OF[cand] != sec0; mG = (SEC_OF[cand] == sec0) & (cand != s0[base][:, None])
    keep = mF.any(1) & mG.any(1); base, cand, mF, mG = base[keep], cand[keep], mF[keep], mG[keep]
    sF = cand[np.arange(len(base)), mF.argmax(1)]; sG = cand[np.arange(len(base)), mG.argmax(1)]
    sE = rg.choice(sup_nodes, len(base), p=(sdeg[sup_nodes].astype(float) + 1) / (sdeg[sup_nodes].astype(float) + 1).sum())
    n = len(base); print(f"\n=== {gname}: čistih redova {len(elig)}, po skupu anomalija {n}")
    sets = {"E_dobavljac": sE, "F_druga_djelatnost": sF, "G_ista_djelatnost": sG}
    cl = elig                                                                # čisti redovi s poznatom djelatnošću
    scores = {}
    for act_flag, label, model in [(False, "TenderFuse (bez djelatnosti)", FUSE_MODELS[(gname, "tabela+tekst+graf")]),
                                   (True, "TenderFuse + djelatnost", FUSE_ACT[gname])]:
        def comp(rows, s_over):
            M = build_modal2(ids[rows], "test", act=act_flag, s_over=s_over)
            return fuse_score(model, X[rows], M, [1, 1, 1])["sup"], M["mods"][2][:, 64]     # sirova ocjena dobavljača, log1p(raniji ugovori para)
        sc, st0 = comp(cl, None); scores[label] = {"clean": sc}; pair_clean = st0
        for k, s_ in sets.items(): scores[label][k] = comp(base, s_)[0]
        if not act_flag:
            scores["Brojanje parova (baseline)"] = {"clean": -pair_clean}
            for k, s_ in sets.items(): scores["Brojanje parova (baseline)"][k] = -comp(base, s_)[1]
    scores["Djelatnost naručioca (baseline)"] = {"clean": industry_score(a0[cl], s0[cl])}
    for k, s_ in sets.items(): scores["Djelatnost naručioca (baseline)"][k] = industry_score(a0[base], s_)
    for mname, sc in scores.items():
        for k in sets:
            neg = sc["clean"][~np.isnan(sc["clean"])]; pos = sc[k][~np.isnan(sc[k])]
            RES_ACT[f"{gname} | {mname} | {k} protiv čistih"] = {"AUROC": round(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]), 3)}
        f_, g_ = sc["F_druga_djelatnost"], sc["G_ista_djelatnost"]; ok_ = ~np.isnan(f_) & ~np.isnan(g_)
        RES_ACT[f"{gname} | {mname} | F protiv G"] = {"AUROC": round(roc_auc_score(np.r_[np.ones(ok_.sum()), np.zeros(ok_.sum())], np.r_[f_[ok_], g_[ok_]]), 3)}
T_ = pd.DataFrame(RES_ACT).T
T_[["grupa", "metoda", "poređenje"]] = T_.index.to_series().str.split(r" \| ", expand=True).values
for g_ in T_.grupa.unique():
    print(f"\nAUROC — {g_}\n", T_[T_.grupa == g_].pivot(index="metoda", columns="poređenje", values="AUROC").round(3).to_string())
save_json(RES_ACT, "djelatnost_results_v1.json")
