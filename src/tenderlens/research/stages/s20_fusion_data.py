"""Priprema modaliteta za TenderFuse."""
assert "Zall" in globals() and "Z" in globals(), "Prvo pokreni faze s12 i s13"
Zg = Zall.detach().cpu().numpy().astype("float32")
Zg = Zg / (float(Zg[sup_nodes].std()) or 1.0)
E1 = E.drop_duplicates("proc").set_index("proc")[["a", "s"]]        # prvi pobjednik po postupku
Etr = E[E.split == "train"]
pc_tr = Etr.groupby(["a", "s"]).size().to_dict(); ac_tr = Etr.groupby("a").size().to_dict()
ac_h = hist.groupby("a").size().to_dict()                           # hist, pc, sdeg iz faze s13

def graph_mods(ids, train, s_over=None):
    """Za procedure ids vraća embedding naručioca, [embedding dobavljača + statistike para] i dostupnost."""
    r = E1.reindex(ids); has = r.a.notna().values
    a = np.where(has, r.a.values, 0).astype(int)
    s = np.where(has, r.s.values, 0).astype(int) if s_over is None else np.asarray(s_over).astype(int)
    P_, A_ = (pc_tr, ac_tr) if train else (pc, ac_h)
    cnt = np.array([P_.get((x, y), 0) for x, y in zip(a, s)], dtype="float64")
    ac = np.array([A_.get(x, 0) for x in a], dtype="float64")
    if train:                                                       # izbaci sam postupak iz historije
        cnt = np.maximum(cnt - 1, 0); ac = np.maximum(ac - 1, 0)
    st = np.c_[np.log1p(cnt), cnt / (ac + 1), np.log1p(sdeg[s])].astype("float32")
    return Zg[a].astype("float32"), np.c_[Zg[s], st].astype("float32"), has

def build_modal(ids, train, s_over=None, t_over=None):
    ni = name_idx_of(ids) if t_over is None else t_over
    GA, GS, has = graph_mods(ids, train, s_over)
    return {"mods": [Z[ni].astype("float32"), GA, GS],
            "av": np.c_[np.ones(len(ids), bool), has, has]}

def cat_modal(*Ms):
    return {"mods": [np.vstack([M["mods"][i] for M in Ms]) for i in range(3)],
            "av": np.vstack([M["av"] for M in Ms])}

def extend_syn(gi, gname):
    """Dodaje anomalije D (naziv zamijenjen nazivom drugog postupka) i E (pobjednik zamijenjen dobavljačem
    izvučenim po popularnosti) i ponovo evaluira sve ranije modele na proširenom skupu."""
    D_ = SYN[gname]
    if "D_tekst" in D_["sets"]: return
    rg = np.random.default_rng(SEED + 100 + gi)
    nc = D_["n_clean"]; n = D_["sets"]["A_vrijednost"]; old_len = len(D_["Xall"])
    iD = rg.choice(nc, n, replace=False); iE = rg.choice(nc, n, replace=False)
    other = (iD + rg.integers(1, nc, n)) % nc                       # sigurno drugi red
    ids = D_["ids_all"]
    p = sdeg[sup_nodes].astype(float) + 1; p /= p.sum()
    D_["M"] = cat_modal(build_modal(ids, False),
                        build_modal(ids[iD], False, t_over=name_idx_of(ids[other])),
                        build_modal(ids[iE], False, s_over=rg.choice(sup_nodes, n, p=p)))
    D_["Mtr"] = build_modal(D_["ids_tr"], True)
    D_["Xall"] = np.vstack([D_["Xall"], D_["Xall"][iD], D_["Xall"][iE]])
    D_["ids_all"] = np.r_[ids, ids[iD], ids[iE]]
    D_["sets"] = {**D_["sets"], "D_tekst": n, "E_dobavljac": n}
    for (g_, mdl), s in list(SCORES.items()):                       # tabelarni modeli: D/E imaju isti red kao izvorni
        if g_ == gname and len(s) == old_len:
            eval_scores(gname, mdl, np.r_[s, s[iD], s[iE]])
    print(f"{gname}: dostupnost modaliteta [tekst, naručilac, dobavljač] = {D_['M']['av'].mean(0).round(3)}")

from scipy.stats import rankdata
def tail_score(s):
    v = ~np.isnan(s); out = np.full(len(s), np.nan)
    if v.any(): out[v] = -np.log10(1 - rankdata(s[v]) / (v.sum() + 1))
    return out

def fuse_combine(parts):
    ts = {k: tail_score(parts[k]) for k in ("tab", "text", "sup")}
    fused = np.vstack([np.nan_to_num(ts[k], nan=-np.inf) for k in ts]).max(0)
    return ts, fused
print("Funkcije za fuziju spremne.")
