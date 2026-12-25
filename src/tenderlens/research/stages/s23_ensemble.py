"""Ansambl ocjena autoencodera, teksta i dobavljača."""
STRATIFY_SUP = True
assert "FUSE_SCORES" in globals(), "Prvo pokreni fazu s22"

def strat_tail(t, grp):
    out = np.full(len(t), np.nan)
    for g_ in (grp, ~grp):
        if g_.sum() > 1: out[g_] = tail_score(t[g_])
    return out

for gname in GROUPS:
    key = (gname, "tabela+tekst+graf"); okey = (gname, "TenderFuse (original)")
    if okey not in FUSE_SCORES: FUSE_SCORES[okey] = FUSE_SCORES[key]          # sačuvaj izvornu fuziju (pri prvom pokretanju)
    orig = FUSE_SCORES[okey]; D_ = SYN[gname]
    ae_t = tail_score(SCORES[(gname, f"Autoencoder ({AE_SEEDS} seed)")])
    text_t, sup_raw = orig["zs"]["text"], orig["zs"]["sup"]
    unseen = D_["M"]["mods"][2][:, -1] == 0                                    # dobavljač bez ijednog naručioca u historiji
    sup_t = strat_tail(sup_raw, unseen) if STRATIFY_SUP else sup_raw
    print(f"{gname}: nepoznatih dobavljača u skupu = {unseen[D_['M']['av'][:, 2]].mean():.3f}")

    def combine(comps):
        return (np.vstack([np.nan_to_num(c, nan=-np.inf) for c in comps]).max(0),
                np.vstack([np.nan_to_num(c, nan=0.0) for c in comps]).sum(0))
    mx0, sm0 = combine([ae_t, text_t, sup_raw])                                # bez stratifikacije (poređenje)
    mx, sm = combine([ae_t, text_t, sup_t])
    eval_scores(gname, "Ansambl bez stratifikacije: max", mx0)
    eval_scores(gname, "Ansambl bez stratifikacije: zbir", sm0)
    eval_scores(gname, "Ansambl (AE + tekst + dobavljač): max", mx)
    eval_scores(gname, "Ansambl (AE + tekst + dobavljač): zbir", sm)
    z = sup_t; eval_scores(gname, "Komponenta dobavljač (stratificirana)", np.where(np.isnan(z), np.nanmin(z), z))
    FUSE_SCORES[key] = {"zs": {"tab": ae_t, "text": text_t, "sup": sup_t},
                        "fused": mx, "med": orig["med"], "ens": True}          # dalje se koristi ansambl

    deg = np.expm1(D_["M"]["mods"][2][:, -1]); bgrp = np.digitize(deg, [1, 2, 5, 20])
    sup_b = np.full(len(bgrp), np.nan)
    for k_ in np.unique(bgrp):
        m_ = bgrp == k_
        if m_.sum() > 1: sup_b[m_] = tail_score(sup_raw[m_])
    mxb, smb = combine([ae_t, text_t, sup_b])
    eval_scores(gname, "Ansambl (strat. po popularnosti): max", mxb)
    eval_scores(gname, "Ansambl (strat. po popularnosti): zbir", smb)

R = pd.DataFrame(RES_SYN).T
R[["grupa", "anomalija", "model"]] = R.index.to_series().str.split(r" \| ", expand=True).values
pick = ["Autoencoder", "Fuzija (tabela+tekst+graf)", "Komponenta tekst [tabela+tekst+graf]",
        "Komponenta dobavljač", "Ansambl"]
for g_ in R.grupa.unique():
    sub = R[(R.grupa == g_) & R.model.str.startswith(tuple(pick))].pivot(index="model", columns="anomalija", values="AUROC")
    sub["prosjek"] = sub.mean(1)
    print(f"\nAUROC — {g_}\n", sub.round(3).to_string())
save_json(RES_SYN, "sint_results_v2.json")
