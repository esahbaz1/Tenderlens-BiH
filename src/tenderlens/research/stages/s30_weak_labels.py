"""Poređenje sa slabim oznakama i intervali pouzdanosti."""
comp = df[df.Type.isin(["OpenProcedure", "CompetitiveRequest"]) & df.split.isin(["train", "val", "test"])].copy()
comp["ratio"] = np.where((comp.total_award_value > 0) & (comp.total_estimated_value > 0),
                         comp.total_award_value / comp.total_estimated_value, np.nan)
comp["y_single"] = np.where(comp.max_received_offers > 0, (comp.max_received_offers == 1).astype(float), np.nan)
q98 = comp.groupby("ref_year")["ratio"].transform(lambda s: s.quantile(0.98))
comp["y_ratio_rel"] = np.where(comp.ratio.notna(), ((comp.ratio >= q98) & (comp.ratio > 1)).astype(float), np.nan)
for f in ["y_single", "y_ratio_rel"]:
    for s_ in ["train", "test"]:
        v = comp.loc[comp.split == s_, f]
        print(f"{f} [{s_}]: poznato={v.notna().sum():,}, pozitivnih={int(v.sum()):,}, udio={v.mean():.3f}")

Ed = E.merge(S[["procedure_id", "ref_date"]], left_on="proc", right_on="procedure_id") \
      .sort_values("ref_date", kind="stable")
Ed["prior_pair"] = Ed.groupby(["auth", "sup"]).cumcount()
Ed["prior_auth"] = Ed.groupby("auth").cumcount()
Ed["prior_sup"]  = Ed.groupby("sup").cumcount()
Ed["share_pair"] = Ed.prior_pair / Ed.prior_auth.clip(lower=1)
Ed["new_pair"]   = (Ed.prior_pair == 0).astype(float)
Ed["new_sup"]    = (Ed.prior_sup == 0).astype(float)
gf = Ed.groupby("proc").agg(prior_pair=("prior_pair", "max"), share_pair=("share_pair", "max"),
                            prior_auth=("prior_auth", "max"), prior_sup=("prior_sup", "max"),
                            new_pair=("new_pair", "max"), new_sup=("new_sup", "max"))
GCOLS = list(gf.columns)
comp = comp.join(gf, on="procedure_id")

Et = E[E.split == "test"]
with torch.no_grad():
    gs = -m.score(Zall, torch.tensor(Et.a.values, device=DEV), torch.tensor(Et.s.values, device=DEV)).cpu().numpy()
comp["sage"] = comp.procedure_id.map(pd.Series(gs, index=Et.proc.values).groupby(level=0).max())
print("\nPostupaka u comp:", f"{len(comp):,}", "| s grafovskim feature-ima:", f"{comp.prior_pair.notna().mean():.3f}")

assert "Z" in globals(), "Prvo pokreni fazu s12"
trn = comp[comp.split == "train"]; tst = comp[comp.split == "test"].copy()
tst_X = Z[tst.name_idx.values.astype(int)]

def auc_ci(y, p, B=200, seed=0):
    r = np.random.default_rng(seed); n = len(y); a = []
    for _ in range(B):
        i = r.integers(0, n, n)
        if y[i].min() != y[i].max(): a.append(roc_auc_score(y[i], p[i]))
    return round(np.percentile(a, 2.5), 3), round(np.percentile(a, 97.5), 3)

RES_WEAK = {}
trs = trn.sample(min(200_000, len(trn)), random_state=0)
for flag, drop in [("y_single", LEAK_OFFERS), ("y_ratio_rel", LEAK_VALUE)]:
    feats = [c for c in FEATS if c not in drop]
    tst["ae"] = ae_scores(feats, trs, tst)
    y = tst[flag].values
    for nm, col in [("Autoencoder (bez leak kolona)", "ae"), ("GraphSAGE", "sage"),
                    ("udio para kod naručioca", "share_pair"), ("nov par", "new_pair")]:
        v = tst[col].values.astype(float); ok = ~np.isnan(y) & ~np.isnan(v)
        if ok.sum() > 100 and len(np.unique(y[ok])) > 1:
            RES_WEAK[f"{flag} | nenadzirano | {nm}"] = {
                "AUROC": round(roc_auc_score(y[ok], v[ok]), 3), "CI95": auc_ci(y[ok], v[ok]),
                "AP": round(average_precision_score(y[ok], v[ok]), 3), "baza": round(float(y[ok].mean()), 3)}

    lab_tr = trn[trn[flag].notna()]; lab_tr = lab_tr.sample(min(150_000, len(lab_tr)), random_state=0)
    lab_te = tst[tst[flag].notna()]
    def M(d, parts):
        mats = []
        if "T" in parts: mats.append(d[feats].values.astype("float32"))
        if "G" in parts: mats.append(d[GCOLS].values.astype("float32"))
        if "X" in parts: mats.append(Z[d.name_idx.values.astype(int)])
        return np.hstack(mats)
    for parts in ["T", "G", "X", "TG", "TX", "TGX"]:
        clf = HGB(max_iter=200, early_stopping=True, random_state=0).fit(M(lab_tr, parts), lab_tr[flag].values)
        p = clf.predict_proba(M(lab_te, parts))[:, 1]; yy = lab_te[flag].values
        RES_WEAK[f"{flag} | nadzirano | {parts}"] = {
            "AUROC": round(roc_auc_score(yy, p), 3), "CI95": auc_ci(yy, p),
            "AP": round(average_precision_score(yy, p), 3), "baza": round(float(yy.mean()), 3)}

if "FUSE_SCORES" in globals():
    g0 = list(GROUPS)[0]; D0 = SYN[g0]; nc = D0["n_clean"]
    lab_ = comp.drop_duplicates("procedure_id").set_index("procedure_id")[["y_single", "y_ratio_rel"]].reindex(D0["ids_all"][:nc])
    FSc = FUSE_SCORES[(g0, "tabela+tekst+graf")]
    for flag in ["y_single", "y_ratio_rel"]:
        yv = lab_[flag].values
        for nm, sv in [("Ansambl (max)", FSc["fused"][:nc]), ("Ansambl: tabela (AE)", FSc["zs"]["tab"][:nc]),
                       ("Ansambl: tekst", FSc["zs"]["text"][:nc]), ("Ansambl: dobavljač", FSc["zs"]["sup"][:nc])]:
            ok_ = ~np.isnan(yv) & ~np.isnan(sv)
            if ok_.sum() > 100 and len(np.unique(yv[ok_])) > 1:
                RES_WEAK[f"{flag} | nenadzirano | {nm}"] = {
                    "AUROC": round(roc_auc_score(yv[ok_], sv[ok_]), 3), "CI95": auc_ci(yv[ok_], sv[ok_]),
                    "AP": round(average_precision_score(yv[ok_], sv[ok_]), 3), "baza": round(float(yv[ok_].mean()), 3)}

print(pd.DataFrame(RES_WEAK).T.to_string())
save_json(RES_WEAK, "weak_results_v3.json")
print("\nNAPOMENA: bootstrap CI pretpostavlja nezavisne postupke; postupci istog naručioca su korelirani, pa su pravi intervali širi.")
