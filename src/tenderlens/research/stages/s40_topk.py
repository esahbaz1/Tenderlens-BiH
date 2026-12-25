"""Liste najneuobičajenijih postupaka."""
feats_s = [c for c in FEATS if c not in LEAK_OFFERS]
tst["ae_all"] = ae_scores(FEATS, trs, tst)
lab = trn[trn.y_single.notna()].sample(min(150_000, int(trn.y_single.notna().sum())), random_state=0)
Xf = lambda d: np.hstack([d[feats_s].values.astype("float32"), d[GCOLS].values.astype("float32"),
                          Z[d.name_idx.values.astype(int)]])
clf = HGB(max_iter=200, early_stopping=True, random_state=0).fit(Xf(lab), lab.y_single.values)
tst["p_single"] = clf.predict_proba(Xf(tst))[:, 1]

P_ = pd.read_parquet(DATA_DIR / "procedures_clean.parquet", columns=["Id", "Name"]).rename(columns={"Id": "procedure_id", "Name": "naziv"})
A_ = pd.read_parquet(DATA_DIR / "contractingauthorities_clean.parquet", columns=["Id", "Name"]).rename(columns={"Id": "ContractingAuthorityId", "Name": "naručilac"})
ok = tst[(tst.Status == "Completed") & (tst.total_award_value > 0)].merge(P_, on="procedure_id", how="left").merge(A_, on="ContractingAuthorityId", how="left")
ok["naziv_n"] = ok.naziv.fillna("").str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()

def diverse(d, col, n=100, per_name=2, per_auth=3):
    d = d.sort_values(col, ascending=False)
    d = d[d.groupby("naziv_n").cumcount() < per_name]
    return d[d.groupby("ContractingAuthorityId").cumcount() < per_auth].head(n)

cols = ["procedure_id", "Type", "naručilac", "naziv", "total_award_value", "total_estimated_value",
        "ratio", "max_received_offers", "ae_all", "p_single"]
for nm in ["ae_all", "p_single"]:
    t = diverse(ok, nm)
    out = OUT_DIR / f"pregled_{nm}_v3.csv"
    t[cols].assign(ocjena_0_2="", napomena="").to_csv(out, index=False, encoding="utf-8-sig"); persist(out)
    print(f"\n{nm}: top 10\n", t[["Type", "naručilac", "naziv", "total_award_value", "ratio", "max_received_offers"]].head(10).to_string())
    print("udio jedne ponude među poznatima:", round((t.max_received_offers.dropna() == 1).mean(), 3))

ext = (ok.ratio > 10) | (ok.ratio < 0.1)
print("\nosnovna stopa ekstremnog odnosa (test, završeni):", round(ext.mean(), 4), "| n =", int(ext.sum()))
for col in ["ae_all", "p_single"]:
    for k in [30, 100, 300]:
        t = ok.nlargest(k, col)
        print(f"{col:9s} top {k:3d}: ekstremni odnos = {((t.ratio > 10) | (t.ratio < 0.1)).mean():.3f}")
print("\nSada ručno ocijeni prvih 30 redova svakog CSV-a (kolona ocjena_0_2: 0 normalno, 1 neobično, 2 vrijedi provjeriti).")

SUP_BUCKETS = True    # True: rep ocjene dobavljača računa se zasebno i po popularnosti dobavljača (0, 1, 2–4, 5–19, 20+ naručilaca)
if "FUSE_MODELS" in globals():
    g0 = list(GROUPS)[0]; D0 = SYN[g0]; nc = D0["n_clean"]
    key = (g0, "tabela+tekst+graf"); FS = FUSE_SCORES[key]; fm0 = FUSE_MODELS[key]
    orig = FUSE_SCORES.get((g0, "TenderFuse (original)"), FS)
    sdeg_row = np.expm1(D0["M"]["mods"][2][:nc, -1])                          # broj naručilaca dobavljača u historiji
    grp = np.digitize(sdeg_row, [1, 2, 5, 20]) if SUP_BUCKETS else (sdeg_row < 0.5).astype(int)
    sup_real = np.full(nc, np.nan)
    for k_ in np.unique(grp):
        m_ = grp == k_
        if m_.sum() > 1: sup_real[m_] = tail_score(orig["zs"]["sup"][:nc][m_])
    comps_real = {"tab": tail_score(SCORES[(g0, f"Autoencoder ({AE_SEEDS} seed)")][:nc]),
                  "text": tail_score(orig["zs"]["text"][:nc]), "sup": sup_real}
    fused_real = np.vstack([np.nan_to_num(comps_real[k], nan=-np.inf) for k in ("tab", "text", "sup")]).max(0)
    top = np.argsort(-fused_real)[:800]                                         # samo stvarni test redovi
    Mtop = {"mods": [a[top] for a in D0["M"]["mods"]], "av": D0["M"]["av"][top]}
    zt = {k: comps_real[k][top] for k in ("tab", "text", "sup")}
    src_ = np.array(["tabela", "tekst", "dobavljač"])[np.argmax(np.vstack([np.nan_to_num(zt[k], nan=-1e9) for k in zt]), axis=0)]
    st_ = D0["M"]["mods"][2][top][:, -3:]                                   # statistike para: log1p(raniji ugovori), udio, log1p(popularnost)
    sid_ = E1.reindex(D0["ids_all"][top]).s.values
    info = df.drop_duplicates("procedure_id").set_index("procedure_id").reindex(D0["ids_all"][top])
    R_ = pd.DataFrame({"procedure_id": D0["ids_all"][top], "Type": info.Type.values, "Status": info.Status.values,
                       "ContractingAuthorityId": info.ContractingAuthorityId.values,
                       "total_award_value": info.total_award_value.values, "total_estimated_value": info.total_estimated_value.values,
                       "max_received_offers": info.max_received_offers.values,
                       "fuzija_s": fused_real[top], "s_tabela": zt["tab"], "s_tekst": zt["text"], "s_dobavljač": zt["sup"],
                       "glavni_izvor": src_,
                       "raniji_ugovori_para": np.rint(np.expm1(st_[:, 0])).astype(int),
                       "dobavljač_kod_N_naručilaca": np.rint(np.expm1(st_[:, 2])).astype(int),
                       "dobavljač_id": [nodes[int(x)] if x == x else "" for x in sid_],
                       "top_feature_greske": ae_objasni(g0, top)})
    R_["top_feature_greske"] = np.where(R_.glavni_izvor == "tabela", R_.top_feature_greske, "(izvor nije tabela: vidi dobavljač/tekst)")
    R_["ratio"] = R_.total_award_value / R_.total_estimated_value
    R_ = R_.merge(P_, on="procedure_id", how="left").merge(A_, on="ContractingAuthorityId", how="left")
    R_ = R_[(R_.Status == "Completed") & (R_.total_award_value > 0)].copy()
    R_["naziv_n"] = R_.naziv.fillna("").str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    Rt = diverse(R_, "fuzija_s")
    out = OUT_DIR / "pregled_fuzija_v1.csv"
    Rt[["procedure_id", "Type", "naručilac", "naziv", "total_award_value", "total_estimated_value", "ratio",
        "max_received_offers", "fuzija_s", "s_tabela", "s_tekst", "s_dobavljač", "glavni_izvor",
        "raniji_ugovori_para", "dobavljač_kod_N_naručilaca", "dobavljač_id", "top_feature_greske"]] \
        .assign(ocjena_0_2="", napomena="").to_csv(out, index=False, encoding="utf-8-sig"); persist(out)
    print("\nFuzija top 10:\n", Rt[["naručilac", "naziv", "total_award_value", "ratio", "glavni_izvor", "top_feature_greske"]].head(10).to_string())
    print("glavni izvor u top-100:", Rt.head(100).glavni_izvor.value_counts().to_dict())
    print("u top-100: novi par =", round((Rt.head(100).raniji_ugovori_para == 0).mean(), 2),
          "| medijan broja naručilaca dobavljača =", Rt.head(100)["dobavljač_kod_N_naručilaca"].median(),
          "| jedna ponuda =", round((Rt.head(100).max_received_offers.dropna() == 1).mean(), 2),
          "| ekstremni odnos =", round(((Rt.head(100).ratio > 10) | (Rt.head(100).ratio < 0.1)).mean(), 2))
    TOPFUSE = Rt
