"""Ocjene i oznake anomalija za sve ocijenjene postupke."""
from sklearn.decomposition import PCA
FLAG_Q = 0.99

def _embed(self, x, mods, av):                                 # reprezentacija bez maski
    tok = x.unsqueeze(-1) * self.w + self.b
    P = [self.proj[i](mods[i]) for i in range(3)]; mm = ~av
    mt = [(torch.where(mm[:, i:i + 1], self.modmask[i].expand_as(P[i]), P[i]) + self.modemb[i]).unsqueeze(1) for i in range(3)]
    return self.enc(torch.cat([tok] + mt, 1)).mean(1)
TenderFuse.embed = _embed

def real_scores(gname):
    D_ = SYN[gname]; nc = D_["n_clean"]; orig = FUSE_SCORES[(gname, "TenderFuse (original)")]
    sd = np.expm1(D_["M"]["mods"][2][:nc, -1]); grp = np.digitize(sd, [1, 2, 5, 20]) if SUP_BUCKETS else (sd < 0.5).astype(int)
    sup = np.full(nc, np.nan)
    for k_ in np.unique(grp):
        m_ = grp == k_
        if m_.sum() > 1: sup[m_] = tail_score(orig["zs"]["sup"][:nc][m_])
    comps = {"tab": tail_score(SCORES[(gname, f"Autoencoder ({AE_SEEDS} seed)")][:nc]), "text": tail_score(orig["zs"]["text"][:nc]), "sup": sup}
    return comps, np.vstack([np.nan_to_num(comps[k], nan=-np.inf) for k in ("tab", "text", "sup")]).max(0)

SHORT = {"konkurentni (Open+CompReq)": "konkurentni", "DirectAgreement": "DirectAgreement"}
ALL_FLAGS, MAPA = [], {}
for gname in GROUPS:
    D_ = SYN[gname]; nc = D_["n_clean"]; comps, fused = real_scores(gname)
    thr = np.quantile(fused, FLAG_Q); idx = np.where(fused >= thr)[0]
    fm_ = FUSE_MODELS[(gname, "tabela+tekst+graf")]
    src = np.array(["tabela", "tekst", "dobavljač"])[np.argmax(np.vstack([np.nan_to_num(comps[k][idx], nan=-1e9) for k in ("tab", "text", "sup")]), axis=0)]
    st = D_["M"]["mods"][2][idx][:, -3:]; sid = E1.reindex(D_["ids_all"][idx]).s.values
    info = df.drop_duplicates("procedure_id").set_index("procedure_id").reindex(D_["ids_all"][idx])
    T = pd.DataFrame({"grupa": SHORT[gname], "procedure_id": D_["ids_all"][idx], "Type": info.Type.values, "Status": info.Status.values,
                      "ContractingAuthorityId": info.ContractingAuthorityId.values, "total_award_value": info.total_award_value.values,
                      "total_estimated_value": info.total_estimated_value.values, "max_received_offers": info.max_received_offers.values,
                      "ocjena": fused[idx], "s_tabela": comps["tab"][idx], "s_tekst": comps["text"][idx], "s_dobavljač": comps["sup"][idx], "glavni_izvor": src,
                      "raniji_ugovori_para": np.rint(np.expm1(st[:, 0])).astype(int), "dobavljač_kod_N_naručilaca": np.rint(np.expm1(st[:, 2])).astype(int),
                      "dobavljač_id": [nodes[int(x)] if x == x else "" for x in sid],
                      "top_feature_greske": ae_objasni(gname, idx)})
    T["top_feature_greske"] = np.where(T.glavni_izvor == "tabela", T.top_feature_greske, "(izvor nije tabela)")
    T["ratio"] = T.total_award_value / T.total_estimated_value
    ALL_FLAGS.append(T.merge(P_, on="procedure_id", how="left").merge(A_, on="ContractingAuthorityId", how="left").sort_values("ocjena", ascending=False))
    print(f"{gname}: pregledano {nc}, označeno {len(idx)} (prag {thr:.2f}); izvori: {T.glavni_izvor.value_counts().to_dict()}")

    rs = np.random.default_rng(SEED).choice(nc, min(3000, nc), replace=False); rows_ = np.unique(np.r_[rs, idx])
    Mr = {"mods": [a[rows_] for a in D_["M"]["mods"]], "av": D_["M"]["av"][rows_]}
    embs = []
    with torch.no_grad():
        for i in range(0, len(rows_), 2048):
            x = torch.tensor(D_["Xall"][rows_[i:i + 2048]]).to(DEV); mb = [torch.tensor(a[i:i + 2048]).to(DEV) for a in Mr["mods"]]
            embs.append(fm_.embed(x, mb, torch.tensor(Mr["av"][i:i + 2048]).to(DEV)).cpu().numpy())
    H = PCA(30, random_state=0).fit_transform(np.vstack(embs))
    try:
        import umap; XY = umap.UMAP(n_neighbors=30, min_dist=0.25, random_state=SEED).fit_transform(H)
    except Exception as e:
        print("UMAP nije dostupan, koristim t-SNE:", repr(e)[:80]); from sklearn.manifold import TSNE; XY = TSNE(2, random_state=SEED, init="pca").fit_transform(H)
    fl = np.isin(rows_, idx); srcmap = dict(zip(idx, src)); sc_ = fused[rows_]
    nm = {pid: n for pid, n in zip(ALL_FLAGS[-1].procedure_id, ALL_FLAGS[-1].naziv.fillna(""))}
    MAPA[SHORT[gname]] = {"x": np.round(XY[:, 0], 3).tolist(), "y": np.round(XY[:, 1], 3).tolist(), "s": np.round(np.nan_to_num(sc_, neginf=0), 2).tolist(),
                          "fl": fl.astype(int).tolist(), "src": [["tabela", "tekst", "dobavljač"].index(srcmap[r]) if r in srcmap else -1 for r in rows_],
                          "id": [int(D_["ids_all"][r]) for r in rows_], "nm": [nm.get(int(D_["ids_all"][r]), "")[:90] if f else "" for r, f in zip(rows_, fl)]}
    plt.figure(figsize=(8, 6.5)); plt.scatter(XY[~fl, 0], XY[~fl, 1], s=4, c="#b8bfcc", alpha=.6, label="obični postupci")
    for k, (lab, col) in enumerate([("tabela", "#2e9d57"), ("tekst", "#e08a1e"), ("dobavljač", "#2956c9")]):
        m_ = fl & (np.array(MAPA[SHORT[gname]]["src"]) == k); plt.scatter(XY[m_, 0], XY[m_, 1], s=14, c=col, label=f"označeno: {lab}")
    plt.legend(fontsize=8); plt.title(f"2D mapa nabavki (TenderFuse + UMAP): {gname}", fontsize=10); plt.xticks([]); plt.yticks([]); plt.tight_layout()
    plt.savefig(OUT_DIR / "figures" / f"7_mapa_{SHORT[gname]}.png", dpi=160); plt.close("all"); persist(OUT_DIR / "figures" / f"7_mapa_{SHORT[gname]}.png")

SVE = pd.concat(ALL_FLAGS, ignore_index=True)
cols_ = ["grupa", "procedure_id", "Type", "Status", "naručilac", "naziv", "total_award_value", "total_estimated_value", "ratio", "max_received_offers",
         "ocjena", "s_tabela", "s_tekst", "s_dobavljač", "glavni_izvor", "raniji_ugovori_para", "dobavljač_kod_N_naručilaca", "dobavljač_id", "top_feature_greske"]
SVE[cols_].to_csv(OUT_DIR / "sve_anomalije_v1.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "sve_anomalije_v1.csv")
print(f"\nUkupno označeno: {len(SVE)} | po izvoru: {SVE.glavni_izvor.value_counts().to_dict()} | po grupi: {SVE.grupa.value_counts().to_dict()}")

assert "APP" in globals(), "Prvo pokreni faze s41 i s50"
APP["mapa"] = MAPA
APP["krive"] = KRIVE if "KRIVE" in globals() else None
APP["djelatnost"] = RES_ACT if "RES_ACT" in globals() else None
APP["pretreniranje"] = OVF.to_dict("records") if "OVF" in globals() else None
APP["sve_anomalije"] = {"n": int(len(SVE)), "prag": f"gornji {int(round((1 - FLAG_Q) * 100))}% po grupi", "po_izvoru": SVE.glavni_izvor.value_counts().to_dict()}
save_json(APP, "app_data.json")
