"""Uzorak za slijepi ručni pregled."""
def _uzorak_za_pregled():
    if (OUT_DIR / "pregled_slijepi.csv").exists():
        print("Uzorak već postoji, ne diram ga."); return
    import numpy as np, pandas as pd
    base = df.drop_duplicates("procedure_id").set_index("procedure_id")
    flagged_ids = set(SVE.procedure_id)
    rows = []
    for gname in GROUPS:
        g = SHORT[gname]; D_ = SYN[gname]; nc = D_["n_clean"]; ids = D_["ids_all"][:nc]
        par = np.rint(np.expm1(D_["M"]["mods"][2][:nc, -3])).astype(int)
        F = SVE[SVE.grupa == g].sample(frac=1, random_state=1).drop_duplicates("naručilac")
        F = F.groupby("glavni_izvor").head(7)
        ok = np.array([i for i in range(nc) if ids[i] not in flagged_ids])
        pick = np.random.default_rng(1).choice(ok, len(F), replace=False)
        rows += [(g, p, 1, iz) for p, iz in zip(F.procedure_id, F.glavni_izvor)]
        rows += [(g, ids[i], 0, "") for i in pick]

    K = pd.DataFrame(rows, columns=["grupa", "procedure_id", "oznacen", "izvor"])
    K = K.sample(frac=1, random_state=2).reset_index(drop=True)
    K.insert(0, "rb", K.index + 1)

    par_all = {}
    for gname in GROUPS:
        D_ = SYN[gname]; nc = D_["n_clean"]
        par_all.update(zip(D_["ids_all"][:nc], np.rint(np.expm1(D_["M"]["mods"][2][:nc, -3])).astype(int)))

    S = K[["rb", "grupa", "procedure_id"]].copy()
    info = base.reindex(S.procedure_id)
    for c in ["Type", "ContractingAuthorityId", "total_estimated_value", "total_award_value", "max_received_offers"]:
        S[c] = info[c].values
    S = S.merge(P_, on="procedure_id", how="left").merge(A_, on="ContractingAuthorityId", how="left")
    S["raniji_ugovori_para"] = S.procedure_id.map(par_all)
    S = S.sort_values("rb")[["rb", "grupa", "procedure_id", "Type", "naručilac", "naziv", "total_estimated_value",
                             "total_award_value", "max_received_offers", "raniji_ugovori_para"]]
    S["ocjena_0_2"] = ""; S["komentar"] = ""
    S.to_csv(OUT_DIR / "pregled_slijepi.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "pregled_slijepi.csv")
    K.to_csv(OUT_DIR / "pregled_kljuc.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "pregled_kljuc.csv")
    print(len(S), "redova za pregled")

_uzorak_za_pregled()
