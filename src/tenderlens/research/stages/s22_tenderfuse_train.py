"""Evaluacija TenderFuse modela i ablacija modaliteta.

Anomalije: A, B, C (tabela), D (zamijenjen naziv), E (zamijenjen dobavljač)."""
assert DEV == "cuda" and SYN, "Treba GPU i faza s10"
FUSE_SCORES, FUSE_MODELS, SAVE = {}, {}, {}
for k_ in [k for k in RES_SYN if " | Fuzija" in k or " | Komponenta" in k]: del RES_SYN[k_]     # ukloni rezultate ranijeg pokretanja
for k_ in [k for k in SCORES if k[1].startswith(("Fuzija", "Komponenta"))]: del SCORES[k_]
for gi, gname in enumerate(GROUPS):
    extend_syn(gi, gname)
    D_ = SYN[gname]
    for vname, allow in FUSE_VARIANTS.items():
        print(f"\n=== {gname} | varijanta: {vname}")
        fmod = fuse_train(D_["Xtr"], D_["Mtr"], allow)
        parts = fuse_score(fmod, D_["Xall"], D_["M"], allow)
        ts, fused = fuse_combine(parts)
        eval_scores(gname, f"Fuzija ({vname})", fused)
        has = {"tab": True, "text": bool(allow[0]), "sup": bool(allow[1] or allow[2])}
        for k, lab in (("tab", "tabela"), ("text", "tekst"), ("sup", "dobavljač")):
            if has[k]:
                z = ts[k]; lo = np.nanmin(z) if np.isfinite(z).any() else 0.0
                eval_scores(gname, f"Komponenta {lab} [{vname}]", np.where(np.isnan(z), lo, z))
        if vname == "tabela+tekst+graf":
            torch.save(fmod.state_dict(), OUT_DIR / f"tenderfuse_{gi}.pt"); persist(OUT_DIR / f"tenderfuse_{gi}.pt")
        FUSE_SCORES[(gname, vname)] = {"zs": ts, "fused": fused, "med": parts["med"]}
        FUSE_MODELS[(gname, vname)] = fmod
        for k in ("tab", "text", "sup"): SAVE[f"{gi}|{vname}|{k}"] = ts[k]
        SAVE[f"{gi}|{vname}|fused"] = fused
np.savez_compressed(OUT_DIR / "fuse_scores_v2.npz", **SAVE); persist(OUT_DIR / "fuse_scores_v2.npz")

R = pd.DataFrame(RES_SYN).T
R[["grupa", "anomalija", "model"]] = R.index.to_series().str.split(r" \| ", expand=True).values
for g_ in R.grupa.unique():
    print(f"\nAUROC — {g_}")
    print(R[R.grupa == g_].pivot(index="model", columns="anomalija", values="AUROC").round(3).to_string())
save_json(RES_SYN, "sint_results_v2.json")
