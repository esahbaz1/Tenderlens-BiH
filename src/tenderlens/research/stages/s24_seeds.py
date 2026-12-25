"""Stabilnost rezultata kroz više seed-ova."""
RUN_SEEDS = True
SEED_RUNS = [1, 2]
SEED_VARIANTS = ["tabela+tekst", "tabela+graf", "tabela+tekst+graf"]
SEED_SUMMARY = None
if RUN_SEEDS and "FUSE_SCORES" in globals():
    def auroc_sets(gname, s):
        D_ = SYN[gname]; off = D_["n_clean"]; out_ = {}
        for aname, n in D_["sets"].items():
            idx = np.r_[0:D_["n_clean"], off:off + n]; y = np.r_[np.zeros(D_["n_clean"]), np.ones(n)]; off += n
            out_[aname] = roc_auc_score(y, s[idx])
        return out_
    def seed0(gname, label):                                  # rezultat seed-a 0
        return {a: RES_SYN[f"{gname} | {a} | {label}"]["AUROC"] for a in SYN[gname]["sets"]
                if f"{gname} | {a} | {label}" in RES_SYN}
    RUNS = {}                                                 # (grupa, oznaka) -> lista rječnika AUROC po anomaliji
    for gname in GROUPS:
        D_ = SYN[gname]; unseen = D_["M"]["mods"][2][:, -1] == 0
        ae_t = tail_score(SCORES[(gname, f"Autoencoder ({AE_SEEDS} seed)")])
        for vname in SEED_VARIANTS:
            allow = FUSE_VARIANTS[vname]
            labs = []
            if allow[0]: labs.append((f"Komponenta tekst [{vname}]", "text"))
            if allow[1] or allow[2]: labs.append((f"Komponenta dobavljač [{vname}]", "sup"))
            if vname == "tabela+tekst+graf": labs += [("Ansambl (AE + tekst + dobavljač): max", "ens_max"), ("Ansambl (AE + tekst + dobavljač): zbir", "ens_sum")]
            for lab, _ in labs: RUNS.setdefault((gname, lab), []).append(seed0(gname, lab))
            for sd in SEED_RUNS:
                print(f"\n=== seed {sd} | {gname} | {vname}")
                fmod = fuse_train(D_["Xtr"], D_["Mtr"], allow, seed=sd)
                ts, _ = fuse_combine(fuse_score(fmod, D_["Xall"], D_["M"], allow))
                del fmod
                sup_s = strat_tail(ts["sup"], unseen) if STRATIFY_SUP else ts["sup"]
                for lab, kind in labs:
                    if kind in ("text", "sup"):
                        z = ts[kind]; s = np.where(np.isnan(z), np.nanmin(z), z)
                    else:
                        comps = [ae_t, ts["text"], sup_s]
                        s = (np.vstack([np.nan_to_num(c, nan=-np.inf) for c in comps]).max(0) if kind == "ens_max"
                             else np.vstack([np.nan_to_num(c, nan=0.0) for c in comps]).sum(0))
                    RUNS[(gname, lab)].append(auroc_sets(gname, s))
    SEED_SUMMARY = {}
    for (g_, lab), lst in RUNS.items():
        for a in SYN[g_]["sets"]:
            v = [r[a] for r in lst if a in r]
            if len(v) > 1:
                SEED_SUMMARY[f"{g_} | {a} | {lab}"] = {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3), "n": len(v)}
    S_ = pd.DataFrame(SEED_SUMMARY).T
    S_[["grupa", "anomalija", "model"]] = S_.index.to_series().str.split(r" \| ", expand=True).values
    S_["AUROC"] = S_.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
    for g_ in S_.grupa.unique():
        print(f"\nAUROC (srednja vrijednost ± std preko {1 + len(SEED_RUNS)} seed-a) — {g_}")
        print(S_[S_.grupa == g_].pivot(index="model", columns="anomalija", values="AUROC").to_string())
    save_json(SEED_SUMMARY, "seed_results_v1.json")
else:
    print("Preskočeno (RUN_SEEDS = False ili nema rezultata faze s22).")
