"""Baseline modeli: Isolation Forest, ECOD i autoencoder."""
for gi, gname in enumerate(GROUPS):
    SYN[gname] = build_syn(gi, gname)
    D_ = SYN[gname]
    print(f"\n=== {gname}: train={len(D_['Xtr'])}, normalnih test={D_['n_clean']}, anomalije={D_['sets']}")
    print("    uklonjeni sirovi duplikati:", D_["dropped"])
    Xtr, Xall = D_["Xtr"], D_["Xall"]
    eval_scores(gname, "IsolationForest",
                -IsolationForest(n_estimators=200, n_jobs=-1, random_state=SEED).fit(Xtr).score_samples(Xall))
    eval_scores(gname, "ECOD", ECOD().fit(Xtr).decision_function(Xall))
    eval_scores(gname, f"Autoencoder ({AE_SEEDS} seed)",
                np.mean([ae_fit_score(Xtr, Xall, seed=s) for s in range(AE_SEEDS)], axis=0))

print("\n", pd.DataFrame(RES_SYN).T.to_string())
save_json(RES_SYN, "sint_results_v2.json")
