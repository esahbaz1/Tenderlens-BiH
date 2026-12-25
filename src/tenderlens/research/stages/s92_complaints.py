"""Veza ocjena sa žalbama i pravnim lijekovima."""
RUN_ZALBE = True   # False = preskoči
if RUN_ZALBE:
  try:
      from sklearn.metrics import roc_auc_score, average_precision_score
      def _flag(path, col):
          t = pd.read_parquet(DATA_DIR / path, columns=["ProcedureId", col])
          return t.assign(h=t[col].astype(str).str.lower().eq("true")).groupby("ProcedureId").h.max()
      OUT_ = {"žalba (HasComplaint)": _flag("lots_clean.parquet", "HasComplaint"),
              "pravni lijek (LegalRemediesUsed)": _flag("awards_clean.parquet", "LegalRemediesUsed")}
      RES_ZAL = {}
      for gname in GROUPS:
          D_ = SYN[gname]; nc = D_["n_clean"]; ids = D_["ids_all"][:nc]; comps, fused = real_scores(gname)
          val = df.drop_duplicates("procedure_id").set_index("procedure_id").total_award_value.reindex(ids).values
          qb = pd.qcut(pd.Series(val).rank(method="first"), 4, labels=False, duplicates="drop").values
          for oname, ser in OUT_.items():
              y = ser.reindex(ids).fillna(False).astype(int).values
              if y.sum() < 30:
                  print(f"{gname} | {oname}: premalo pozitivnih ({y.sum()}), preskačem"); continue
              print(f"\n{gname} | {oname}: pozitivnih {y.sum()} od {len(y)} ({y.mean():.3f})")
              for cname, s in [("ansambl", fused), ("tabela", comps["tab"]), ("tekst", comps["text"]), ("dobavljač", comps["sup"])]:
                  s = np.nan_to_num(s, nan=np.nanmin(s[np.isfinite(s)]) if np.isfinite(s).any() else 0.0); s = np.where(np.isfinite(s), s, s[np.isfinite(s)].min())
                  au = roc_auc_score(y, s)
                  within = [roc_auc_score(y[qb == k], s[qb == k]) for k in np.unique(qb) if 0 < y[qb == k].sum() < (qb == k).sum()]
                  top = s >= np.quantile(s, 0.99); lift = y[top].mean() / y.mean()
                  RES_ZAL[f"{gname} | {oname} | {cname}"] = {"AUROC": round(au, 3), "AUROC unutar četvrtina po vrijednosti": round(float(np.mean(within)), 3), "lift gornjih 1%": round(float(lift), 2), "baza": round(float(y.mean()), 4)}
                  print(f"   {cname:10s} AUROC {au:.3f} | unutar četvrtina po vrijednosti {np.mean(within):.3f} | gornji 1% ima {lift:.2f}× češće")
      save_json(RES_ZAL, "zalbe_results_v1.json")
      print("\nTumačenje: unutar četvrtina po vrijednosti ≈ 0,5 znači da je veza samo posljedica veličine postupka.")
  except Exception as e:
    print("Žalbe preskočene:", repr(e)[:300])
