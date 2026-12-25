"""Kontrole: jednostavni baseline-i s istim modalitetima, radne tačke i provjere curenja."""
import re
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

assert "strat_tail" in globals() and "FUSE_SCORES" in globals(), "Prvo pokreni faze s22 i s23"
assert all("D_tekst" in SYN[g]["sets"] for g in GROUPS), "extend_syn (faza s20) nije pokrenut"

def _base(n):
    """Ime kolone bez sufiksa _log1p / _missing."""
    return re.sub(r"_(log1p|missing)$", "", n)

def sub_M(M, idx):
    return {"mods": [a[idx] for a in M["mods"]], "av": M["av"][idx]}

def clean_nan(s):
    """NaN i +-inf zamijeni najmanjom konačnom vrijednošću (red bez komponente nije sumnjiv)."""
    s = np.asarray(s, dtype="float64"); fin = np.isfinite(s)
    return np.where(fin, s, s[fin].min() if fin.any() else 0.0)

def tpr_at_fpr(y, s, fpr=0.01):
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))

def prec_at_k(y, s, k):
    k = int(min(k, len(s)))
    top = np.argpartition(-s, k - 1)[:k]
    return float(np.asarray(y)[top].mean())

def concat_raw(X, M):
    """[tabela | tekst 32 | naručilac 64 | dobavljač 67]; nedostupan modalitet = nule."""
    cols = [X] + [a * M["av"][:, i:i + 1] for i, a in enumerate(M["mods"])]
    return np.hstack(cols).astype("float32")

def concat_scaler(D_):
    Xc = concat_raw(D_["Xtr"], D_["Mtr"]); sc = StandardScaler().fit(Xc)
    f = lambda A: np.nan_to_num(np.clip(sc.transform(A), -10, 10)).astype("float32")
    return f(Xc), f

def ae_train(Xtr, seed=0, epochs=None):
    """Isti autoencoder kao u ae_fit_score, ali vraća model (za ponovnu upotrebu na novim podacima)."""
    epochs = epochs or AE_EPOCHS; torch.manual_seed(seed)
    m = AE(Xtr.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3); t = torch.tensor(Xtr)
    for _ in range(epochs):
        p = torch.randperm(len(t))
        for i in range(0, len(t), 1024):
            b = t[p[i:i + 1024]].to(DEV)
            loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

def ae_apply(m, X, bs=20000):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor(X[i:i + bs]).to(DEV)
            out.append(((m(x) - x) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out)
print("Pomoćne funkcije spremne.")

trn_ids = S[S.split == "train"]
Ztr_all = Z[name_idx_of(trn_ids.procedure_id.values)].astype("float64")
a_codes, a_uniq = pd.factorize(trn_ids.ContractingAuthorityId.values)
okc = a_codes >= 0
CEN = pd.DataFrame(Ztr_all[okc]).groupby(a_codes[okc]).sum().values
GCEN = Ztr_all.mean(0)
_nrm = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)
CEN, GCEN = _nrm(CEN), _nrm(GCEN)
cen_row = pd.Series(np.arange(len(a_uniq)), index=a_uniq)
auth_of = df.drop_duplicates("procedure_id").set_index("procedure_id")["ContractingAuthorityId"]
del Ztr_all

def text_fit(D_):
    """1 - cos(naziv, centroid naziva naručioca); nepoznat naručilac -> globalni centroid."""
    a = auth_of.reindex(D_["ids_all"]).values
    ci = cen_row.reindex(a).values.astype("float64"); ok = ~np.isnan(ci)
    cen = np.tile(GCEN, (len(ci), 1)); cen[ok] = CEN[ci[ok].astype(int)]
    t = _nrm(D_["M"]["mods"][0].astype("float64"))
    return 1 - (t * cen).sum(1)

def pair_scores(D_):
    """Manje ranijih saradnji para = sumnjivije (NaN tamo gdje nema grafa)."""
    st = D_["M"]["mods"][2][:, -3:].astype("float64"); has = D_["M"]["av"][:, 2]
    return np.where(has, -st[:, 0], np.nan), np.where(has, -st[:, 1], np.nan)

def fill_min(s):
    s = np.asarray(s, dtype="float64"); return np.where(np.isnan(s), np.nanmin(s), s)

for gname in GROUPS:
    D_ = SYN[gname]; print(f"\n=== {gname}")
    Xc_tr, fsc = concat_scaler(D_)
    Xc_all = fsc(concat_raw(D_["Xall"], D_["M"]))
    eval_scores(gname, "Baseline: AE nad konkatenacijom",
                np.mean([ae_fit_score(Xc_tr, Xc_all, seed=sd) for sd in range(AE_SEEDS)], axis=0))
    ifo = IsolationForest(n_estimators=200, n_jobs=-1, random_state=SEED).fit(Xc_tr)
    eval_scores(gname, "Baseline: IF nad konkatenacijom", -ifo.score_samples(Xc_all))
    tf = text_fit(D_)
    eval_scores(gname, "Baseline: tekst (centroid naručioca)", tf)
    pcnt, pshr = pair_scores(D_)
    eval_scores(gname, "Baseline: dobavljač (brojanje parova)", fill_min(pcnt))
    eval_scores(gname, "Baseline: dobavljač (udio para)", fill_min(pshr))

    ae_t = tail_score(SCORES[(gname, f"Autoencoder ({AE_SEEDS} seed)")])
    unseen = D_["M"]["mods"][2][:, -1] == 0
    comps = [ae_t, tail_score(tf), strat_tail(pcnt, unseen)]
    mx = np.vstack([np.nan_to_num(c, nan=-np.inf) for c in comps]).max(0)
    sm = np.vstack([np.nan_to_num(c, nan=0.0) for c in comps]).sum(0)
    eval_scores(gname, "Jednostavni ansambl (AE + centroid teksta + brojanje parova): max", mx)
    eval_scores(gname, "Jednostavni ansambl (AE + centroid teksta + brojanje parova): zbir", sm)

R9 = pd.DataFrame(RES_SYN).T
R9[["grupa", "anomalija", "model"]] = R9.index.to_series().str.split(r" \| ", expand=True).values
KEY9 = ["Autoencoder (%d seed)" % AE_SEEDS, "Baseline: AE nad konkatenacijom", "Baseline: IF nad konkatenacijom",
        "Baseline: tekst (centroid naručioca)", "Baseline: dobavljač (brojanje parova)",
        "Komponenta tekst [tabela+tekst+graf]", "Komponenta dobavljač (stratificirana)",
        "Ansambl (AE + tekst + dobavljač): zbir", "Ansambl (AE + tekst + dobavljač): max",
        "Jednostavni ansambl (AE + centroid teksta + brojanje parova): zbir",
        "Jednostavni ansambl (AE + centroid teksta + brojanje parova): max"]
for g_ in GROUPS:
    t = R9[R9.grupa == g_].pivot(index="model", columns="anomalija", values="AUROC")
    t = t.reindex([k for k in KEY9 if k in t.index]); t["prosjek"] = t.mean(1)
    print(f"\nAUROC — {g_}\n", t.round(3).to_string())
save_json(RES_SYN, "sint_results_v2.json")

EXT_ROWS = []
for (gname, model), s in SCORES.items():
    D_ = SYN[gname]
    if len(s) != len(D_["Xall"]): continue
    s = clean_nan(s); nc = D_["n_clean"]; off = nc
    for aname, n in D_["sets"].items():
        idx = np.r_[0:nc, off:off + n]; y = np.r_[np.zeros(nc), np.ones(n)]; ss = s[idx]
        row = {"grupa": gname, "model": model, "anomalija": aname,
               "AUROC": roc_auc_score(y, ss), "AP": average_precision_score(y, ss),
               "TPR@1%FPR": tpr_at_fpr(y, ss), "R-prec": prec_at_k(y, ss, n)}
        for k in TOPK: row[f"P@{k}"] = prec_at_k(y, ss, k)
        rg = np.random.default_rng(0)
        for r in CONTAM_RATES:
            na = max(10, int(r * nc))
            if na > n: continue
            pick = rg.choice(n, na, replace=False)
            row[f"AP@{r:.1%}"] = average_precision_score(np.r_[np.zeros(nc), np.ones(na)], s[np.r_[0:nc, off + pick]])
        EXT_ROWS.append(row); off += n

EXT = pd.DataFrame(EXT_ROWS)
EXT.round(4).to_csv(OUT_DIR / "prosirena_evaluacija_v1.csv", index=False, encoding="utf-8-sig")
persist(OUT_DIR / "prosirena_evaluacija_v1.csv")
KEY10 = [k for k in KEY9 if k in set(EXT.model)]
for metric in ["TPR@1%FPR", "P@100", "AP@1.0%"]:
    if metric not in EXT.columns: continue
    for g_ in GROUPS:
        t = EXT[(EXT.grupa == g_) & EXT.model.isin(KEY10)].pivot(index="model", columns="anomalija", values=metric)
        print(f"\n{metric} — {g_}\n", t.reindex(KEY10).round(3).to_string())

import matplotlib.pyplot as plt
FIGDIR = OUT_DIR / "figures"; FIGDIR.mkdir(exist_ok=True)
dfu = df.drop_duplicates("procedure_id").set_index("procedure_id")

def inject_mult(te_df, mode, f, rg, n):
    if mode == "C":
        pool = np.where((te_df.total_award_value > 0) & (te_df.total_estimated_value > 0))[0]; cols = ["total_award_value"]
    else:
        pool = np.where(te_df[RAW_VAL[0]].notna() & (te_df[RAW_VAL[0]] > 0))[0]; cols = RAW_VAL
    pos = rg.choice(pool, min(n, len(pool)), replace=False)
    sub = te_df.iloc[pos].copy()
    for c in cols:
        sub[c] = sub[c] * f; _sync(sub, c)
    return pos, sub

SEV = []
for gname in GROUPS:
    D_ = SYN[gname]; nc = D_["n_clean"]
    tr_df, te_df = dfu.loc[D_["ids_tr"]], dfu.loc[D_["ids_all"][:nc]]
    pre = Prep(FEATS).fit(tr_df); sel = dedupe_idx(pre.keep)
    X0 = pre.transform(te_df)[:, sel]
    assert np.allclose(X0[:200], D_["Xall"][:200], atol=1e-3), "rekonstrukcija pripreme se ne poklapa sa SYN"
    Mte = sub_M(D_["M"], np.arange(nc))
    m_ae = ae_train(D_["Xtr"], seed=0)
    Xc_tr, fsc = concat_scaler(D_); m_cc = ae_train(Xc_tr, seed=0)
    s0 = {"Autoencoder": ae_apply(m_ae, X0), "AE nad konkatenacijom": ae_apply(m_cc, fsc(concat_raw(X0, Mte)))}
    for mode in (["C", "A"] if gname.startswith("konk") else ["A"]):
        for f in SEV_FACTORS:
            for sd in SEV_SEEDS:
                pos, sub = inject_mult(te_df, mode, f, np.random.default_rng(1000 + sd), SEV_N)
                Xm = pre.transform(sub)[:, sel]
                keep = np.ones(nc, bool); keep[pos] = False
                y = np.r_[np.zeros(keep.sum()), np.ones(len(pos))]
                sm_ = {"Autoencoder": ae_apply(m_ae, Xm),
                       "AE nad konkatenacijom": ae_apply(m_cc, fsc(concat_raw(Xm, sub_M(Mte, pos))))}
                for nm in s0:
                    SEV.append({"grupa": gname, "anomalija": mode, "faktor": f, "seed": sd, "model": nm,
                                "AUROC": roc_auc_score(y, np.r_[s0[nm][keep], sm_[nm]])})
SEVD = pd.DataFrame(SEV)
SEVD.to_csv(OUT_DIR / "severity_v1.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "severity_v1.csv")
agg = SEVD.groupby(["grupa", "anomalija", "model", "faktor"]).AUROC.agg(["mean", "std"]).reset_index()
panels = agg[["grupa", "anomalija"]].drop_duplicates().values.tolist()
fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), squeeze=False)
for ax, (g_, a_) in zip(axes[0], panels):
    for nm, sub_ in agg[(agg.grupa == g_) & (agg.anomalija == a_)].groupby("model"):
        ax.errorbar(sub_.faktor, sub_["mean"], yerr=sub_["std"].fillna(0), marker="o", capsize=3, label=nm)
    ax.axhline(0.5, color="grey", ls="--", lw=1); ax.set_xscale("log")
    ax.set_title(f"{g_.split(' ')[0]} | anomalija {a_}", fontsize=10); ax.set_xlabel("množilac vrijednosti"); ax.set_ylabel("AUROC")
    ax.set_ylim(0.4, 1.02); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGDIR / "3_osjetljivost.png", dpi=160); plt.close("all")
print(agg.pivot_table(index=["grupa", "anomalija", "model"], columns="faktor", values="mean").round(3).to_string())

RUN_CLEAN_FUSE = True
assert "auc_ci" in globals(), "Prvo pokreni fazu s30"

def weak_metrics(y, s):
    s = clean_nan(s); ok = ~np.isnan(y); y_, s_ = y[ok], s[ok]
    if len(np.unique(y_)) < 2: return None
    r = {"AUROC": round(roc_auc_score(y_, s_), 3), "CI95": auc_ci(y_, s_),
         "AP": round(average_precision_score(y_, s_), 3), "baza": round(float(y_.mean()), 3)}
    for k in TOPK: r[f"lift@{k}"] = round(prec_at_k(y_, s_, k) / max(float(y_.mean()), 1e-9), 2)
    return r

RES_WEAK2 = {}
if RUN_CLEAN_FUSE:
    g0 = list(GROUPS)[0]; D_ = SYN[g0]; nc = D_["n_clean"]
    ids_te = D_["ids_all"][:nc]; Mte = sub_M(D_["M"], np.arange(nc))
    unseen_te = Mte["mods"][2][:, -1] == 0
    lab = comp.drop_duplicates("procedure_id").set_index("procedure_id")
    for flag, drop in [("y_single", LEAK_OFFERS), ("y_ratio_rel", LEAK_VALUE)]:
        dset = set(drop)
        keep = [i for i, n in enumerate(D_["names"]) if _base(n) not in dset]
        print(f"\n=== {flag}: ulaz {len(keep)} od {len(D_['names'])} tabelarnih kolona "
              f"(izbačeno: {[n for n in D_['names'] if _base(n) in dset]})")
        Xtr_c, Xte_c = D_["Xtr"][:, keep], D_["Xall"][:nc][:, keep]
        y = lab[flag].reindex(ids_te).values.astype(float)
        ae_s = np.mean([ae_fit_score(Xtr_c, Xte_c, seed=sd) for sd in range(AE_SEEDS)], axis=0)
        fm = fuse_train(Xtr_c, D_["Mtr"], [1, 1, 1])
        parts = fuse_score(fm, Xte_c, Mte, [1, 1, 1]); del fm
        tab_t, text_t = tail_score(parts["tab"]), tail_score(parts["text"])
        sup_t = strat_tail(parts["sup"], unseen_te); ae_t = tail_score(ae_s)
        stack = lambda cs: np.vstack([np.nan_to_num(c, nan=-np.inf) for c in cs]).max(0)
        cand = {"Autoencoder (čisti ulaz)": ae_s,
                "TenderFuse: tabela": tab_t, "TenderFuse: tekst": text_t, "TenderFuse: dobavljač": sup_t,
                "TenderFuse: fuzija (max)": stack([tab_t, text_t, sup_t]),
                "Ansambl (AE + tekst + dobavljač): max": stack([ae_t, text_t, sup_t])}
        for nm, sc_ in cand.items():
            r = weak_metrics(y, sc_)
            if r: RES_WEAK2[f"{flag} | čisto nenadzirano | {nm}"] = r
        for k_, v_ in RES_WEAK.items():
            if k_.startswith(flag) and k_.endswith(("| T", "| TGX")):
                print("  referenca (nadzirano):", k_, v_["AUROC"])
    print("\n", pd.DataFrame(RES_WEAK2).T.to_string())
    save_json(RES_WEAK2, "weak_results_v4.json")

for g_ in GROUPS:
    D_ = SYN[g_]; nc = D_["n_clean"]; rg = np.random.default_rng(0)
    itr = rg.choice(len(D_["Xtr"]), min(20000, len(D_["Xtr"])), replace=False)
    ite = np.arange(min(20000, nc))
    def pair_dot(M, idx):
        av = M["av"][idx, 1]
        dot = (M["mods"][1][idx] * M["mods"][2][idx][:, :64]).sum(1)
        return dot[av], (M["mods"][2][idx][:, -3] == 0)[av]
    a, ua = pair_dot(D_["Mtr"], itr); b, ub = pair_dot(D_["M"], ite)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    print(f"\n{g_}: skalarni proizvod embeddinga para: train {a.mean():.3f}, test {b.mean():.3f}"
          f" | AUROC train-vs-test {roc_auc_score(y, -np.r_[a, b]):.3f}"
          f" | udio neviđenih parova: train {ua.mean():.3f}, test {ub.mean():.3f}")
print("\nAko je AUROC daleko od 0.5, ponovi fazu s13 s cross-fittingom (npr. embedding za postupak računaj iz modela "
      "treniranog bez njegovog ruba) prije nego što tvrdiš da komponenta dobavljača generalizira.")

def auroc_of(g_, a_, model):
    k = f"{g_} | {a_} | {model}"
    return RES_SYN[k]["AUROC"] if k in RES_SYN else np.nan

PAIRS = [  # (anomalije, TenderFuse, jednostavna alternativa)
    (["D_tekst"], "Komponenta tekst [tabela+tekst+graf]", "Baseline: tekst (centroid naručioca)"),
    (["E_dobavljac"], "Komponenta dobavljač (stratificirana)", "Baseline: dobavljač (brojanje parova)"),
    (None, "Ansambl (AE + tekst + dobavljač): zbir", "Jednostavni ansambl (AE + centroid teksta + brojanje parova): zbir"),
    (None, "Ansambl (AE + tekst + dobavljač): zbir", "Baseline: AE nad konkatenacijom"),
    (None, "Ansambl (AE + tekst + dobavljač): zbir", f"Autoencoder ({AE_SEEDS} seed)"),
]
rows = []
for g_ in GROUPS:
    for sets_, tf_, bl_ in PAIRS:
        for a_ in (sets_ or list(SYN[g_]["sets"])):
            x, y_ = auroc_of(g_, a_, tf_), auroc_of(g_, a_, bl_)
            rows.append({"grupa": g_, "anomalija": a_, "TenderFuse": tf_, "alternativa": bl_,
                         "AUROC TF": x, "AUROC alt.": y_, "razlika": round(x - y_, 3)})
CMP = pd.DataFrame(rows)
CMP.to_csv(OUT_DIR / "usporedba_baselineova_v1.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "usporedba_baselineova_v1.csv")
print(CMP.round(3).to_string())
sg_ = CMP.groupby(["TenderFuse", "alternativa"])["razlika"].agg(["mean", "min", "max"]).round(3)
print("\nProsječna razlika (pozitivno = TenderFuse bolji):\n", sg_.to_string())
print("\nPravilo tumačenja: ako je razlika oko nule ili negativna na D/E, jednostavan baseline objašnjava rezultat i "
      "u izvještaju treba tvrditi samo ono što ostane iznad njega.")

g0 = list(GROUPS)[0]; D0 = SYN[g0]; nc = D0["n_clean"]; FS = FUSE_SCORES[(g0, "tabela+tekst+graf")]
info = df.drop_duplicates("procedure_id").set_index("procedure_id").reindex(D0["ids_all"][:nc])
B = pd.DataFrame({"procedure_id": D0["ids_all"][:nc], "Type": info.Type.values, "Status": info.Status.values,
                  "ContractingAuthorityId": info.ContractingAuthorityId.values,
                  "total_award_value": info.total_award_value.values,
                  "total_estimated_value": info.total_estimated_value.values,
                  "max_received_offers": info.max_received_offers.values,
                  "s_tabela": FS["zs"]["tab"][:nc], "s_tekst": FS["zs"]["text"][:nc], "s_dobavljač": FS["zs"]["sup"][:nc]})
B = B.merge(P_, on="procedure_id", how="left").merge(A_, on="ContractingAuthorityId", how="left")
B["ratio"] = B.total_award_value / B.total_estimated_value
B = B[(B.Status == "Completed") & (B.total_award_value > 0)].copy()
B["naziv_n"] = B.naziv.fillna("").str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
parts_ = []
for col, lab_ in [("s_tabela", "tabela"), ("s_tekst", "tekst"), ("s_dobavljač", "dobavljač")]:
    t = diverse(B.dropna(subset=[col]), col, n=30); parts_.append(t.assign(komponenta=lab_))
REV = pd.concat(parts_)
cols_ = ["komponenta", "procedure_id", "Type", "naručilac", "naziv", "total_award_value", "total_estimated_value",
         "ratio", "max_received_offers", "s_tabela", "s_tekst", "s_dobavljač"]
out = OUT_DIR / "pregled_po_komponentama_v1.csv"
REV[cols_].assign(ocjena_0_2="", napomena="").to_csv(out, index=False, encoding="utf-8-sig"); persist(out)
print(REV.groupby("komponenta").agg(n=("procedure_id", "size"), medijan_vrijednost=("total_award_value", "median"),
                                    udio_jedne_ponude=("max_received_offers", lambda x: (x.dropna() == 1).mean())).round(3))
if "APP" in globals():
    APP["unapredjenja"] = {"usporedba": json.loads(CMP.to_json(orient="records", force_ascii=False)),
                           "weak_clean": RES_WEAK2}
    save_json(APP, "app_data.json")
