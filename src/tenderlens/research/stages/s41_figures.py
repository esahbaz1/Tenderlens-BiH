"""Grafikoni, zbirna tabela rezultata i izvoz za aplikaciju."""
import matplotlib.pyplot as plt
FIG = OUT_DIR / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

def split_key(df_):
    t = df_.index.to_series().str.split(r" \| ", expand=True)
    out = df_.copy(); out["grupa"], out["anomalija"], out["model"] = t[0].values, t[1].values, t[2].values
    return out
RS = split_key(pd.DataFrame(RES_SYN).T)

for g_ in RS.grupa.unique():
    sub = RS[RS.grupa == g_].pivot(index="model", columns="anomalija", values="AUROC")
    order = [m_ for m_ in ["IsolationForest", "ECOD", f"Autoencoder ({AE_SEEDS} seed)", "FT-Transformer", "FT-Transformer+tekst",
                           "Fuzija (tabela)", "Fuzija (tabela+tekst+graf)",
                           "Ansambl (AE + tekst + dobavljač): max"] if m_ in sub.index]
    sub = sub.loc[order]
    ax = sub.plot.bar(figsize=(11, 4.8), width=0.8); ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_ylabel("AUROC"); ax.set_title(f"Sintetičke anomalije: {g_}"); ax.set_ylim(0.3, 1.02)
    plt.xticks(rotation=25, ha="right"); plt.legend(title="anomalija", ncol=5, fontsize=8); plt.tight_layout()
    fn = FIG / f"1_modeli_{'konk' if g_.startswith('konk') else 'da'}.png"; plt.savefig(fn, dpi=160); plt.close("all")

abl = RS[RS.model.str.startswith("Fuzija (")]
if len(abl):
    fig, axes = plt.subplots(1, abl.grupa.nunique(), figsize=(12, 4.2), squeeze=False)
    for ax, g_ in zip(axes[0], abl.grupa.unique()):
        t = abl[abl.grupa == g_].pivot(index="model", columns="anomalija", values="AUROC")
        t.index = [i.replace("Fuzija (", "").rstrip(")") for i in t.index]
        t.plot.bar(ax=ax, width=0.8); ax.axhline(0.5, color="grey", ls="--", lw=1)
        ax.set_title(g_, fontsize=10); ax.set_ylabel("AUROC"); ax.set_ylim(0.3, 1.02); ax.legend(fontsize=7, ncol=2)
        ax.tick_params(axis="x", rotation=20)
    plt.suptitle("Ablacija: koji modaliteti pomažu"); plt.tight_layout(); plt.savefig(FIG / "2_ablacija.png", dpi=160); plt.close("all")

if "FUSE_SCORES" in globals():
    g0 = list(GROUPS)[0]; D0 = SYN[g0]; f = FUSE_SCORES[(g0, "tabela+tekst+graf")]["fused"]
    f = np.nan_to_num(f, nan=0.0); off = D0["n_clean"]
    plt.figure(figsize=(9, 4.2)); bins = np.linspace(0, f.max() + 0.01, 50)
    plt.hist(f[:off], bins=bins, density=True, histtype="step", lw=2, color="k", label="normalni (test)")
    for name, n in D0["sets"].items():
        plt.hist(f[off:off + n], bins=bins, density=True, histtype="step", lw=1.2, label=name); off += n
    plt.yscale("log"); plt.xlabel("fuzirana ocjena = -log10(1 - rang), najveća po komponentama"); plt.ylabel("gustoća (log)")
    plt.title("Raspodjela anomalijske ocjene"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(FIG / "3_raspodjela.png", dpi=160); plt.close("all")

if "TOPFUSE" in globals() and len(TOPFUSE):
    t = TOPFUSE.head(15).iloc[::-1]
    lab = (t.naziv.fillna("").str.slice(0, 38) + " | " + t["naručilac"].fillna("").str.slice(0, 18)).values
    y = np.arange(len(t)); w = 0.27
    plt.figure(figsize=(10, 6.2))
    for j, (c, nm) in enumerate([("s_tabela", "tabela"), ("s_tekst", "tekst"), ("s_dobavljač", "dobavljač")]):
        plt.barh(y + (j - 1) * w, np.nan_to_num(t[c].values, nan=0), height=w, label=nm)
    plt.yticks(y, lab, fontsize=7); plt.xlabel("ocjena po modalitetu (-log10 repa)"); plt.legend()
    plt.title("Ko pokreće ocjenu: top 15 stvarnih postupaka"); plt.tight_layout()
    plt.savefig(FIG / "4_doprinos_modaliteta.png", dpi=160); plt.close("all")

if "RES_WEAK" in globals():
    rows = [(k.split(" | ")[2], v["AUROC"], v["CI95"]) for k, v in RES_WEAK.items() if k.startswith("y_single | nadzirano")]
    if rows:
        n_, a_, c_ = zip(*rows); a_ = np.array(a_); lo = a_ - np.array([x[0] for x in c_]); hi = np.array([x[1] for x in c_]) - a_
        plt.figure(figsize=(6.5, 4)); plt.bar(n_, a_, yerr=[lo, hi], capsize=4, color="#4C78A8")
        plt.axhline(0.5, color="grey", ls="--", lw=1); plt.ylim(0.4, 0.85); plt.ylabel("AUROC (95% CI)")
        plt.title("Predikcija jedne ponude: T=tabela, G=graf, X=tekst"); plt.tight_layout()
        plt.savefig(FIG / "5_slabe_oznake.png", dpi=160); plt.close("all")
for p_ in FIG.glob("*.png"): persist(p_)
print("Grafikoni sačuvani u", FIG)

rows = []
for f in ["sint_results_v2.json", "graph_results_v2.json", "weak_results_v3.json"]:
    p = OUT_DIR / f
    if p.exists():
        for k, v in json.load(open(p, encoding="utf-8")).items():
            rows.append({"fajl": f, "eksperiment": k, **v})
allres = pd.DataFrame(rows)
allres.to_csv(OUT_DIR / "svi_rezultati_v2.csv", index=False, encoding="utf-8-sig")
persist(OUT_DIR / "svi_rezultati_v2.csv")
print(allres.shape, "| fajlovi:", allres.fajl.unique().tolist())
print(allres.to_string(max_colwidth=70))

for p in OUT_DIR.iterdir():
    if p.is_file(): persist(p)
print("\nSve kopirano u", DRIVE_OUT)

assert "R_" in globals() and "FUSE_SCORES" in globals(), "Prvo pokreni fazu s40"
names_sup = {}
try:
    for pref, f in (("r", "suppliers_clean.parquet"), ("u", "unregisteredsuppliers_clean.parquet")):
        t_ = pd.read_parquet(DATA_DIR / f)
        c_ = [c for c in t_.columns if c.lower() in ("name", "fullname", "companyname")]
        if c_ and "Id" in t_.columns:
            names_sup.update({pref + str(i): n for i, n in zip(t_["Id"], t_[c_[0]])})
except Exception as e:
    print("Nazivi dobavljača preskočeni:", repr(e)[:100])

T_ = diverse(R_, "fuzija_s", n=300, per_name=2, per_auth=3).copy()
T_["dobavljač_naziv"] = T_["dobavljač_id"].map(names_sup).fillna("")
cols_ = ["procedure_id", "Type", "naručilac", "naziv", "total_award_value", "total_estimated_value", "ratio",
         "max_received_offers", "fuzija_s", "s_tabela", "s_tekst", "s_dobavljač", "glavni_izvor",
         "raniji_ugovori_para", "dobavljač_kod_N_naručilaca", "dobavljač_id", "dobavljač_naziv", "top_feature_greske"]
g0 = list(GROUPS)[0]; FS_ = FUSE_SCORES[(g0, "tabela+tekst+graf")]; nc_ = SYN[g0]["n_clean"]
fused_clean = np.nan_to_num(fused_real if "fused_real" in globals() else FS_["fused"][:nc_], nan=0.0)
hist_, edges_ = np.histogram(fused_clean, bins=30)
APP = {"meta": {"izvor": "izvezeno iz notebooka (ansambl, stratificirani dobavljači)", "generisano": str(pd.Timestamp.today().date()),
                "n_postupaka": int(len(S)), "n_train": int((S.split == "train").sum()), "n_val": int((S.split == "val").sum()),
                "n_test": int((S.split == "test").sum()), "n_dobavljaca": int(E.sup.nunique()),
                "n_naruciilaca": int(E.auth.nunique()), "n_rubova": int(len(E))},
       "synthetic": RES_SYN, "graph": RES_GRAPH, "weak": RES_WEAK,
       "seeds": SEED_SUMMARY if "SEED_SUMMARY" in globals() else None,
       "hist": {"counts": hist_.tolist(), "edges": [round(float(x), 3) for x in edges_]},
       "top": json.loads(T_[cols_].to_json(orient="records", force_ascii=False))}
save_json(APP, "app_data.json")
print("Redova u top listi:", len(T_), "| izvori:", T_.glavni_izvor.value_counts().to_dict())
print("Otvori TenderLens_app.html u pregledniku i pritisni 'Učitaj podatke' > app_data.json")
