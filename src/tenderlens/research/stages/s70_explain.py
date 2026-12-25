"""Obrazloženja anomalija, interaktivna mapa i kartice nabavki."""
from pandas.util import hash_pandas_object
REPEAT_MIN = 5
REAL, THR, SIG = {}, {}, []
for gname in GROUPS:
    D_ = SYN[gname]; nc = D_["n_clean"]; ids = D_["ids_all"][:nc]
    comps, fused = real_scores(gname)
    thr = float(np.quantile(fused, FLAG_Q)); THR[SHORT[gname]] = thr; REAL[SHORT[gname]] = {"comps": comps, "fused": fused}
    sig = hash_pandas_object(pd.DataFrame(np.round(D_["Xall"][:nc], 3)), index=False).values
    size = pd.Series(sig).map(pd.Series(sig).value_counts()).values
    fl = fused >= thr
    srcs = np.array(["tabela", "tekst", "dobavljač"])[np.argmax(np.vstack([np.nan_to_num(comps[k], nan=-1e9) for k in ("tab", "text", "sup")]), 0)]
    SIG.append(pd.DataFrame({"grupa": SHORT[gname], "procedure_id": ids[fl], "istih_profila": size[fl]}))
    tab_fl = fl & (srcs == "tabela")
    print(f"\n{gname}: pregledano {nc}, očekivano ~{int(round(nc * (1 - FLAG_Q)))}, označeno {int(fl.sum())}, "
          f"s ocjenom TAČNO jednakom pragu: {int((fused == thr).sum())}")
    print(f"   označeno zbog tabele: {int(tab_fl.sum())}; od toga s profilom koji se ponavlja >= {REPEAT_MIN} puta: {int((tab_fl & (size >= REPEAT_MIN)).sum())}; "
          f"različitih profila među njima: {len(np.unique(sig[tab_fl]))}")
    top_sz = pd.Series(size[tab_fl]).value_counts().head(5)
    print("   najčešće veličine ponavljajućeg profila (veličina: broj redova):", {int(k): int(v) for k, v in top_sz.items()})
SIG = pd.concat(SIG, ignore_index=True).drop_duplicates(["grupa", "procedure_id"])

PEER_FEATS = {"total_award_value": "vrijednost nagrade", "total_estimated_value": "procijenjena vrijednost",
              "ratio": "nagrada / procjena", "max_received_offers": "broj ponuda", "lot_count": "broj lotova"}
base_ = df.drop_duplicates("procedure_id").set_index("procedure_id")
keys = [c for c in ("Type", "ref_year") if c in base_.columns]
PEER_FEATS = {k: v for k, v in PEER_FEATS.items() if k == "ratio" or k in base_.columns}
pop = base_[keys + [k for k in PEER_FEATS if k != "ratio"]].copy()
for c in ("total_award_value", "total_estimated_value"):
    if c in pop: pop.loc[pop[c] <= 0, c] = np.nan
pop["ratio"] = pop.total_award_value / pop.total_estimated_value
pop = pop.replace([np.inf, -np.inf], np.nan)
gb = pop.groupby(keys, observed=True)
for f_ in PEER_FEATS:
    pop[f_ + "_pct"] = gb[f_].rank(pct=True); pop[f_ + "_med"] = gb[f_].transform("median")
PCOLS = [f_ + sfx for f_ in PEER_FEATS for sfx in ("_pct", "_med")]

SVE2 = (SVE.merge(pop[PCOLS].reset_index(), on="procedure_id", how="left")
           .merge(SIG, on=["grupa", "procedure_id"], how="left"))
SVE2["istih_profila"] = SVE2["istih_profila"].fillna(1).astype(int)
SVE2["tip"] = np.where((SVE2.glavni_izvor == "tabela") & (SVE2.istih_profila >= REPEAT_MIN), "ponavljajući obrazac", "pojedinačno odstupanje")

def _pctxt(p): return f"gornjih {max(1, round((1 - p) * 100))}%" if p >= .5 else f"donjih {max(1, round(p * 100))}%"
def _extreme(p, lim=.97): return pd.notna(p) and (p >= lim or p <= 1 - lim)

def razlozi(r):
    out = []
    v, m = r["total_award_value"], r["total_award_value_med"]
    if _extreme(r["total_award_value_pct"]) and pd.notna(v) and pd.notna(m) and m > 0:
        out.append(f"nagrada {v:,.0f} KM je {max(v / m, m / v):.1f}× {'veća' if v > m else 'manja'} od medijana sličnih ({m:,.0f} KM)")
    e, me = r["total_estimated_value"], r["total_estimated_value_med"]
    if _extreme(r["total_estimated_value_pct"]) and pd.notna(e) and pd.notna(me) and me > 0:
        out.append(f"procijenjena vrijednost {e:,.0f} KM je {max(e / me, me / e):.1f}× {'veća' if e > me else 'manja'} od medijana sličnih")
    q, mq = r["ratio"], r["ratio_med"]
    if _extreme(r["ratio_pct"]) and pd.notna(q):
        out.append(f"odnos nagrada/procjena {q:.2f} (medijan sličnih {mq:.2f}, {_pctxt(r['ratio_pct'])})")
    o, mo = r["max_received_offers"], r["max_received_offers_med"]
    if pd.notna(o) and pd.notna(mo) and mo > 0 and ((o == 1 and mo >= 2) or o >= 3 * mo):
        out.append(("samo jedna ponuda" if o == 1 else f"{int(o)} ponuda") + f" (medijan sličnih postupaka: {mo:.0f})")
    lc = r["lot_count_pct"] if "lot_count_pct" in r.index else np.nan
    if pd.notna(lc) and lc >= .995: out.append("neobično mnogo lotova")
    if r["glavni_izvor"] == "dobavljač":
        n = r["raniji_ugovori_para"]; k = r["dobavljač_kod_N_naručilaca"]
        out.append("dobavljač ranije nije radio za ovog naručioca" + (f" (radi s {k} naručilaca)" if k > 0 else " i nema historiju kod drugih naručilaca") if n == 0
                   else f"par naručilac–dobavljač ima {n} ranijih ugovora, ali je ocjena dobavljača ipak visoka")
    if r["glavni_izvor"] == "tekst":
        out.append(f"naziv postupka neuobičajen u odnosu na ono što ovaj naručilac i dobavljač inače nabavljaju (ocjena teksta {r['s_tekst']:.2f})")
    if r["tip"] == "ponavljajući obrazac":
        out.append(f"isti tabelarni profil ponavlja se u {int(r['istih_profila'])} postupaka (vjerovatno šablonski unos)")
    if r["glavni_izvor"] == "tabela":
        out.append(f"autoencoder najteže rekonstruiše: {r['top_feature_greske']}")
    return "; ".join(out) if out else "nema jedne veličine koja jasno odskače, ocjena potiče od kombinacije više kolona"

SVE2["razlog_odskakanja"] = SVE2.apply(razlozi, axis=1)
SVE2["odskace_u"] = SVE2.apply(lambda r: ", ".join(PEER_FEATS[f_] for f_ in PEER_FEATS if _extreme(r[f_ + "_pct"])), axis=1)
print(SVE2.groupby(["grupa", "tip"]).size().unstack(fill_value=0))
print("\nUdio označenih s barem jednom veličinom koja jasno odskače:", round((SVE2.odskace_u != "").mean(), 3))
print(SVE2.groupby("glavni_izvor").apply(lambda d: round((d.odskace_u != "").mean(), 3)).rename("udio s odskakanjem po izvoru").to_string())
pd.set_option("display.max_colwidth", 160)
print(SVE2[SVE2.tip == "pojedinačno odstupanje"].sort_values("ocjena", ascending=False)
      [["grupa", "naziv", "glavni_izvor", "ocjena", "razlog_odskakanja"]].head(8).to_string())

import html, plotly.graph_objects as go
COLS_ = {0: "#2e9d57", 1: "#e08a1e", 2: "#2956c9"}; LAB_ = ["tabela", "tekst", "dobavljač"]
info = SVE2.drop_duplicates("procedure_id").set_index("procedure_id")
def km(v): return f"{v:,.0f} KM" if pd.notna(v) and v > 0 else "nije poznata"
def _hover(r):
    return (f"<b>{html.escape(str(r['naziv'])[:90])}</b><br>{html.escape(str(r['naručilac'])[:60])}"
            f"<br>nagrada {km(r['total_award_value'])} | procjena {km(r['total_estimated_value'])}"
            f"<br>ponuda: {r['max_received_offers']} | ocjena {r['ocjena']:.2f} ({r['glavni_izvor']}, {r['tip']})"
            f"<br>{html.escape(str(r['razlog_odskakanja'])[:240])}")
fig = go.Figure(); meta = []
for gk, M_ in MAPA.items():
    x, y, sc_, fl, srcs, ids = (np.array(M_[k]) for k in ("x", "y", "s", "fl", "src", "id"))
    m0 = fl == 0
    fig.add_trace(go.Scattergl(x=x[m0], y=y[m0], mode="markers", marker=dict(size=4, color="#b8bfcc", opacity=.5),
                               name="obični postupci", hoverinfo="skip", legendgroup=gk)); meta.append(gk)
    for k in range(3):
        m = (fl == 1) & (srcs == k); sub = info.reindex(ids[m])
        fig.add_trace(go.Scattergl(x=x[m], y=y[m], mode="markers", name=f"označeno: {LAB_[k]}", legendgroup=gk,
                                   marker=dict(size=np.clip((sc_[m] - 2) * 4 + 5, 5, 16), color=COLS_[k], line=dict(width=.5, color="white")),
                                   text=[_hover(r) for _, r in sub.iterrows()], hoverinfo="text")); meta.append(gk)
groups_ = list(MAPA.keys())
for i, t in enumerate(fig.data): t.visible = (meta[i] == groups_[0])
fig.update_layout(title=f"2D mapa nabavki (TenderFuse + UMAP): {groups_[0]}", template="plotly_white", height=720,
                  xaxis=dict(visible=False), yaxis=dict(visible=False), legend=dict(itemsizing="constant"),
                  updatemenus=[dict(type="dropdown", x=0.01, y=1.12, buttons=[
                      dict(label=g_, method="update", args=[{"visible": [m_ == g_ for m_ in meta]}, {"title": f"2D mapa nabavki (TenderFuse + UMAP): {g_}"}])
                      for g_ in groups_])])
fig.write_html(OUT_DIR / "mapa_nabavki.html", include_plotlyjs="cdn"); persist(OUT_DIR / "mapa_nabavki.html")

import textwrap, matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
FIGD = OUT_DIR / "figures"; FIGD.mkdir(exist_ok=True)

fig, ax = plt.subplots(1, len(REAL), figsize=(5.5 * len(REAL), 3.6), squeeze=False)
for a_, (gk, R_) in zip(ax[0], REAL.items()):
    f = R_["fused"]; f = f[np.isfinite(f)]
    a_.hist(f, bins=80, color="#b8bfcc"); a_.set_yscale("log"); a_.axvline(THR[gk], color="crimson", ls="--", label=f"prag (gornji {int(round((1 - FLAG_Q) * 100))}%) = {THR[gk]:.2f}")
    a_.set_title(f"Ocjena odstupanja: {gk}", fontsize=10); a_.set_xlabel("ocjena (veće = neobičnije)"); a_.set_ylabel("broj postupaka (log)"); a_.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGD / "8_raspodjela_ocjene.png", dpi=160); plt.close("all"); persist(FIGD / "8_raspodjela_ocjene.png")

def km(v): return f"{v:,.0f} KM" if pd.notna(v) and v > 0 else "nije poznata"
def tender_card(r):
    fig = plt.figure(figsize=(16, 5.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.9, 1.1, .7], wspace=.55)
    a0, a1, a2 = (fig.add_subplot(gs[0, i]) for i in range(3)); a0.axis("off")
    L = [f"{r['grupa']} | {r['Type']} | ID {r['procedure_id']}", ""] + textwrap.wrap(str(r["naziv"])[:220], 58) + [""]
    L += [f"Naručilac: {str(r['naručilac'])[:58]}", f"Nagrada: {km(r['total_award_value'])} | procjena: {km(r['total_estimated_value'])}",
          f"Ponuda: {r['max_received_offers']} | raniji ugovori para: {r['raniji_ugovori_para']}", f"Tip: {r['tip']} | glavni izvor: {r['glavni_izvor']}", "", "Zašto odskače:"]
    for part in str(r["razlog_odskakanja"]).split("; "): L += textwrap.wrap("• " + part, 58, subsequent_indent="  ")
    a0.text(0, 1, "\n".join(L), va="top", fontsize=8.3)
    fs = [f for f in PEER_FEATS if pd.notna(r[f + "_pct"])]
    v = [r[f + "_pct"] * 100 for f in fs]
    a1.barh(range(len(fs)), v, color=["#c0392b" if (p <= 3 or p >= 97) else "#9aa3b2" for p in v])
    a1.axvspan(0, 3, color="#c0392b", alpha=.12); a1.axvspan(97, 100, color="#c0392b", alpha=.12); a1.axvline(50, color="k", ls="--", lw=.8)
    a1.set_yticks(range(len(fs))); a1.set_yticklabels([PEER_FEATS[f] for f in fs], fontsize=8); a1.invert_yaxis(); a1.set_xlim(0, 100)
    a1.set_title("Percentil među sličnim postupcima\n(isti tip i godina; crta = medijan)", fontsize=8.5); a1.set_xlabel("percentil")
    sv = [np.nan_to_num(r["s_" + k], nan=0) for k in ("tabela", "tekst", "dobavljač")]
    a2.bar(["tabela", "tekst", "dobavlj."], sv, color=["#2e9d57", "#e08a1e", "#2956c9"]); a2.axhline(THR[r["grupa"]], color="crimson", ls="--", lw=1)
    a2.set_title("Ocjena po komponenti\n(crvena crta = prag)", fontsize=8.5); a2.tick_params(axis="x", labelsize=8)
    return fig

pick = (SVE2[SVE2.tip == "pojedinačno odstupanje"].sort_values("ocjena", ascending=False)
        .drop_duplicates(["grupa", "glavni_izvor", "naručilac"]).groupby(["grupa", "glavni_izvor"]).head(2))
if len(pick) == 0:
    print("Nema pojedinačnih odstupanja za kartice (sve označeno su ponavljajući obrasci).")
else:
    with PdfPages(FIGD / "8_kartice_anomalija.pdf") as pdf:
        for _, r in pick.iterrows():
            f_ = tender_card(r); pdf.savefig(f_, bbox_inches="tight"); plt.close(f_)
    persist(FIGD / "8_kartice_anomalija.pdf")
    print(f"Kartica u PDF-u: {len(pick)} (po 2 za svaku kombinaciju grupa × izvor)")
    f_ = tender_card(pick.iloc[0]); plt.close("all")                                    # prikaz jedne primjer-kartice u notebooku

cols2 = ["grupa", "procedure_id", "Type", "Status", "naručilac", "naziv", "total_award_value", "total_estimated_value", "ratio", "max_received_offers",
         "ocjena", "s_tabela", "s_tekst", "s_dobavljač", "glavni_izvor", "tip", "istih_profila", "odskace_u", "razlog_odskakanja",
         "raniji_ugovori_para", "dobavljač_kod_N_naručilaca", "dobavljač_id", "top_feature_greske"]
out = OUT_DIR / "sve_anomalije_v2.csv"
SVE2[cols2].sort_values(["grupa", "ocjena"], ascending=[True, False]).to_csv(out, index=False, encoding="utf-8-sig"); persist(out)
print(f"Zapisano {len(SVE2)} označenih nabavki -> {out.name}")

assert "APP" in globals(), "Prvo pokreni faze s41 i s64"
jsafe = lambda d: json.loads(d.to_json(orient="records", force_ascii=False))
APP["sve_anomalije"] = {"n": int(len(SVE2)), "prag": f"gornji {int(round((1 - FLAG_Q) * 100))}% po grupi (tačan prag po grupi: {({k: round(v, 2) for k, v in THR.items()})})",
                        "po_izvoru": SVE2.glavni_izvor.value_counts().to_dict(), "po_tipu": SVE2.tip.value_counts().to_dict()}
APP["kartice"] = jsafe(SVE2[SVE2.tip == "pojedinačno odstupanje"].sort_values("ocjena", ascending=False)
                       .groupby(["grupa", "glavni_izvor"]).head(40)
                       [["grupa", "procedure_id", "Type", "naručilac", "naziv", "total_award_value", "total_estimated_value", "ratio", "max_received_offers",
                         "ocjena", "glavni_izvor", "razlog_odskakanja", "odskace_u"] + [f + "_pct" for f in PEER_FEATS]])
save_json(APP, "app_data.json")

for g_ in GROUPS:
    h = HIST[g_]; gap = np.array(h["val_rec"]) - np.array(h["train_rec"])
    print(f"{g_}: razmak val-train po epohama: prva {gap[0]:+.4f}, sredina {gap[len(gap) // 2]:+.4f}, zadnja {gap[-1]:+.4f}; "
          f"val gubitak min u epohi {int(np.argmin(h['val_rec'])) + 1} od {len(gap)}")
    print("   ->", "razmak raste: pretreniranje" if gap[-1] > 1.5 * max(gap[0], 1e-9) and gap[0] > 0 else "razmak ne raste: pomak distribucije / drugačiji periodi, ne pretreniranje")
if "ref_year" in df.columns:
    for gname in GROUPS:
        D_ = SYN[gname]; nc = D_["n_clean"]
        yr = df.drop_duplicates("procedure_id").set_index("procedure_id").ref_year.reindex(D_["ids_all"][:nc]).values
        ae = SCORES[(gname, f"Autoencoder ({AE_SEEDS} seed)")][:nc]
        t_ = pd.Series(ae).groupby(yr).agg(["median", "count"]).round(4)
        print(f"\nMedijan AE greške po godini (test uzorak), {gname}:\n", t_.to_string())
