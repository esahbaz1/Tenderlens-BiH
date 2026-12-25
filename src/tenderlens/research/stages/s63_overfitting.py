"""Provjera pretreniranja po epohama."""
import matplotlib.pyplot as plt
assert "VAL" in globals(), "Prvo pokreni fazu s61"
rows = []
for gname in GROUPS:
    D_ = SYN[gname]; nc = D_["n_clean"]; V = VAL[gname]
    Mva = build_modal2(V["ids"], "val", act=False)
    Mte = {"mods": [a[:nc] for a in D_["M"]["mods"]], "av": D_["M"]["av"][:nc]}
    fm_ = FUSE_MODELS[(gname, "tabela+tekst+graf")]
    for sk, (Xs, Ms) in {"train": (D_["Xtr"], D_["Mtr"]), "val": (V["Xva"], Mva), "test": (D_["Xall"][:nc], Mte)}.items():
        r_, m_ = fuse_eval_loss(fm_, Xs, Ms, [1, 1, 1]); rows.append({"grupa": gname, "skup": sk, "rekonstrukcija": round(r_, 4), "moduliteti": round(m_, 4)})
OVF = pd.DataFrame(rows)
for g_ in OVF.grupa.unique():
    t_ = OVF[OVF.grupa == g_].set_index("skup")[["rekonstrukcija", "moduliteti"]]
    print(f"\n{g_}: gubitak postojećeg TenderFuse-a\n", t_.to_string())
    print("   val/train rekonstrukcija = %.2f | val/train moduliteti = %.2f" % (t_.loc["val", "rekonstrukcija"] / t_.loc["train", "rekonstrukcija"], t_.loc["val", "moduliteti"] / t_.loc["train", "moduliteti"]))
    print("   (omjer blizu 1 = nema pretreniranja; znatno iznad 1 = pretreniranje)")

def ae_curve(Xtr, Xva, epochs=None, seed=0):
    epochs = epochs or AE_EPOCHS; torch.manual_seed(seed)
    m = AE(Xtr.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3); t = torch.tensor(Xtr)
    ev = lambda X: float(((m(torch.tensor(X[:20000]).to(DEV)) - torch.tensor(X[:20000]).to(DEV)) ** 2).mean())
    h = {"train": [], "val": []}
    for _ in range(epochs):
        m.train(); p = torch.randperm(len(t))
        for i in range(0, len(t), 1024):
            b = t[p[i:i + 1024]].to(DEV); loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): h["train"].append(ev(Xtr)); h["val"].append(ev(Xva))
    return h
AEH = {g: ae_curve(SYN[g]["Xtr"], VAL[g]["Xva"]) for g in GROUPS}

fig, ax = plt.subplots(2, 2, figsize=(11, 7))
for j, gname in enumerate(GROUPS):
    h = HIST[gname]; e = np.arange(1, len(h["train_rec"]) + 1)
    ax[0, j].plot(e, h["train_rec"], label="train"); ax[0, j].plot(e, h["val_rec"], label="validacija", ls="--")
    ax[0, j].set_title(f"TenderFuse + djelatnost, rekonstrukcija\n{gname}", fontsize=9); ax[0, j].set_xlabel("epoha"); ax[0, j].legend()
    ea = np.arange(1, len(AEH[gname]["train"]) + 1); ax[1, j].plot(ea, AEH[gname]["train"], label="train"); ax[1, j].plot(ea, AEH[gname]["val"], label="validacija", ls="--")
    ax[1, j].set_title(f"Autoencoder, MSE\n{gname}", fontsize=9); ax[1, j].set_xlabel("epoha"); ax[1, j].legend()
plt.tight_layout(); (OUT_DIR / "figures").mkdir(exist_ok=True)
plt.savefig(OUT_DIR / "figures" / "6_krive_ucenja.png", dpi=160); plt.close("all"); persist(OUT_DIR / "figures" / "6_krive_ucenja.png")
KRIVE = {g: {"tenderfuse": HIST[g], "autoencoder": AEH[g]} for g in GROUPS}
OVF.to_csv(OUT_DIR / "pretreniranje_v1.csv", index=False); persist(OUT_DIR / "pretreniranje_v1.csv")
