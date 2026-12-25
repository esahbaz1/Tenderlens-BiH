"""TenderFuse s djelatnošću dobavljača."""
assert "ACT" in globals() and DEV == "cuda", "Prvo pokreni fazu s60; treba GPU"

def graph_mods2(ids, mode, s_over=None, act=False):
    """mode: train (historija samo train, bez samog postupka), val (train+val, bez samog postupka), test (train+val)."""
    r = E1.reindex(ids); has = r.a.notna().values
    a = np.where(has, r.a.values, 0).astype(int)
    s = np.where(has, r.s.values, 0).astype(int) if s_over is None else np.asarray(s_over).astype(int)
    P_, A_ = (pc_tr, ac_tr) if mode == "train" else (pc, ac_h)
    cnt = np.array([P_.get((x, y), 0) for x, y in zip(a, s)], dtype="float64")
    ac = np.array([A_.get(x, 0) for x in a], dtype="float64")
    if mode in ("train", "val"):
        cnt = np.maximum(cnt - 1, 0); ac = np.maximum(ac - 1, 0)
    st = np.c_[np.log1p(cnt), cnt / (ac + 1), np.log1p(sdeg[s])].astype("float32")
    GS = np.c_[Zg[s], st, ACT[s]] if act else np.c_[Zg[s], st]
    return Zg[a].astype("float32"), GS.astype("float32"), has

def build_modal2(ids, mode, act=False, s_over=None, t_over=None):
    ni = name_idx_of(ids) if t_over is None else t_over
    GA, GS, has = graph_mods2(ids, mode, s_over, act)
    return {"mods": [Z[ni].astype("float32"), GA, GS], "av": np.c_[np.ones(len(ids), bool), has, has]}

class TenderFuseAct(TenderFuse):
    DIMS = (32, 64, 67 + K)                                     # tekst, naručilac, dobavljač (+3 statistike para + djelatnost)

@torch.no_grad()
def fuse_eval_loss(model, X, M, allow, bs=512, max_n=20000, seed=123):
    """Prosječan gubitak (rekonstrukcija, moduliteti) s fiksnim maskama, da su skupovi uporedivi."""
    model.eval(); n = min(len(X), max_n); allow = np.asarray(allow, dtype=bool)
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    Xt = torch.tensor(X[:n]); mods = [torch.tensor(a[:n]) for a in M["mods"]]; av = torch.tensor(M["av"][:n] & allow[None, :])
    rec = mod = 0.0; nb = 0
    for i in range(0, n, bs):
        x = Xt[i:i + bs].to(DEV); mb = [a[i:i + bs].to(DEV) for a in mods]; avb = av[i:i + bs].to(DEV)
        fm = torch.rand(x.shape, device=DEV, generator=g) < 0.25
        mm = torch.zeros(len(x), 3, dtype=torch.bool, device=DEV)
        mm[:, 0] = torch.rand(len(x), device=DEV, generator=g) < 0.5
        mm[:, 2] = torch.rand(len(x), device=DEV, generator=g) < 0.5
        _, a_, b_ = fuse_loss(model, x, mb, avb, fm, mm); rec += a_; mod += b_; nb += 1
    return rec / nb, mod / nb

def fuse_train2(Xtr, Mtr, allow, model_cls=TenderFuse, epochs=None, val=None, bs=512, mr=0.25, seed=0):
    """Kao fuse_train, uz izbor klase modela i bilježenje gubitka po epohi (trening i validacija, oba u eval modu)."""
    epochs = epochs or FUSE_EPOCHS; torch.manual_seed(seed); allow = np.asarray(allow, dtype=bool)
    model = model_cls(Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr); mods = [torch.tensor(a) for a in Mtr["mods"]]; av = torch.tensor(Mtr["av"] & allow[None, :])
    hist = {"train_rec": [], "train_mod": [], "val_rec": [], "val_mod": []}
    for ep in range(epochs):
        model.train(); p = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            ix = p[i:i + bs]; x = Xt[ix].to(DEV); mb = [a[ix].to(DEV) for a in mods]; avb = av[ix].to(DEV)
            fm = torch.rand(x.shape, device=DEV) < mr
            mm = torch.zeros(len(ix), 3, dtype=torch.bool, device=DEV)
            mm[:, 0] = torch.rand(len(ix), device=DEV) < 0.5
            mm[:, 2] = torch.rand(len(ix), device=DEV) < 0.5
            loss, _, _ = fuse_loss(model, x, mb, avb, fm, mm)
            opt.zero_grad(); loss.backward(); opt.step()
        tr = fuse_eval_loss(model, Xtr, Mtr, allow)
        hist["train_rec"].append(tr[0]); hist["train_mod"].append(tr[1])
        if val is not None:
            va = fuse_eval_loss(model, val[0], val[1], allow); hist["val_rec"].append(va[0]); hist["val_mod"].append(va[1])
        print(f"  ep {ep + 1}/{epochs} | train rek {tr[0]:.4f} mod {tr[1]:.4f}" + (f" | val rek {va[0]:.4f} mod {va[1]:.4f}" if val is not None else ""), flush=True)
    return model.eval(), hist

def build_val(gname):
    """Validacijski redovi iste grupe, pripremljeni istim Prep-om kao trening (isti uzorak treninga, random_state=0)."""
    g = df[df.Type.isin(GROUPS[gname])]
    tr = g[g.split == "train"]; tr = tr.sample(min(N_TRAIN, len(tr)), random_state=0)
    pre = Prep(FEATS).fit(tr); sel = dedupe_idx(pre.keep)
    va = g[g.split == "val"]; va = va.sample(min(N_TEST, len(va)), random_state=0)
    return {"Xva": pre.transform(va)[:, sel], "ids": va.procedure_id.values}

FUSE_ACT, HIST, VAL = {}, {}, {}
for gi, gname in enumerate(GROUPS):
    D_ = SYN[gname]; VAL[gname] = build_val(gname)
    Mtr_a = build_modal2(D_["ids_tr"], "train", act=True); Mva_a = build_modal2(VAL[gname]["ids"], "val", act=True)
    print(f"\n=== {gname} | TenderFuse + djelatnost dobavljača")
    FUSE_ACT[gname], HIST[gname] = fuse_train2(D_["Xtr"], Mtr_a, [1, 1, 1], TenderFuseAct, val=(VAL[gname]["Xva"], Mva_a))
    torch.save(FUSE_ACT[gname].state_dict(), OUT_DIR / f"tenderfuse_act_{gi}.pt"); persist(OUT_DIR / f"tenderfuse_act_{gi}.pt")
