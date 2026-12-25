"""Treniranje i ocjenjivanje TenderFuse modela."""
import torch.nn.functional as F
from tenderlens.research.models import TAU, TenderFuse, fuse_loss

def fuse_train(Xtr, Mtr, allow, epochs=None, bs=512, mr=0.25, seed=0):
    epochs = epochs or FUSE_EPOCHS
    torch.manual_seed(seed)
    allow = np.asarray(allow, dtype=bool)
    model = TenderFuse(Xtr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr); mods = [torch.tensor(a) for a in Mtr["mods"]]
    av = torch.tensor(Mtr["av"] & allow[None, :])
    for ep in range(epochs):
        model.train(); p = torch.randperm(len(Xt)); tot = rec_ = mod_ = 0.0; nb = 0
        for i in range(0, len(Xt), bs):
            ix = p[i:i + bs]; x = Xt[ix].to(DEV); mb = [a[ix].to(DEV) for a in mods]; avb = av[ix].to(DEV)
            fm = torch.rand(x.shape, device=DEV) < mr
            mm = torch.zeros(len(ix), 3, dtype=torch.bool, device=DEV)
            mm[:, 0] = torch.rand(len(ix), device=DEV) < 0.5
            mm[:, 2] = torch.rand(len(ix), device=DEV) < 0.5
            loss, a_, b_ = fuse_loss(model, x, mb, avb, fm, mm)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item(); rec_ += a_; mod_ += b_; nb += 1
        print(f"  ep {ep + 1}/{epochs} loss {tot / nb:.4f} (rekonstrukcija {rec_ / nb:.4f}, moduliteti {mod_ / nb:.4f})", flush=True)
    return model.eval()

def fuse_score(model, X, M, allow, ref_med=None, bs=2048):
    """Sirove ocjene po komponentama.
    tab  = prosjek po feature-ima od log(1 + greška / medijan greške tog feature-a); svaki feature se maskira
           posebno i rekonstruiše iz SVEGA ostalog (uključujući tekst i graf), pa je to uslovna ocjena.
    text = 1 - cos(predviđeni, stvarni) token teksta kad je maskiran samo tekst; sup = isto za dobavljača.
    feat = normalizirana greška po feature-u (za objašnjenje); med = medijani (ref_med za podskup redova)."""
    allow = np.asarray(allow, dtype=bool); n, nf = X.shape
    av_all = M["av"] & allow[None, :]
    ef = np.zeros((n, nf), "float32")
    out = {"text": np.full(n, np.nan, "float32"), "sup": np.full(n, np.nan, "float32")}
    with torch.no_grad():
        for i in range(0, n, bs):
            x = torch.tensor(X[i:i + bs]).to(DEV)
            mb = [torch.tensor(a[i:i + bs]).to(DEV) for a in M["mods"]]
            avb = torch.tensor(av_all[i:i + bs]).to(DEV)
            nofm = torch.zeros(x.shape, dtype=torch.bool, device=DEV)
            for j in range(nf):
                fm = torch.zeros_like(nofm); fm[:, j] = True
                rec, _, _ = model(x, fm, mb, ~avb)
                ef[i:i + bs, j] = ((rec[:, j] - x[:, j]) ** 2).cpu().numpy()
            for k, key in ((0, "text"), (2, "sup")):
                mm = ~avb; mm[:, k] = True                    # maskiraj samo modalitet k
                _, pred, tgt = model(x, nofm, mb, mm)
                sc = 1 - (pred[k] * tgt[k]).sum(-1)
                out[key][i:i + bs] = torch.where(avb[:, k], sc, torch.full_like(sc, float("nan"))).cpu().numpy()
    med = np.median(ef, axis=0) if ref_med is None else ref_med
    feat = np.log1p(ef / (med[None, :] + 1e-3))
    out.update({"tab": feat.mean(1), "feat": feat, "med": med})
    return out
print("TenderFuse definiran.")
