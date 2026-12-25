"""Zajednička priprema tabelarnih podataka, sintetičke anomalije i treniranje autoencodera."""
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier as HGB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

S = pd.read_parquet(OUT_DIR / "split_v1.parquet")
X = pd.read_parquet(DATA_DIR / "procedure_model_features_v2.parquet")
assert "procedure_id" in X.columns, "Nedostaje procedure_id; provjeri fazu s02."
df = S.merge(X, on="procedure_id", how="inner", suffixes=("", "_f"))
assert len(df) == len(S), "merge je izgubio redove"

DROP = {"procedure_id", "ContractingAuthorityId", "ref_year"}
FEATS = [c for c in X.columns if c not in DROP
         and (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))]
FEATS = [c for c in FEATS if not ("bidder" in c.lower() and "count" in c.lower())]   # BidderCount je nepouzdan
df[FEATS] = df[FEATS].astype("float64")
print(len(FEATS), "feature-a (očekivano 30):", FEATS)

LEAK_OFFERS = [c for c in ["avg_received_offers", "max_received_offers", "avg_acceptable_offers",
                           "supplier_group_count", "supplier_group_member_count",
                           "auction_participation_count", "auction_supplier_group_count",
                           "auction_count", "IsAuctionOnline"] if c in FEATS]   # aukcija postoji samo uz >= 2 ponude
LEAK_VALUE  = [c for c in FEATS if re.search(r"award_value|estimated_value|contract_value", c)]

GROUPS = {"konkurentni (Open+CompReq)": ["OpenProcedure", "CompetitiveRequest"],
          "DirectAgreement": ["DirectAgreement"]}

class Prep:
    """Medijan za NaN, log1p za jako nakošene kolone, standardizacija, clip +-10, bez konstantnih."""
    def __init__(self, feats): self.feats = list(feats)
    def _log(self, a):
        a = a.copy()
        for c in self.skew: a[c] = np.log1p(a[c].clip(lower=0))
        return a
    def fit(self, d):
        a = d[self.feats].astype("float64").replace([np.inf, -np.inf], np.nan)
        self.med = a.median().fillna(0)
        a = a.fillna(self.med)
        self.skew = [c for c in self.feats if a[c].min() >= 0 and a[c].skew() > 5]
        a = self._log(a)
        self.keep = [c for c in self.feats if a[c].std() > 0]
        self.sc = StandardScaler().fit(a[self.keep]); return self
    def transform(self, d):
        a = d[self.feats].astype("float64").replace([np.inf, -np.inf], np.nan).fillna(self.med)
        z = self.sc.transform(self._log(a)[self.keep])
        return np.nan_to_num(np.clip(z, -10, 10)).astype("float32")

def dedupe_idx(keep):
    """Indeksi kolona bez sirovih duplikata (ostaje _log1p blizanac)."""
    return [i for i, c in enumerate(keep) if (c + "_log1p") not in keep]

RAW_VAL = [c for c in ["total_award_value", "total_estimated_value", "lot_contract_value"] if c in FEATS]
B_COLS  = [c for c in FEATS if not c.endswith(("_missing", "_log1p"))]

def _sync(d, c):
    if c + "_log1p" in d.columns: d[c + "_log1p"] = np.log1p(d[c].clip(lower=0))
    if c + "_missing" in d.columns: d[c + "_missing"] = d[c].isna().astype(float)

def inject(d, qhi, rg, frac=0.05):
    """A: vrijednosne kolone x5..50 (samo gdje vrijednost postoji). B: 3 slučajne kolone na train q99.9."""
    n = max(1, int(len(d) * frac))
    pool = d[d[RAW_VAL[0]].notna() & (d[RAW_VAL[0]] > 0)]
    A = pool.sample(min(n, len(pool)), random_state=1).copy()
    f = rg.uniform(5, 50, len(A))
    for c in RAW_VAL:
        A[c] = A[c] * f; _sync(A, c)
    B = d.sample(n, random_state=2).copy()
    idx = [B.columns.get_loc(c) for c in B_COLS]
    for i in range(len(B)):
        for j in rg.choice(idx, 3, replace=False):
            B.iat[i, j] = qhi[B.columns[j]]
    for c in B_COLS: _sync(B, c)
    return A, B

def inject_C(d, n, rg):
    """C (kontekstualna): samo dodijeljena vrijednost x3..20, procjena ostaje."""
    pool = d[(d.total_award_value > 0) & (d.total_estimated_value > 0)]
    C = pool.sample(min(n, len(pool)), random_state=3).copy()
    C["total_award_value"] = C["total_award_value"] * rg.uniform(3, 20, len(C))
    _sync(C, "total_award_value")
    return C

SYN = {}
def build_syn(gi, gname):
    """Jedna priprema (train, test, anomalije A/B/C) koju dijele SVI modeli, da poređenje bude pošteno."""
    types = GROUPS[gname]
    g = df[df.Type.isin(types)]
    tr = g[g.split == "train"]; te = g[g.split == "test"]
    tr = tr.sample(min(N_TRAIN, len(tr)), random_state=0)
    te = te.sample(min(N_TEST, len(te)), random_state=0)
    rg = np.random.default_rng(SEED + gi)
    qhi = tr[FEATS].quantile(0.999)
    pre = Prep(FEATS).fit(tr)
    A, B = inject(te, qhi, rg)
    sets = {"A_vrijednost": A, "B_3feature": B}
    if gname.startswith("konk"):
        sets["C_kontekst"] = inject_C(te, len(A), rg)
    full = pd.concat([te] + list(sets.values()))
    sel = dedupe_idx(pre.keep)
    return {"Xtr": pre.transform(tr)[:, sel], "Xall": pre.transform(full)[:, sel],
            "ids_tr": tr.procedure_id.values, "ids_all": full.procedure_id.values,
            "n_clean": len(te), "sets": {k: len(v) for k, v in sets.items()},
            "dropped": [c for i, c in enumerate(pre.keep) if i not in sel],
            "names": [pre.keep[i] for i in sel]}

RES_SYN, SCORES = {}, {}
def eval_scores(gname, model, s):
    """Zapiši AUROC/AP modela za svaki skup anomalija (normalni redovi + jedan skup).
    Ocjene se pamte u SCORES, da se kasnije mogu ponovo evaluirati na proširenom skupu (anomalije D i E)."""
    SCORES[(gname, model)] = s
    D_ = SYN[gname]; off = D_["n_clean"]
    for aname, n in D_["sets"].items():
        idx = np.r_[0:D_["n_clean"], off:off + n]
        y = np.r_[np.zeros(D_["n_clean"]), np.ones(n)]; off += n
        RES_SYN[f"{gname} | {aname} | {model}"] = {"AUROC": round(roc_auc_score(y, s[idx]), 4),
                                                   "AP": round(average_precision_score(y, s[idx]), 4)}
print("Spremno. Redova u df:", f"{len(df):,}")

import torch, torch.nn as nn
from pyod.models.ecod import ECOD
from tenderlens.research.models import AE, FT

def ae_fit_score(Xtr, Xte, epochs=None, seed=0):
    epochs = epochs or AE_EPOCHS
    torch.manual_seed(seed)
    m = AE(Xtr.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    t = torch.tensor(Xtr)
    for _ in range(epochs):
        p = torch.randperm(len(t))
        for i in range(0, len(t), 1024):
            b = t[p[i:i + 1024]].to(DEV)
            loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x = torch.tensor(Xte).to(DEV)
        return ((m(x) - x) ** 2).mean(1).cpu().numpy()

def ae_scores(feats, tr, te, seeds=2):
    """Autoencoder na zadanim kolonama (koristi se i u kasnijim fazama)."""
    pre = Prep(feats).fit(tr); Xtr, Xte = pre.transform(tr), pre.transform(te)
    return np.mean([ae_fit_score(Xtr, Xte, seed=s) for s in range(seeds)], axis=0)

def ft_train(Xtr, Ttr=None, epochs=None, bs=512, mr=0.25, seed=0):
    epochs = epochs or FT_EPOCHS
    torch.manual_seed(seed)
    m = FT(Xtr.shape[1], tdim=0 if Ttr is None else Ttr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Xt = torch.tensor(Xtr); Tt = None if Ttr is None else torch.tensor(Ttr)
    for ep in range(epochs):
        m.train(); p = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            ix = p[i:i + bs]; x = Xt[ix].to(DEV); t = None if Tt is None else Tt[ix].to(DEV)
            mask = torch.rand(x.shape, device=DEV) < mr
            loss = ((m(x, mask, t) - x) ** 2)[mask].mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"  ep {ep + 1}/{epochs}", flush=True)
    return m.eval()

def ft_score(m, Xte, Tte=None, mr=0.25, passes=8):
    """Anomalijska ocjena = prosječna greška rekonstrukcije maskiranih feature-a."""
    g = torch.Generator(device=DEV); g.manual_seed(0)
    Xe = torch.tensor(Xte); Te = None if Tte is None else torch.tensor(Tte)
    err = torch.zeros(len(Xe)); cnt = torch.zeros(len(Xe))
    with torch.no_grad():
        for _ in range(passes):
            for i in range(0, len(Xe), 2048):
                x = Xe[i:i + 2048].to(DEV); t = None if Te is None else Te[i:i + 2048].to(DEV)
                mask = torch.rand(x.shape, device=DEV, generator=g) < mr
                e = ((m(x, mask, t) - x) ** 2) * mask
                err[i:i + 2048] += e.sum(1).cpu(); cnt[i:i + 2048] += mask.sum(1).cpu()
    return (err / cnt.clamp(min=1)).numpy()
print("Modeli definirani.")

AE_ERR = {}

def ae_greske(gname):
    """Matrica (redovi Xall) x (kolone): kvadratna greška rekonstrukcije, prosjek po seed-ovima."""
    if gname in AE_ERR: return AE_ERR[gname]
    Xtr, Xall = SYN[gname]["Xtr"], SYN[gname]["Xall"]
    uk = np.zeros(Xall.shape, "float32")
    for seed in range(AE_SEEDS):
        torch.manual_seed(seed)
        m = AE(Xtr.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3); t = torch.tensor(Xtr)
        for _ in range(AE_EPOCHS):
            p = torch.randperm(len(t))
            for i in range(0, len(t), 1024):
                b = t[p[i:i + 1024]].to(DEV)
                loss = ((m(b) - b) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for i in range(0, len(Xall), 8192):
                x = torch.tensor(Xall[i:i + 8192]).to(DEV)
                uk[i:i + 8192] += ((m(x) - x) ** 2).cpu().numpy()
    AE_ERR[gname] = uk / AE_SEEDS
    kljuc = (gname, f"Autoencoder ({AE_SEEDS} seed)")
    if kljuc in SCORES:
        n = SYN[gname]["n_clean"]
        r = pd.Series(AE_ERR[gname][:n].mean(1)).corr(pd.Series(SCORES[kljuc][:n]), method="spearman")
        print(f"{gname}: slaganje s AE ocjenom iz baseline faze (Spearman) = {r:.3f}")
    return AE_ERR[gname]

def ae_objasni(gname, idx, k=3):
    """Za svaki red u idx: k kolona s najvećom greškom i njihov udio u ukupnoj grešci."""
    E_ = ae_greske(gname)[idx]; imena = SYN[gname]["names"]
    udio = E_ / np.maximum(E_.sum(1, keepdims=True), 1e-12)
    top = np.argsort(-udio, axis=1)[:, :k]
    return [", ".join(f"{imena[j]} ({100 * udio[r, j]:.0f}%)" for j in top[r]) for r in range(len(udio))]
print("Objašnjenja iz autoencodera spremna.")
