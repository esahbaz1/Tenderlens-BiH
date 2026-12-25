"""Graf naručilac-dobavljač i GraphSAGE embeddinzi."""
sg = pd.read_parquet(DATA_DIR / "suppliergroups_clean.parquet", columns=["Id", "IsAwarded", "LotId", "ProcedureId"])
lots = pd.read_parquet(DATA_DIR / "lots_clean.parquet", columns=["Id", "ProcedureId"]) \
         .rename(columns={"Id": "LotId", "ProcedureId": "lot_proc"})
sg = sg.merge(lots, on="LotId", how="left")
sg["proc"] = sg["ProcedureId"].fillna(sg["lot_proc"])
print("grupa bez postupka:", round(sg.proc.isna().mean(), 4))
sg = sg.dropna(subset=["proc"]).assign(proc=lambda x: x.proc.astype("int64"))

cov = S[["procedure_id", "Type"]].assign(u_grafu=lambda x: x.procedure_id.isin(sg.proc.unique()))
print("\nUdio postupaka s barem jednom grupom, po tipu:\n", cov.groupby("Type").u_grafu.mean().round(3).to_string())

sg = sg[sg.IsAwarded.astype(str).str.lower().eq("true")]

def load_links(name, prefix):
    t = pd.read_parquet(DATA_DIR / name)
    g = [c for c in t.columns if "group" in c.lower() and c.lower().endswith("id")]
    s = [c for c in t.columns if "supplier" in c.lower() and "group" not in c.lower() and c.lower().endswith("id")]
    assert len(g) == 1 and len(s) == 1, list(t.columns)
    return pd.DataFrame({"gid": t[g[0]].values, "sup": prefix + t[s[0]].astype(str).values})

members = pd.concat([load_links("suppliergroupsupplierlinks_clean.parquet", "r"),
                     load_links("suppliergroupunregisteredsupplierlinks_clean.parquet", "u")])
E = sg.merge(members, left_on="Id", right_on="gid")[["proc", "sup"]].drop_duplicates()
E = E.merge(S[["procedure_id", "ContractingAuthorityId", "split", "Type"]],
            left_on="proc", right_on="procedure_id")
E["auth"] = "a" + E.ContractingAuthorityId.astype(str)
E = E[E.split != "no_date"][["proc", "auth", "sup", "split", "Type"]].reset_index(drop=True)
print("\nrubova:", len(E), "| dobavljača:", E.sup.nunique(), "| naručilaca:", E.auth.nunique())
print(E.split.value_counts().to_dict())
print("test rubova s dobavljačem viđenim u train:", round(E[E.split == "test"].sup.isin(set(E[E.split == "train"].sup)).mean(), 3))

import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
assert DEV == "cuda", "Faza s13 traži GPU"

nodes = pd.Index(pd.concat([E.auth, E.sup]).unique())
nid = {n: i for i, n in enumerate(nodes)}
E["a"] = E.auth.map(nid); E["s"] = E.sup.map(nid)
N = len(nodes); is_auth = np.array([n.startswith("a") for n in nodes])
sup_nodes = np.where(~is_auth)[0]

def pairs(split_list): return E[E.split.isin(split_list)][["a", "s"]].drop_duplicates().values
def node_feats(P_):
    deg = np.bincount(np.r_[P_[:, 0], P_[:, 1]], minlength=N).astype("float32")
    return torch.tensor(np.c_[is_auth.astype("float32"), np.log1p(deg)])
def ei(P_):
    P_ = torch.tensor(P_, dtype=torch.long).T
    return torch.cat([P_, P_.flip(0)], 1)

class SAGE2(nn.Module):
    def __init__(s, din=2, h=64):
        super().__init__()
        s.c1, s.c2 = SAGEConv(din, h), SAGEConv(h, h)
        s.emb = nn.Embedding(N, h); nn.init.normal_(s.emb.weight, std=0.01)
    def forward(s, x, e):
        return (s.c2(torch.relu(s.c1(x, e)), e) + s.emb.weight) / 8.0
    def score(s, z, a, b): return (z[a] * z[b]).sum(-1) * 8.0

Ptr, Pall = pairs(["train"]), pairs(["train", "val"])
X_tr, X_all = node_feats(Ptr).to(DEV), node_feats(Pall).to(DEV)
sdeg_tr = np.bincount(Ptr[:, 1], minlength=N).astype("float64")
pn = torch.tensor(sdeg_tr[sup_nodes] ** 0.75, dtype=torch.float32, device=DEV)   # negativi po popularnosti
sup_t = torch.tensor(sup_nodes, device=DEV)

torch.manual_seed(SEED); rs = np.random.RandomState(SEED)
m = SAGE2().to(DEV); opt = torch.optim.Adam(m.parameters(), 3e-3)
for ep in range(GS_EPOCHS):
    perm = rs.permutation(len(Ptr)); half = len(perm) // 2
    msg, sup = Ptr[perm[:half]], Ptr[perm[half:]]            # pola rubova za poruke, pola za nadzor
    z = m(X_tr, ei(msg).to(DEV))
    a = torch.tensor(sup[:, 0], device=DEV); sp = torch.tensor(sup[:, 1], device=DEV)
    sn = sup_t[torch.multinomial(pn, len(sup), replacement=True)]
    loss = F.softplus(-m.score(z, a, sp)).mean() + F.softplus(m.score(z, a, sn)).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if ep % 25 == 0: print(f"ep {ep} loss {loss.item():.4f}", flush=True)
m.eval()
with torch.no_grad(): Zall = m(X_all, ei(Pall).to(DEV))      # embeddinzi čvorova iz train+val grafa

from scipy.stats import rankdata
hist = E[E.split.isin(["train", "val"])]
pc = hist.groupby(["a", "s"]).size().to_dict()               # broj ranijih postupaka para (a, s)
sdeg = np.bincount(Pall[:, 1], minlength=N)                  # broj različitih naručilaca po dobavljaču

RES_GRAPH = {}
def eval_graph(types, name, frac=0.05, seed=0):
    rs_ = np.random.RandomState(seed)
    T = E[(E.split == "test") & E.Type.isin(types)][["a", "s"]].drop_duplicates()
    if len(T) > 50_000: T = T.sample(50_000, random_state=0)
    T = T.values; n = max(1, int(len(T) * frac))
    base = T[rs_.choice(len(T), n, replace=False)].copy()
    p = sdeg[sup_nodes].astype(float) + 1; p /= p.sum()
    base[:, 1] = rs_.choice(sup_nodes, n, p=p)
    full = np.vstack([T, base]); y = np.r_[np.zeros(len(T)), np.ones(n)]
    a = torch.tensor(full[:, 0], device=DEV); b = torch.tensor(full[:, 1], device=DEV)
    with torch.no_grad(): g = -m.score(Zall, a, b).cpu().numpy()
    cnt = np.array([pc.get((x, w), 0) for x, w in full]); unseen = cnt == 0
    pop = np.log1p(sdeg[full[:, 1]])
    rg_ = rankdata(g) / len(g)
    sc = {"GraphSAGE": g,
          "brojanje (broj ranijih postupaka para)": -np.log1p(cnt),
          "neviđen par (0/1)": unseen.astype(float),
          "popularnost dobavljača (manja = sumnjivija)": -pop,
          "rang-prosjek GraphSAGE+brojanje": rg_ + rankdata(-cnt) / len(g),
          "leksikografski (neviđen par, pa GraphSAGE)": unseen + 0.5 * rg_}
    print(f"\n{name}: normalnih={len(T)}, anomalija={n} | neviđeni parovi: normalni={unseen[y == 0].mean():.3f}, anomalije={unseen[y == 1].mean():.3f}")
    for k, s in sc.items():
        r = {"AUROC": round(roc_auc_score(y, s), 4), "AP": round(average_precision_score(y, s), 4)}
        RES_GRAPH[f"graf | {name} | {k}"] = r; print(f"  {k:46s} AUROC {r['AUROC']:.4f}  AP {r['AP']:.4f}")
    u = unseen   # unutar neviđenih parova: razlikuje li GraphSAGE bolje od same popularnosti?
    for k, s in [("GraphSAGE", g), ("popularnost (veća = sumnjivija)", pop), ("popularnost (manja = sumnjivija)", -pop)]:
        RES_GRAPH[f"graf | {name} | samo neviđeni | {k}"] = {
            "AUROC": round(roc_auc_score(y[u], s[u]), 4), "AP": round(average_precision_score(y[u], s[u]), 4),
            "baza": round(float(y[u].mean()), 4), "n": int(u.sum())}
    print("  samo neviđeni:", {k.split('| ')[-1]: v["AUROC"] for k, v in RES_GRAPH.items()
                               if k.startswith(f"graf | {name} | samo neviđeni")})

eval_graph(["OpenProcedure", "CompetitiveRequest"], "konkurentni")
eval_graph(["DirectAgreement"], "DirectAgreement")
save_json(RES_GRAPH, "graph_results_v2.json")
