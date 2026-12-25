"""Djelatnost dobavljača iz registra."""
import pyarrow.parquet as pq

def _cands(required):
    return [p for p in sorted(DATA_DIR.glob("*.parquet")) if set(required) <= set(pq.read_schema(p).names)]

lk_p = _cands(["SupplierId", "ActivityTypeId", "IsMain"])
assert lk_p, "Nema tabele veza dobavljač–djelatnost (kolone SupplierId, ActivityTypeId, IsMain)."
lk = pd.read_parquet(lk_p[0], columns=["SupplierId", "ActivityTypeId", "IsMain"])
best = None                                                    # tabela tipova djelatnosti: ona čiji Id pokriva ActivityTypeId
for p in _cands(["Id", "Name", "Code", "Group", "ParentId"]):
    t = pd.read_parquet(p, columns=["Id", "Code", "Group"]); cov = lk.ActivityTypeId.isin(t.Id).mean()
    if best is None or cov > best[0]: best = (cov, p, t)
assert best and best[0] > 0.9, "Ne mogu pronaći tabelu tipova djelatnosti."
print(f"veze: {lk_p[0].name} | tipovi: {best[1].name} (pokrivenost {best[0]:.3f})")
tp = best[2].rename(columns={"Id": "ActivityTypeId"})
lk = lk[lk.IsMain.astype(str).str.lower().eq("true")].merge(tp, on="ActivityTypeId", how="left")
lk["div"] = lk.Code.astype(str).str.slice(0, 2)
act = lk.dropna(subset=["Group"]).drop_duplicates("SupplierId").set_index("SupplierId")[["Group", "div"]]

node_s = pd.Series(nodes)                                      # čvorovi grafa: "r<ID>" registrovani, "u<ID>" neregistrovani
is_reg = node_s.str.startswith("r").values
sid = pd.to_numeric(node_s.str.slice(1), errors="coerce").fillna(-1).astype("int64")
sec_s = sid.map(act["Group"]).where(is_reg); div_s = sid.map(act["div"]).where(is_reg)
SEC = sorted(act["Group"].unique()); DIV = sorted(act["div"].unique())
sec_i = sec_s.map({s: i for i, s in enumerate(SEC)}); div_i = div_s.map({s: i for i, s in enumerate(DIV)})
known = sec_i.notna().values & div_i.notna().values
ACT = np.zeros((N, len(SEC) + len(DIV) + 1), "float32"); r_ = np.where(known)[0]
ACT[r_, sec_i.values[r_].astype(int)] = 1
ACT[r_, len(SEC) + div_i.values[r_].astype(int)] = 1
ACT[:, -1] = (~known).astype("float32")                        # zadnja kolona: djelatnost nepoznata
SEC_OF = np.where(known, sec_i.fillna(-1).values.astype(int), -1)   # indeks sekcije po čvoru, -1 = nepoznato
K = ACT.shape[1]
Et_ = E[E.split == "test"]
print(f"sekcija: {len(SEC)}, divizija: {len(DIV)}, ulaz po dobavljaču: {K}")
print(f"dobavljač s poznatom djelatnošću: {known[sup_nodes].mean():.3f} | test rubova s poznatom djelatnošću: {known[Et_.s.values].mean():.3f}")
print("najčešće sekcije u grafu:", pd.Series(np.array(SEC)[SEC_OF[Et_.s.values][SEC_OF[Et_.s.values] >= 0]]).value_counts().head(6).to_dict())
