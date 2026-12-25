"""Konkretna obrazloženja za tekst i dobavljača."""
SEKCIJE = {"A": "poljoprivreda i šumarstvo", "B": "rudarstvo", "C": "prerađivačka industrija", "D": "energija",
           "E": "voda i otpad", "F": "građevinarstvo", "G": "trgovina i popravak vozila", "H": "prijevoz i skladištenje",
           "I": "smještaj i ugostiteljstvo", "J": "informacije i komunikacije", "K": "finansije i osiguranje",
           "L": "nekretnine", "M": "stručne, naučne i tehničke djelatnosti", "N": "administrativne i pomoćne usluge",
           "O": "javna uprava", "P": "obrazovanje", "Q": "zdravstvo i socijalna zaštita", "R": "umjetnost i rekreacija",
           "S": "ostale usluge", "T": "djelatnosti domaćinstava", "U": "eksteritorijalne organizacije"}

def _objasnjenja():
    A = pd.read_csv(OUT_DIR / "sve_anomalije_v2.csv", encoding="utf-8-sig")
    S_ = pd.read_parquet(OUT_DIR / "split_v1.parquet", columns=["procedure_id", "split", "ContractingAuthorityId"])
    hist = S_[S_.split.isin(["train", "val"])]                       # samo prošlost (označeni postupci su iz testa)
    meta = S_.set_index("procedure_id")

    nidx = pd.read_parquet(OUT_DIR / "name_idx_v1.parquet").set_index("procedure_id")["name_idx"]
    emb = np.load(OUT_DIR / "name_emb_bertic_v1.npy", mmap_mode="r")
    names = pd.read_parquet(DATA_DIR / "procedures_clean.parquet", columns=["Id", "Name"]).set_index("Id")["Name"]

    def norm(ix):
        v = np.asarray(emb[ix], dtype="float32")
        return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-9)

    by_auth = {a: g.procedure_id.values for a, g in hist.groupby("ContractingAuthorityId")}

    sg = pd.read_parquet(DATA_DIR / "suppliergroups_clean.parquet", columns=["Id", "IsAwarded", "LotId", "ProcedureId"])
    sg = sg[sg.IsAwarded.astype(str).str.lower().eq("true")]
    lots = pd.read_parquet(DATA_DIR / "lots_clean.parquet", columns=["Id", "ProcedureId"]).set_index("Id")["ProcedureId"]
    sg = sg.assign(proc=sg.ProcedureId.fillna(sg.LotId.map(lots))).dropna(subset=["proc"])

    def links(f, prefix):
        t = pd.read_parquet(DATA_DIR / f)
        g = [c for c in t.columns if "group" in c.lower() and c.lower().endswith("id")][0]
        s = [c for c in t.columns if "supplier" in c.lower() and "group" not in c.lower() and c.lower().endswith("id")][0]
        return pd.DataFrame({"gid": t[g].values, "sup": prefix + t[s].astype(str).values})

    members = pd.concat([links("suppliergroupsupplierlinks_clean.parquet", "r"),
                         links("suppliergroupunregisteredsupplierlinks_clean.parquet", "u")])
    W = sg.merge(members, left_on="Id", right_on="gid")[["proc", "sup"]].drop_duplicates()
    W = W.assign(proc=W.proc.astype("int64")).merge(hist, left_on="proc", right_on="procedure_id")

    lk = pd.read_parquet(DATA_DIR / "supplieractivitytypelinks_clean.parquet", columns=["SupplierId", "ActivityTypeId", "IsMain"])
    lk = lk[lk.IsMain.astype(str).str.lower().eq("true")]
    tp = pd.read_parquet(DATA_DIR / "supplieractivitytypes_clean.parquet", columns=["Id", "Group"]).set_index("Id")["Group"]
    sec = lk.assign(sec=lk.ActivityTypeId.map(tp)).dropna(subset=["sec"]).drop_duplicates("SupplierId")
    sec = dict(zip("r" + sec.SupplierId.astype(str), sec.sec.astype(str)))
    W["sec"] = W["sup"].map(sec)
    auth_sec = {a: g.value_counts(normalize=True) for a, g in W.dropna(subset=["sec"]).groupby("ContractingAuthorityId")["sec"]}
    pair_n = W.groupby(["ContractingAuthorityId", "sup"])["proc"].nunique().to_dict()
    ime_s = lambda s: f"{SEKCIJE.get(s, s)} ({s})"

    def tekst(pid, auth):
        past = by_auth.get(auth, np.array([], dtype="int64"))
        past = past[pd.Index(past).isin(nidx.index)]
        if pid not in nidx.index or len(past) == 0:
            return "Naručilac nema ranijih postupaka za poređenje naziva."
        u = pd.DataFrame({"pid": past, "ix": nidx.reindex(past).values}).drop_duplicates("ix")
        sim = norm(u.ix.values) @ norm(int(nidx[pid]))
        top = np.argsort(-sim)[:3]
        primjeri = "; ".join(f"„{str(names.get(u.pid.values[i], ''))[:70]}“ ({sim[i]:.2f})" for i in top)
        return (f"Naručilac ima {len(past)} ranijih postupaka ({len(u)} različitih naziva). "
                f"Najsličniji raniji nazivi (kosinusna sličnost): {primjeri}.")

    def dobavljac(auth, sup):
        if not isinstance(sup, str) or not sup:
            return "Dobavljač nije poznat."
        out = [f"Ranijih ugovora ovog para: {pair_n.get((auth, sup), 0)}."]
        s = sec.get(sup); d = auth_sec.get(auth)
        out.append(f"Djelatnost dobavljača: {ime_s(s)}." if s else "Djelatnost dobavljača nije poznata.")
        if d is not None:
            out.append("Naručilac je ranije najčešće birao firme iz: "
                       + ", ".join(f"{ime_s(k)} {v:.0%}" for k, v in d.head(3).items()) + ".")
            if s:
                out.append(f"Udio djelatnosti ovog dobavljača u ranijim izborima: {d.get(s, 0):.1%}.")
        return " ".join(out)

    obj = []
    for r in A.itertuples():
        auth = meta.ContractingAuthorityId.get(r.procedure_id)
        if r.glavni_izvor == "tekst":
            obj.append(tekst(r.procedure_id, auth))
        elif r.glavni_izvor == "dobavljač":
            obj.append(dobavljac(auth, r.dobavljač_id))
        else:
            obj.append(r.razlog_odskakanja)
    A["objasnjenje_detaljno"] = obj
    A.to_csv(OUT_DIR / "sve_anomalije_v3.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "sve_anomalije_v3.csv")
    print(f"Zapisano {len(A)} redova -> sve_anomalije_v3.csv")
    for izvor, g in A.groupby("glavni_izvor"):
        r = g.sort_values("ocjena", ascending=False).iloc[0]
        print(f"\n[{izvor}] {str(r['naziv'])[:100]}\n   {r['objasnjenje_detaljno']}")

_objasnjenja()
