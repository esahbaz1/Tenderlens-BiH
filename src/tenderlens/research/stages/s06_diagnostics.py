"""Opcionalna dijagnostika teksta i tabelarnih podataka."""
RUN_DIAG = False     # True = pokreni (par minuta, treba internet za tokenizer)
if RUN_DIAG:
    P_ = pd.read_parquet(DATA_DIR / "procedures_clean.parquet", columns=["Id", "Name"])
    name = P_["Name"].fillna("").astype(str).str.strip()
    has_cyr = name.str.contains(r"[\u0400-\u04FF]", regex=True)
    has_lat = name.str.contains(r"[A-Za-zČčĆćŽžŠšĐđ]", regex=True)
    script = np.select([name.eq(""), has_cyr & has_lat, has_cyr, has_lat],
                       ["prazno", "mješovito", "ćirilica", "latinica"], default="ostalo")
    print("Pismo u Name (%):\n", (100 * pd.Series(script).value_counts() / len(name)).round(2).to_string())
    print("Jedinstvenih naziva:", f"{name.nunique():,}", "od", f"{len(name):,}")

    from transformers import AutoTokenizer
    tok_ = AutoTokenizer.from_pretrained(MODEL_NAME)
    rg_ = np.random.default_rng(SEED)
    uq = name[has_cyr & ~has_lat].drop_duplicates().to_numpy()
    sm = rg_.choice(uq, size=min(5000, len(uq)), replace=False)
    _c = dict(zip("абвгдђежзијклљмнњопрстћуфхцчџш",
                  ["a","b","v","g","d","đ","e","ž","z","i","j","k","l","lj","m","n","nj","o","p","r","s",
                   "t","ć","u","f","h","c","č","dž","š"]))
    _c.update({k.upper(): v.capitalize() for k, v in list(_c.items())})
    tr_ = str.maketrans(_c)
    for lab, texts in [("ćirilica sirovo", list(sm)), ("ćirilica translit.", [s.translate(tr_) for s in sm])]:
        L = np.array([len(x) for x in tok_(texts, truncation=False)["input_ids"]])
        print(f"{lab:20s} prosj. tokena {L.mean():5.1f} | p95 {np.percentile(L,95):5.1f} | p99 {np.percentile(L,99):5.1f}")

    mf = pd.read_parquet(DATA_DIR / "procedure_model_features_v2.parquet")
    g_ = mf.groupby("Type")
    print("\nPo tipu postupka:")
    print(pd.DataFrame({
        "postupaka": g_.size(),
        "ponude_nula_%": 100 * g_["avg_received_offers"].apply(lambda x: (x == 0).mean()),
        "ima_vrijednost_%": 100 * g_["total_award_value"].apply(lambda x: (x > 0).mean()),
        "procj_vrijednost_%": 100 * g_["total_estimated_value"].apply(lambda x: x.notna().mean()),
    }).sort_values("postupaka", ascending=False).round(2).to_string())
    c_ = mf[(mf.Type != "DirectAgreement") & (mf.max_received_offers > 0)]
    print("\nUdio postupaka s tačno jednom ponudom (%):")
    print((100 * c_.groupby("Type")["max_received_offers"].apply(lambda x: (x == 1).mean())).round(1).to_string())
    print("\nNAPOMENA: kolona procedures.BidderCount je gotovo uvijek 'OneBidder' i NE koristi se.")
else:
    print("Dijagnostika preskočena (RUN_DIAG = False).")
