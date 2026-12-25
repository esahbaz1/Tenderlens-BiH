"""Vremenski split na trening, validaciju i test."""
SPLIT_PATH = OUT_DIR / "split_v1.parquet"

if SPLIT_PATH.exists():
    split_df = pd.read_parquet(SPLIT_PATH)
    print("Učitan postojeći split:", SPLIT_PATH, split_df.shape)
else:
    import duckdb
    con = duckdb.connect()
    rp = lambda name: f"read_parquet('{(DATA_DIR / name).as_posix()}')"
    d = con.execute(f"""
        SELECT Id AS procedure_id, Type, Status, ContractingAuthorityId,
               first_contract_date, CAST(Announced AS VARCHAR) AS announced_raw
        FROM {rp('procedure_features_v2.parquet')}""").df()

    def to_local(s):
        if s.dtype == object or str(s.dtype).startswith("str"):
            s = s.str.strip('"')
        s = pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")
        return s.dt.tz_convert("Europe/Sarajevo").dt.tz_localize(None)

    d["first_contract_date"] = pd.to_datetime(d["first_contract_date"], errors="coerce")
    d["first_contract_date"] = to_local(d["first_contract_date"].dt.tz_localize("UTC"))
    d["announced_ts"] = to_local(d["announced_raw"])
    d["ref_date"] = d["first_contract_date"].fillna(d["announced_ts"])
    d["ref_source"] = np.where(d.first_contract_date.notna(), "contract_date",
                      np.where(d.announced_ts.notna(), "announced", "none"))
    max_year = MAX_YEAR
    bad = (d.ref_date.dt.year < 2008) | (d.ref_date.dt.year > max_year)
    d.loc[bad, "ref_date"] = pd.NaT; d.loc[bad, "ref_source"] = "none"
    d["ref_year"] = d.ref_date.dt.year

    t_end, v_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VAL_END)
    d["split"] = np.select([d.ref_date.isna(), d.ref_date < t_end, d.ref_date < v_end],
                           ["no_date", "train", "val"], default="test")
    split_df = d[["procedure_id", "ref_date", "ref_year", "ref_source", "split",
                  "Type", "Status", "ContractingAuthorityId"]].copy()
    split_df.to_parquet(SPLIT_PATH, index=False); persist(SPLIT_PATH)
    print("Sačuvano:", SPLIT_PATH)

print("\nPostupaka po splitu:\n", split_df.split.value_counts().to_string())
print("\nIzvor datuma:\n", split_df.ref_source.value_counts().to_string())
print("\nPo tipu postupka (train/val/test):")
print(pd.crosstab(split_df.Type, split_df.split).reindex(columns=["train", "val", "test", "no_date"]).to_string())
