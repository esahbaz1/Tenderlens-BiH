"""Provjera ulaznih tabela i kolona."""
import pyarrow.parquet as pq

REQUIRED = {
    "procedure_model_features_v2.parquet": ["Type", "Status", "award_records", "avg_received_offers",
                                            "max_received_offers", "total_award_value", "total_estimated_value"],
    "procedure_model_features_v1.parquet": ["procedure_id"],
    "procedure_features_v2.parquet": ["Id", "Type", "Status", "ContractingAuthorityId", "Announced",
                                      "first_contract_date"],
    "procedures_clean.parquet": ["Id", "Name"],
    "suppliergroups_clean.parquet": ["Id", "IsAwarded", "LotId", "ProcedureId", "ExemptionId"],
    "suppliergroupsupplierlinks_clean.parquet": ["SupplierGroupId", "SupplierId"],
    "suppliergroupunregisteredsupplierlinks_clean.parquet": ["SupplierGroupId", "UnregisteredSupplierId"],
    "lots_clean.parquet": ["Id", "ProcedureId"],
    "contractingauthorities_clean.parquet": ["Id", "Name"],
    "awards_clean.parquet": ["Id", "ProcedureId", "Value"],
}
problems = []
for f, need in REQUIRED.items():
    p = DATA_DIR / f
    if f == "procedure_model_features_v1.parquet" and not p.exists():
        continue        # treba samo za popravak starije v2 tabele bez procedure_id
    if not p.exists():
        problems.append(f"{f}: fajl ne postoji"); continue
    cols = pq.read_schema(p).names
    miss = [c for c in need if c not in cols]
    print(f"{f:58s} {pq.ParquetFile(p).metadata.num_rows:>10,} redova, {len(cols):>3} kolona",
          "" if not miss else f"  <-- nedostaje {miss}")
    if miss and not (f == "procedure_model_features_v2.parquet" and miss == ["procedure_id"]):
        problems.append(f"{f}: nedostaju {miss}")
assert not problems, problems

p2 = DATA_DIR / "procedure_model_features_v2.parquet"
if "procedure_id" in pq.read_schema(p2).names:
    print("\nprocedure_model_features_v2 već ima procedure_id.")
else:
    v1  = pd.read_parquet(DATA_DIR / "procedure_model_features_v1.parquet")
    old = pd.read_parquet(p2)
    assert len(v1) == len(old), f"Različit broj redova: {len(v1)} vs {len(old)}"
    chk = v1[list(old.columns)].copy()
    if "ContractCategoryId" in chk.columns:
        chk["ContractCategoryId"] = chk["ContractCategoryId"].astype("string")
    pd.testing.assert_frame_equal(chk.reset_index(drop=True), old.reset_index(drop=True), check_dtype=False)
    assert v1["procedure_id"].is_unique
    new = old.copy(); new.insert(0, "procedure_id", v1["procedure_id"].values)
    new.to_parquet(p2, index=False, compression="zstd")
    print("\nPopravljeno: dodan procedure_id u", p2.name, new.shape)
