"""Dokumentacija dataseta: pokrivenost, raspodjele i rječnik kolona."""
import pyarrow.parquet as pq

tabele = []
for p in sorted(DATA_DIR.glob("*.parquet")):
    m = pq.ParquetFile(p).metadata
    tabele.append({"tabela": p.name, "redova": m.num_rows, "kolona": len(pq.read_schema(p).names)})
TABELE = pd.DataFrame(tabele)
TABELE.to_csv(OUT_DIR / "dataset_tabele.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "dataset_tabele.csv")
print(TABELE.to_string(index=False))
print(f"\nUkupno tabela: {len(TABELE)}, ukupno redova: {TABELE.redova.sum():,}")

izvjestaj = DATA_DIR / "data_quality_report.csv"        # pravi ga tenderlens.clean
if izvjestaj.exists():
    print("\nRedovi prije i poslije čišćenja:\n", pd.read_csv(izvjestaj).to_string(index=False))

OPIS = {"total_award_value": "ukupna dodijeljena vrijednost (KM)", "total_estimated_value": "ukupna procijenjena vrijednost (KM)",
        "lot_contract_value": "vrijednost ugovora po lotovima (KM)", "avg_received_offers": "prosječan broj primljenih ponuda",
        "max_received_offers": "najveći broj primljenih ponuda", "avg_acceptable_offers": "prosječan broj prihvatljivih ponuda",
        "award_records": "broj zapisa o dodjeli", "lot_count": "broj lotova", "supplier_group_count": "broj grupa ponuđača",
        "supplier_group_member_count": "broj članova grupa ponuđača", "auction_count": "broj e-aukcija",
        "IsAuctionOnline": "postupak ima e-aukciju",
        "procedure_id": "identifikator postupka", "Type": "vrsta postupka", "Status": "status postupka",
        "ContractCategoryId": "identifikator kategorije ugovora", "HasLots": "postupak je podijeljen na lotove",
        "IsJointProcurement": "zajednička nabavka", "IsMasterAgreement": "okvirni sporazum",
        "IsOnBehalfProcurement": "nabavka u ime drugog naručioca", "award_value_count": "broj dodjela s unesenom vrijednošću",
        "estimated_value_count": "broj unesenih procijenjenih vrijednosti", "lot_contract_count": "broj ugovora po lotovima",
        "termination_count": "broj poništenja ili raskida", "termination_type_count": "broj različitih vrsta poništenja ili raskida",
        "auction_participation_count": "broj učešća u e-aukcijama", "auction_supplier_group_count": "broj grupa ponuđača u e-aukcijama",
        "lot_subcriterion_count": "broj potkriterija po lotovima"}

def opis(c):
    if c.endswith("_log1p"): return "log(1 + x) od: " + OPIS.get(c[:-6], c[:-6])
    if c.endswith("_missing"): return "1 ako nedostaje: " + OPIS.get(c[:-8], c[:-8])
    return OPIS.get(c, "")

Xd = pd.read_parquet(DATA_DIR / "procedure_model_features_v2.parquet")
RJECNIK = pd.DataFrame([{"kolona": c, "tip": str(Xd[c].dtype), "nedostaje_%": round(100 * Xd[c].isna().mean(), 2),
                         "razlicitih": int(Xd[c].nunique()), "opis": opis(c)} for c in Xd.columns])
RJECNIK.to_csv(OUT_DIR / "dataset_rjecnik.csv", index=False, encoding="utf-8-sig"); persist(OUT_DIR / "dataset_rjecnik.csv")
print("\nRječnik kolona modela:\n", RJECNIK.to_string(index=False))
del Xd

sp = pd.read_parquet(OUT_DIR / "split_v1.parquet") if (OUT_DIR / "split_v1.parquet").exists() else None
if sp is not None:
    print("\nPostupaka po godini i tipu:\n", pd.crosstab(sp.ref_year, sp.Type).to_string())
else:
    print("\nSplit još ne postoji; pokreni s04 ponovo poslije faze s03 za raspodjelu po godinama.")
