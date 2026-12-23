import gzip
import json

import pandas as pd
import pytest

from tenderlens import clean


def write_part(folder, rows, name="part-00001_1_9_9.jsonl.gz"):
    folder.mkdir(parents=True, exist_ok=True)
    with gzip.open(folder / name, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def test_trim_dedup_flags_and_reports(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "clean"
    base = {"ProcedureId": 1, "NumberOfReceivedOffers": 2, "NumberOfAcceptableOffers": 2}
    write_part(raw / "Awards_full_2020_v1", [
        {**base, "Id": 1, "Value": 100.0, "Name": "  Nabavka  ", "LastUpdated": "2023-01-01"},
        {**base, "Id": 1, "Value": 150.0, "Name": "novo", "LastUpdated": "2024-01-01"},
        {**base, "Id": 2, "Value": 4.4e12, "Name": "   ", "LastUpdated": "2023-01-01"}])
    counts = clean.run(raw, out, ["Awards"])
    assert counts["awards"] == (3, 2)
    df = pd.read_parquet(out / "awards_clean.parquet").set_index("Id")
    assert df.loc[1, "Value"] == 150.0               # ostaje najnoviji zapis
    assert pd.isna(df.loc[2, "Name"])                # prazan tekst -> NULL
    flags = pd.read_parquet(out / "award_quality_flags.parquet").set_index("Id")
    assert bool(flags.loc[2, "flag_extreme_contract_value"])   # označeno, ne obrisano
    assert not bool(flags.loc[1, "flag_review"])
    report = pd.read_csv(out / "data_quality_report.csv")
    assert report.loc[0, "removed_duplicates"] == 1


def test_all_null_column_stays_numeric(tmp_path):
    write_part(tmp_path / "raw" / "SupplierGroups", [{"Id": 1, "ProcedureId": None}])
    clean.run(tmp_path / "raw", tmp_path / "out", ["SupplierGroups"])
    df = pd.read_parquet(tmp_path / "out" / "suppliergroups_clean.parquet")
    assert df["ProcedureId"].dtype == "float64"


def test_canonical_version_is_preferred(tmp_path):
    write_part(tmp_path / "Lots_full_2020_v1", [{"Id": 1}])
    write_part(tmp_path / "Lots_full_2020_v3", [{"Id": 2}])
    assert [p.parent.name for p in clean.find_files(tmp_path, "Lots")] == ["Lots_full_2020_v3"]


def test_no_archives_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        clean.run(tmp_path, tmp_path / "out")
