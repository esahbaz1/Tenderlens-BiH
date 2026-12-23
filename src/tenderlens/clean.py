from __future__ import annotations

import argparse
import logging
from pathlib import Path

import duckdb
import pandas as pd

log = logging.getLogger("clean")

# tabele čija kanonska verzija nije <Ime>_full_2020_v1
VERSIONS = {
    "Procedures": "Procedures_full_all_v2",
    "Lots": "Lots_full_2020_v3",
    "SupplierGroups": "SupplierGroups_full_2020_v2",
}
TABLES = [
    "AdministrativeUnits", "AuctionParticipations", "Auctions", "Awards", "BusinessSizeCategories", "Cities",
    "ContractCategories", "ContractSubcategories", "ContractingAuthorities", "ContractingAuthorityActivityTypes",
    "Countries", "CpvCodes", "ExAnteNotices", "Exemptions", "FundingSources", "LotContracts", "LotSubcriterions",
    "Lots", "Procedures", "ProcurementPlans", "RegulationQuotes", "Regulations", "StandaloneExAnteNoticeAwards",
    "StandaloneExAnteNotices", "SupplierActivityTypeLinks", "SupplierActivityTypes", "SupplierGroupSupplierLinks",
    "SupplierGroupUnregisteredSupplierLinks", "SupplierGroups", "Suppliers", "TerminationNotices",
    "TerminationTypes", "Terminations", "UnregisteredSuppliers",
]
# (izvorna tabela, kolona, ciljna tabela)
RELATIONS = [
    ("auctions", "LotId", "lots"), ("auctions", "ProcedureId", "procedures"),
    ("auctionparticipations", "AuctionId", "auctions"),
    ("auctionparticipations", "SupplierGroupId", "suppliergroups"),
    ("lotsubcriterions", "LotId", "lots"), ("suppliergroups", "LotId", "lots"),
    ("suppliergroups", "ProcedureId", "procedures"), ("suppliergroups", "ExemptionId", "exemptions"),
    ("suppliergroupsupplierlinks", "SupplierGroupId", "suppliergroups"),
    ("suppliergroupsupplierlinks", "SupplierId", "suppliers"),
    ("suppliergroupunregisteredsupplierlinks", "SupplierGroupId", "suppliergroups"),
    ("suppliergroupunregisteredsupplierlinks", "UnregisteredSupplierId", "unregisteredsuppliers"),
    ("supplieractivitytypelinks", "SupplierId", "suppliers"),
    ("supplieractivitytypelinks", "ActivityTypeId", "supplieractivitytypes"),
    ("contractingauthorities", "CityId", "cities"),
    ("contractingauthorities", "ActivityTypeId", "contractingauthorityactivitytypes"),
    ("contractingauthorities", "AdministrativeUnitId", "administrativeunits"),
    ("procedures", "ContractCategoryId", "contractcategories"),
    ("procedures", "ContractSubcategoryId", "contractsubcategories"),
    ("procedures", "RegulationQuoteId", "regulationquotes"),
    ("procedures", "PreviousProcedureId", "procedures"),
    ("terminations", "ProcedureId", "procedures"), ("terminations", "TypeId", "terminationtypes"),
    ("regulationquotes", "RegulationId", "regulations"),
    ("contractsubcategories", "CategoryId", "contractcategories"),
    ("administrativeunits", "HigherUnitId", "administrativeunits"),
    ("administrativeunits", "CountryId", "countries"), ("cities", "CountryId", "countries"),
    ("cpvcodes", "RootId", "cpvcodes"),
]


def _lit(path) -> str:
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def find_files(raw_dir: Path, table: str) -> list[Path]:
    """Arhive kanonske verzije; ako je nema, folder s imenom tabele (izlaz fetch_data)."""
    for folder in (VERSIONS.get(table, f"{table}_full_2020_v1"), table):
        matches = sorted(p for p in raw_dir.rglob("*.jsonl.gz") if p.parent.name == folder)
        if matches:
            return matches
    return []


def download(repo: str, raw_dir: Path) -> None:
    """Preuzima samo kanonske verzije s Hugging Facea (token: env HF_TOKEN)."""
    from huggingface_hub import snapshot_download

    patterns = [f"data/{VERSIONS.get(t, f'{t}_full_2020_v1')}/*.jsonl.gz" for t in TABLES]
    snapshot_download(repo, repo_type="dataset", local_dir=raw_dir, allow_patterns=patterns)


def clean_table(con: duckdb.DuckDBPyConnection, files: list[Path], out_path: Path) -> tuple[int, int]:
    """Vraća (broj sirovih redova, broj očišćenih redova)."""
    file_list = "[" + ", ".join(_lit(f) for f in files) + "]"
    con.execute(f"CREATE OR REPLACE VIEW raw AS SELECT * FROM read_json_auto({file_list}, "
                "format='newline_delimited', union_by_name=true, sample_size=-1)")
    columns = con.execute("DESCRIBE SELECT * FROM raw").fetchall()
    names = [c[0] for c in columns]
    # potpuno prazna kolona dobije tip NULL ili JSON (zavisno od verzije DuckDB) i u pandas bi bila tekst, pa se čuva kao broj (NULL)
    empty = {n for n, t, *_ in columns
             if t.strip('"') in ("JSON", "NULL") and not con.execute(f"SELECT COUNT({_ident(n)}) FROM raw").fetchone()[0]}

    def expression(n: str, t: str) -> str:
        if n in empty:
            return f"CAST(NULL AS DOUBLE) AS {_ident(n)}"
        if t == "VARCHAR":
            return f"NULLIF(TRIM({_ident(n)}), '') AS {_ident(n)}"
        return _ident(n)

    select = ", ".join(expression(n, t) for n, t, *_ in columns)
    dedup = ""
    if "Id" in names:
        order = ' ORDER BY "LastUpdated" DESC NULLS LAST' if "LastUpdated" in names else ""
        dedup = f' QUALIFY "Id" IS NULL OR row_number() OVER (PARTITION BY "Id"{order}) = 1'
    con.execute(f"COPY (SELECT {select} FROM raw{dedup}) TO {_lit(out_path)} (FORMAT PARQUET, COMPRESSION ZSTD)")
    before = con.execute("SELECT COUNT(*) FROM raw").fetchone()[0]
    after = con.execute(f"SELECT COUNT(*) FROM read_parquet({_lit(out_path)})").fetchone()[0]
    return before, after


def quality_flags(con: duckdb.DuckDBPyConnection, out: Path) -> None:
    awards = out / "awards_clean.parquet"
    if not awards.exists():
        return
    flags = {
        "flag_extreme_contract_value": "COALESCE(Value > 1000000000, FALSE)",
        "flag_extreme_received_offers": "COALESCE(NumberOfReceivedOffers > 100, FALSE)",
        "flag_acceptable_exceeds_received": "COALESCE(NumberOfAcceptableOffers > NumberOfReceivedOffers, FALSE)",
        "flag_value_equals_received_offers":
            "COALESCE(Value > 0 AND NumberOfReceivedOffers IS NOT NULL AND Value = NumberOfReceivedOffers, FALSE)",
    }
    select = ", ".join(f"{expr} AS {name}" for name, expr in flags.items())
    any_flag = " OR ".join(flags.values())
    con.execute(f"COPY (SELECT *, {select}, ({any_flag}) AS flag_review FROM read_parquet({_lit(awards)})) "
                f"TO {_lit(out / 'award_quality_flags.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)")


def reports(con: duckdb.DuckDBPyConnection, out: Path, counts: dict[str, tuple[int, int]]) -> None:
    table_rows, column_rows = [], []
    for name, (before, after) in counts.items():
        source = f"read_parquet({_lit(out / f'{name}_clean.parquet')})"
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
        nulls = con.execute(
            "SELECT " + ", ".join(f"COUNT(*) - COUNT({_ident(c)})" for c in cols) + f" FROM {source}").fetchone()
        table_rows.append({"table": name, "raw_rows": before, "clean_rows": after,
                           "removed_duplicates": before - after, "columns": len(cols),
                           "missing_cells": sum(nulls)})
        column_rows += [{"table": name, "column": c, "missing": m,
                         "missing_percent": round(100 * m / after, 2) if after else 0.0}
                        for c, m in zip(cols, nulls)]
    pd.DataFrame(table_rows).to_csv(out / "data_quality_report.csv", index=False)
    pd.DataFrame(column_rows).to_csv(out / "column_quality_report.csv", index=False)

    relations = []
    for source, column, target in RELATIONS:
        if source not in counts or target not in counts:
            continue
        s = f"read_parquet({_lit(out / f'{source}_clean.parquet')})"
        t = f"read_parquet({_lit(out / f'{target}_clean.parquet')})"
        if column not in [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {s}").fetchall()]:
            continue
        filled, matched = con.execute(
            f'SELECT COUNT(src.{_ident(column)}), COUNT(dst."Id") FROM {s} src '
            f'LEFT JOIN {t} dst ON src.{_ident(column)} = dst."Id"').fetchone()
        relations.append({"relation": f"{source}.{column} -> {target}.Id", "filled": filled,
                          "matched": matched, "unmatched": filled - matched})
    pd.DataFrame(relations, columns=["relation", "filled", "matched", "unmatched"]).to_csv(
        out / "relations_report.csv", index=False)


def run(raw_dir: str | Path, out_dir: str | Path, tables: list[str] | None = None) -> dict[str, tuple[int, int]]:
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    counts, missing = {}, []
    for table in tables or TABLES:
        files = find_files(raw, table)
        if not files:
            missing.append(table)
            continue
        name = table.lower()
        counts[name] = clean_table(con, files, out / f"{name}_clean.parquet")
        log.info("%s: %d -> %d redova", table, *counts[name])
    if missing:
        log.warning("Nema arhiva za: %s", ", ".join(missing))
    if not counts:
        raise FileNotFoundError(f"U {raw} nema nijedne .jsonl.gz arhive.")
    quality_flags(con, out)
    reports(con, out, counts)
    con.close()
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out-dir", default="data/clean")
    ap.add_argument("--hf-repo", help="ako je zadano, arhive se prvo preuzmu u --raw-dir")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.hf_repo:
        download(args.hf_repo, Path(args.raw_dir))
    run(args.raw_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
