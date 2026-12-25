"""Pravi tabele za modeliranje iz očišćenih *_clean tabela (jedan red = jedan postupak).

PYTHONPATH=src python -m tenderlens.research.model_table --data-dir data/clean

Izlazi u --data-dir:
  procedure_features_v2.parquet         svi postupci + agregati iz povezanih tabela
  procedure_model_features_v1.parquet   kandidati za karakteristike (+ procedure_id, _missing, _log1p)
  procedure_model_features_v2.parquet   bez identifikatora, pomoćnih i konstantnih kolona
Postojeći fajlovi se ne prepisuju (osim s --overwrite).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

TABLES = [
    "auctionparticipations",
    "auctions",
    "awards",
    "lotcontracts",
    "lots",
    "lotsubcriterions",
    "procedures",
    "suppliergroups",
    "suppliergroupsupplierlinks",
    "suppliergroupunregisteredsupplierlinks",
    "terminations",
]

FEATURES_SQL = """
WITH

awards_agg AS (
    SELECT
        ProcedureId,
        COUNT(*) AS award_records,
        MAX(CAST(ProcedureType AS VARCHAR)) AS procedure_type,
        SUM(Value) AS total_award_value,
        COUNT(Value) AS award_value_count,
        AVG(NumberOfReceivedOffers) AS avg_received_offers,
        MAX(NumberOfReceivedOffers) AS max_received_offers,
        AVG(NumberOfAcceptableOffers) AS avg_acceptable_offers,
        MIN(ContractDate) AS first_contract_date,
        MAX(ContractDate) AS last_contract_date
    FROM read_parquet({awards})
    WHERE ProcedureId IS NOT NULL
    GROUP BY ProcedureId
),

lots_agg AS (
    SELECT
        ProcedureId,
        COUNT(*) AS lot_count,
        MAX(CAST(ProcedureType AS VARCHAR)) AS procedure_type,
        SUM(EstimatedValue) AS total_estimated_value,
        COUNT(EstimatedValue) AS estimated_value_count
    FROM read_parquet({lots})
    WHERE ProcedureId IS NOT NULL
    GROUP BY ProcedureId
),

lotcontracts_agg AS (
    SELECT
        ProcedureId,
        COUNT(*) AS lot_contract_count,
        SUM(Value) AS lot_contract_value
    FROM read_parquet({lotcontracts})
    WHERE ProcedureId IS NOT NULL
    GROUP BY ProcedureId
),

terminations_agg AS (
    SELECT
        ProcedureId,
        COUNT(*) AS termination_count,
        COUNT(DISTINCT TypeId) AS termination_type_count
    FROM read_parquet({terminations})
    WHERE ProcedureId IS NOT NULL
    GROUP BY ProcedureId
),

auctions_agg AS (
    SELECT
        a.ProcedureId,
        COUNT(DISTINCT a.Id) AS auction_count,
        COUNT(ap.Id) AS auction_participation_count,
        COUNT(DISTINCT ap.SupplierGroupId) AS auction_supplier_group_count
    FROM read_parquet({auctions}) a
    LEFT JOIN read_parquet({auctionparticipations}) ap
        ON a.Id = ap.AuctionId
    WHERE a.ProcedureId IS NOT NULL
    GROUP BY a.ProcedureId
),

lot_subcriteria_agg AS (
    SELECT
        ProcedureId,
        COUNT(*) AS lot_subcriterion_count
    FROM read_parquet({lotsubcriterions})
    WHERE ProcedureId IS NOT NULL
    GROUP BY ProcedureId
),

supplier_groups_base AS (
    SELECT
        sg.Id AS SupplierGroupId,
        COALESCE(sg.ProcedureId, l.ProcedureId) AS ProcedureId
    FROM read_parquet({suppliergroups}) sg
    LEFT JOIN read_parquet({lots}) l
        ON sg.LotId = l.Id
),

registered_members AS (
    SELECT
        sgb.ProcedureId,
        sgb.SupplierGroupId,
        CONCAT('S:', CAST(sgl.SupplierId AS VARCHAR)) AS MemberId
    FROM supplier_groups_base sgb
    JOIN read_parquet({suppliergroupsupplierlinks}) sgl
        ON sgb.SupplierGroupId = sgl.SupplierGroupId
    WHERE sgb.ProcedureId IS NOT NULL
      AND sgl.SupplierId IS NOT NULL
),

unregistered_members AS (
    SELECT
        sgb.ProcedureId,
        sgb.SupplierGroupId,
        CONCAT('U:', CAST(ugl.UnregisteredSupplierId AS VARCHAR)) AS MemberId
    FROM supplier_groups_base sgb
    JOIN read_parquet({suppliergroupunregisteredsupplierlinks}) ugl
        ON sgb.SupplierGroupId = ugl.SupplierGroupId
    WHERE sgb.ProcedureId IS NOT NULL
      AND ugl.UnregisteredSupplierId IS NOT NULL
),

all_members AS (
    SELECT * FROM registered_members
    UNION ALL
    SELECT * FROM unregistered_members
),

supplier_groups_agg AS (
    SELECT
        ProcedureId,
        COUNT(DISTINCT SupplierGroupId) AS supplier_group_count,
        COUNT(DISTINCT MemberId) AS supplier_group_member_count
    FROM all_members
    GROUP BY ProcedureId
)

SELECT
    p.*,

    COALESCE(a.award_records, 0) AS award_records,
    COALESCE(a.total_award_value, NULL) AS total_award_value,
    COALESCE(a.award_value_count, 0) AS award_value_count,
    a.avg_received_offers,
    a.max_received_offers,
    a.avg_acceptable_offers,
    a.first_contract_date,
    a.last_contract_date,

    COALESCE(a.procedure_type, l.procedure_type) AS ProcedureType,

    COALESCE(l.lot_count, 0) AS lot_count,
    l.total_estimated_value,
    COALESCE(l.estimated_value_count, 0) AS estimated_value_count,

    COALESCE(lc.lot_contract_count, 0) AS lot_contract_count,
    lc.lot_contract_value,

    COALESCE(t.termination_count, 0) AS termination_count,
    COALESCE(t.termination_type_count, 0) AS termination_type_count,

    COALESCE(au.auction_count, 0) AS auction_count,
    COALESCE(au.auction_participation_count, 0)
        AS auction_participation_count,
    COALESCE(au.auction_supplier_group_count, 0)
        AS auction_supplier_group_count,

    COALESCE(ls.lot_subcriterion_count, 0)
        AS lot_subcriterion_count,

    COALESCE(sg.supplier_group_count, 0)
        AS supplier_group_count,
    COALESCE(sg.supplier_group_member_count, 0)
        AS supplier_group_member_count

FROM read_parquet({procedures}) p

LEFT JOIN awards_agg a
    ON p.Id = a.ProcedureId

LEFT JOIN lots_agg l
    ON p.Id = l.ProcedureId

LEFT JOIN lotcontracts_agg lc
    ON p.Id = lc.ProcedureId

LEFT JOIN terminations_agg t
    ON p.Id = t.ProcedureId

LEFT JOIN auctions_agg au
    ON p.Id = au.ProcedureId

LEFT JOIN lot_subcriteria_agg ls
    ON p.Id = ls.ProcedureId

LEFT JOIN supplier_groups_agg sg
    ON p.Id = sg.ProcedureId
"""

CATEGORICAL = [
    "Type",
    "Status",
    "AwardType",
    "ContractType",
    "ContractCategoryId",
]
BOOLEAN = [
    "HasLots",
    "IsAuctionOnline",
    "IsJointProcurement",
    "IsMasterAgreement",
    "IsOnBehalfProcurement",
    "IsElectronicOffer",
    "HasComplaint",
]
NUMERIC = [
    "award_records",
    "award_value_count",
    "avg_received_offers",
    "max_received_offers",
    "avg_acceptable_offers",
    "lot_count",
    "estimated_value_count",
    "lot_contract_count",
    "termination_count",
    "termination_type_count",
    "auction_count",
    "auction_participation_count",
    "auction_supplier_group_count",
    "lot_subcriterion_count",
    "supplier_group_count",
    "supplier_group_member_count",
]
FINANCIAL = [
    "total_award_value",
    "total_estimated_value",
    "lot_contract_value",
]


def _lit(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _copy(con: duckdb.DuckDBPyConnection, query: str, path: Path) -> None:
    con.execute(f"COPY ({query}) TO {_lit(path)} (FORMAT PARQUET, COMPRESSION ZSTD)")


def build_features(con: duckdb.DuckDBPyConnection, data: Path, out: Path) -> None:
    files = {t: data / f"{t}_clean.parquet" for t in TABLES}
    missing = [p.name for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Nedostaju tabele: {missing}")
    sources = {t: _lit(p) for t, p in files.items()}
    _copy(con, FEATURES_SQL.format(**sources), out)


def build_candidates(con: duckdb.DuckDBPyConnection, source: Path, out: Path) -> None:
    src = f"read_parquet({_lit(source)})"
    have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
    parts = ['"Id" AS procedure_id']
    parts += [f'"{c}"' for c in CATEGORICAL + BOOLEAN + NUMERIC if c in have]
    for c in (c for c in FINANCIAL if c in have):
        parts += [f'"{c}"',
                  f'CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END AS {c}_missing',
                  f'CASE WHEN "{c}" >= 0 THEN LN(1 + "{c}") ELSE NULL END AS {c}_log1p']
    _copy(con, f"SELECT {', '.join(parts)} FROM {src}", out)


def build_model_set(source: Path, out: Path) -> None:
    df = pd.read_parquet(source)
    exclude = {"procedure_id", "IsElectronicOffer", "HasComplaint"}
    if {"award_records", "award_value_count"} <= set(df) and df["award_records"].equals(df["award_value_count"]):
        exclude.add("award_value_count")
    if "ContractCategoryId" in df:
        df["ContractCategoryId"] = df["ContractCategoryId"].astype("string")
    exclude |= {c for c in df.columns if c != "procedure_id" and df[c].nunique(dropna=False) <= 1}
    model = df.drop(columns=list(exclude), errors="ignore")
    print("Izostavljene kolone:", sorted(exclude))
    model.to_parquet(out, index=False, compression="zstd")


def build(data_dir: str | Path, overwrite: bool = False) -> None:
    data = Path(data_dir)
    features = data / "procedure_features_v2.parquet"
    v1 = data / "procedure_model_features_v1.parquet"
    v2 = data / "procedure_model_features_v2.parquet"
    con = duckdb.connect()
    steps = [(features, lambda: build_features(con, data, features)),
             (v1, lambda: build_candidates(con, features, v1)),
             (v2, lambda: build_model_set(v1, v2))]
    for path, step in steps:
        if path.exists() and not overwrite:
            print("Postoji, preskačem:", path.name)
            continue
        step()
        print("Sačuvano:", path.name)
    con.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    build(args.data_dir, args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
