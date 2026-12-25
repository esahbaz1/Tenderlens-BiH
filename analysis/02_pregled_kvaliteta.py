"""Pregled i kvalitet tabela i karakteristika.

Izvezeno iz Colab notebooka bez izmjena logike (putanje /content). Zapis analize izvršene u Colabu; kao samostalna skripta nije testiran.
"""

# %%
import duckdb
import pandas as pd

FEATURE_FILE = "/content/tenderlens_clean_v1/procedure_features_v2.parquet"

df = con.execute(f"""
    SELECT *
    FROM read_parquet('{FEATURE_FILE}')
""").df()

print("=" * 70)
print("1. OSNOVNE INFORMACIJE")
print("=" * 70)
print(f"Broj redova: {len(df):,}")
print(f"Broj kolona: {len(df.columns):,}")
print(f"Zauzeće memorije: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\n" + "=" * 70)
print("2. STRUKTURA KOLONA")
print("=" * 70)

schema = pd.DataFrame({
    "Kolona": df.columns,
    "Tip podataka": [str(df[c].dtype) for c in df.columns],
    "Broj nedostajućih": [df[c].isna().sum() for c in df.columns],
    "Nedostajuće (%)": [
        round(df[c].isna().mean() * 100, 2) for c in df.columns
    ],
    "Broj različitih vrijednosti": [
        df[c].nunique(dropna=True) for c in df.columns
    ]
})

print(schema.to_string(index=False))

important_features = [
    "award_records",
    "total_award_value",
    "award_value_count",
    "avg_received_offers",
    "max_received_offers",
    "avg_acceptable_offers",
    "lot_count",
    "total_estimated_value",
    "lot_contract_count",
    "lot_contract_value",
    "termination_count",
    "auction_count",
    "auction_participation_count",
    "auction_supplier_group_count",
    "lot_subcriterion_count",
    "supplier_group_count",
    "supplier_group_member_count"
]

available_features = [
    c for c in important_features if c in df.columns
]

print("\n" + "=" * 70)
print("3. STATISTIKA VAŽNIH KARAKTERISTIKA")
print("=" * 70)

print(df[available_features].describe(
    percentiles=[0.01, 0.25, 0.50, 0.75, 0.95, 0.99]
).T.to_string())

financial_features = [
    "total_award_value",
    "total_estimated_value",
    "lot_contract_value"
]

print("\n" + "=" * 70)
print("4. PROVJERA FINANSIJSKIH VRIJEDNOSTI")
print("=" * 70)

for col in financial_features:
    if col in df.columns:
        values = df[col].dropna()
        print(f"\n{col}")
        print(f"  Nedostajuće: {df[col].isna().sum():,}")
        print(f"  Negativne vrijednosti: {(values < 0).sum():,}")
        print(f"  Nulte vrijednosti: {(values == 0).sum():,}")
        print(f"  Pozitivne vrijednosti: {(values > 0).sum():,}")

offer_features = [
    "avg_received_offers",
    "max_received_offers",
    "avg_acceptable_offers"
]

print("\n" + "=" * 70)
print("5. PROVJERA BROJA PONUDA")
print("=" * 70)

for col in offer_features:
    if col in df.columns:
        values = df[col].dropna()
        print(f"\n{col}")
        print(f"  Nedostajuće: {df[col].isna().sum():,}")
        print(f"  Negativne vrijednosti: {(values < 0).sum():,}")
        print(f"  Nulte vrijednosti: {(values == 0).sum():,}")

print("\n" + "=" * 70)
print("6. EKSTREMNE VRIJEDNOSTI")
print("=" * 70)

for col in financial_features + offer_features:
    if col in df.columns:
        print(f"\n{col}")
        print(df[col].quantile(
            [0.50, 0.90, 0.95, 0.99, 0.999]
        ).to_string())

print("\n" + "=" * 70)
print("7. PROVJERA IDENTIFIKATORA")
print("=" * 70)

print(f"Ukupno postupaka: {len(df):,}")
print(f"Jedinstvenih ID-jeva: {df['Id'].nunique():,}")
print(f"Nedostajućih ID-jeva: {df['Id'].isna().sum():,}")
print(f"Dupliranih ID-jeva: {df['Id'].duplicated().sum():,}")

REPORT_FILE = "/content/tenderlens_clean_v1/feature_quality_report.csv"
schema.to_csv(REPORT_FILE, index=False, encoding="utf-8-sig")

print("\n" + "=" * 70)
print("ANALIZA ZAVRŠENA")
print("=" * 70)
print(f"Izvještaj o kolonama sačuvan: {REPORT_FILE}")

# %%
from pathlib import Path

DATA_DIR = Path("/content/tenderlens_clean_v1")

def pq(table):
    return f"'{DATA_DIR / (table.lower() + '_clean.parquet')}'"

FEATURES = f"'{DATA_DIR / 'procedure_features_v2.parquet'}'"

print("=" * 75)
print("1. RASPODJELA POSTUPAKA PO STATUSU")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Status,
        COUNT(*) AS broj_postupaka,
        ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS procenat
    FROM read_parquet({FEATURES})
    GROUP BY Status
    ORDER BY broj_postupaka DESC
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("2. RASPODJELA POSTUPAKA PO TIPU")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Type,
        COUNT(*) AS broj_postupaka
    FROM read_parquet({FEATURES})
    GROUP BY Type
    ORDER BY broj_postupaka DESC
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("3. BROJ PONUDA PO STATUSU POSTUPKA")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Status,
        COUNT(*) AS ukupno_postupaka,
        COUNT(*) FILTER (
            WHERE award_records > 0
        ) AS postupci_sa_dodjelom,
        COUNT(*) FILTER (
            WHERE avg_received_offers = 0
        ) AS postupci_sa_nula_ponuda,
        COUNT(*) FILTER (
            WHERE avg_received_offers > 0
        ) AS postupci_sa_pozitivnim_brojem_ponuda,
        COUNT(*) FILTER (
            WHERE avg_received_offers IS NULL
        ) AS nedostaje_podatak_o_ponudama
    FROM read_parquet({FEATURES})
    GROUP BY Status
    ORDER BY ukupno_postupaka DESC
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("4. NAJVEĆE VRIJEDNOSTI BROJA PONUDA U AWARDS")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Id,
        ProcedureId,
        NumberOfReceivedOffers,
        NumberOfAcceptableOffers,
        Value,
        ContractDate
    FROM read_parquet({pq("Awards")})
    ORDER BY NumberOfReceivedOffers DESC NULLS LAST
    LIMIT 20
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("5. NAJVEĆE DODIJELJENE VRIJEDNOSTI")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Id,
        Number,
        Name,
        Status,
        Type,
        ContractType,
        ContractingAuthorityName,
        award_records,
        total_award_value,
        avg_received_offers,
        max_received_offers
    FROM read_parquet({FEATURES})
    ORDER BY total_award_value DESC NULLS LAST
    LIMIT 20
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("6. FINANSIJSKI PODACI PO STATUSU")
print("=" * 75)

print(con.execute(f"""
    SELECT
        Status,
        COUNT(*) AS ukupno,
        COUNT(*) FILTER (
            WHERE total_award_value IS NOT NULL
        ) AS ima_dodijeljenu_vrijednost,
        COUNT(*) FILTER (
            WHERE total_estimated_value IS NOT NULL
        ) AS ima_procijenjenu_vrijednost,
        COUNT(*) FILTER (
            WHERE lot_contract_value IS NOT NULL
        ) AS ima_vrijednost_ugovora_po_lotovima
    FROM read_parquet({FEATURES})
    GROUP BY Status
    ORDER BY ukupno DESC
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("DETALJNIJA PROVJERA ZAVRŠENA")
print("=" * 75)

# %%
from pathlib import Path
import pandas as pd

DATA_DIR = Path("/content/tenderlens_clean_v1")

def pq(table):
    return f"'{DATA_DIR / (table.lower() + '_clean.parquet')}'"

print("=" * 75)
print("1. STRUKTURA IZVORNE TABELE AWARDS")
print("=" * 75)

print(con.execute(f"""
    DESCRIBE SELECT *
    FROM read_parquet({pq("Awards")})
""").df().to_string(index=False))

print("\n" + "=" * 75)
print("2. AWARDS SA EKSTREMNIM VRIJEDNOSTIMA")
print("=" * 75)

extreme_awards = con.execute(f"""
    SELECT *
    FROM read_parquet({pq("Awards")})
    WHERE
        Value > 1000000000
        OR NumberOfReceivedOffers > 100
        OR NumberOfAcceptableOffers > 100
    ORDER BY Value DESC NULLS LAST
    LIMIT 30
""").df()

print(f"Broj prikazanih zapisa: {len(extreme_awards)}")

for i, row in extreme_awards.iterrows():
    print(f"\n--- ZAPIS {i + 1} ---")
    print(row.to_string())

print("\n" + "=" * 75)
print("3. POSTUPCI SA NAJVEĆIM BROJEM PONUDA")
print("=" * 75)

offer_details = con.execute(f"""
    SELECT
        a.Id AS AwardId,
        a.ProcedureId,
        a.Value,
        a.NumberOfReceivedOffers,
        a.NumberOfAcceptableOffers,
        a.ContractDate,
        p.Number AS ProcedureNumber,
        p.Name AS ProcedureName,
        p.Status,
        p.Type,
        p.ContractType,
        p.ContractingAuthorityName
    FROM read_parquet({pq("Awards")}) a
    LEFT JOIN read_parquet({pq("Procedures")}) p
        ON a.ProcedureId = p.Id
    WHERE a.NumberOfReceivedOffers > 30
    ORDER BY a.NumberOfReceivedOffers DESC
    LIMIT 30
""").df()

print(offer_details.to_string(index=False))

print("\n" + "=" * 75)
print("4. POREĐENJE AWARDS I LOTS ZA EKSTREMNE POSTUPKE")
print("=" * 75)

financial_comparison = con.execute(f"""
    WITH extreme_procedures AS (
        SELECT DISTINCT ProcedureId
        FROM read_parquet({pq("Awards")})
        WHERE Value > 100000000
    ),
    award_values AS (
        SELECT
            ProcedureId,
            COUNT(*) AS award_count,
            SUM(Value) AS total_award_value,
            MAX(Value) AS max_award_value
        FROM read_parquet({pq("Awards")})
        WHERE ProcedureId IN (
            SELECT ProcedureId FROM extreme_procedures
        )
        GROUP BY ProcedureId
    ),
    lot_values AS (
        SELECT
            ProcedureId,
            COUNT(*) AS lot_count,
            SUM(EstimatedValue) AS total_estimated_value,
            MAX(EstimatedValue) AS max_estimated_value
        FROM read_parquet({pq("Lots")})
        WHERE ProcedureId IN (
            SELECT ProcedureId FROM extreme_procedures
        )
        GROUP BY ProcedureId
    )
    SELECT
        p.Id AS ProcedureId,
        p.Number,
        p.Name,
        p.Type,
        p.Status,
        a.award_count,
        a.total_award_value,
        a.max_award_value,
        l.lot_count,
        l.total_estimated_value,
        l.max_estimated_value
    FROM extreme_procedures e
    JOIN read_parquet({pq("Procedures")}) p
        ON e.ProcedureId = p.Id
    LEFT JOIN award_values a
        ON p.Id = a.ProcedureId
    LEFT JOIN lot_values l
        ON p.Id = l.ProcedureId
    ORDER BY a.total_award_value DESC
    LIMIT 30
""").df()

print(financial_comparison.to_string(index=False))

print("\n" + "=" * 75)
print("PROVJERA IZVORNIH ZAPISA ZAVRŠENA")
print("=" * 75)

# %%
from pathlib import Path
import pandas as pd

DATA_DIR = Path("/content/tenderlens_clean_v1")

files = sorted(DATA_DIR.glob("*_clean.parquet"))

report = []

for file in files:
    table_name = file.stem.replace("_clean", "")

    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{file.as_posix()}')"
    ).fetchdf()

    columns = schema["column_name"].tolist()
    quoted_columns = [f'"{c.replace(chr(34), chr(34)*2)}"' for c in columns]

    missing_parts = [
        f"COUNT(*) FILTER (WHERE {col} IS NULL)"
        for col in quoted_columns
    ]

    missing_expression = " + ".join(missing_parts) if missing_parts else "0"

    if "Id" in columns:
        duplicate_expression = (
            'COUNT("Id") - COUNT(DISTINCT "Id")'
        )
    else:
        duplicate_expression = "NULL"

    query = f"""
        SELECT
            COUNT(*) AS total_rows,
            {missing_expression} AS missing_cells,
            {duplicate_expression} AS duplicate_ids
        FROM read_parquet('{file.as_posix()}')
    """

    result = con.execute(query).fetchone()

    total_rows = result[0]
    missing_cells = result[1] or 0
    duplicate_ids = result[2]

    total_cells = total_rows * len(columns)
    missing_percent = (
        (missing_cells / total_cells) * 100
        if total_cells > 0 else 0
    )

    report.append({
        "table": table_name,
        "total_rows": total_rows,
        "total_columns": len(columns),
        "missing_cells": missing_cells,
        "missing_percent": round(missing_percent, 4),
        "duplicate_ids": duplicate_ids
    })

report_df = pd.DataFrame(report)

report_df = report_df.sort_values(
    by="total_rows",
    ascending=False
).reset_index(drop=True)

parquet_path = DATA_DIR / "data_quality_report.parquet"
csv_path = DATA_DIR / "data_quality_report.csv"

report_df.to_parquet(parquet_path, index=False)
report_df.to_csv(csv_path, index=False)

print("=" * 90)
print("OBJEDINJENI IZVJEŠTAJ O KVALITETU PODATAKA")
print("=" * 90)

display(report_df)

print("\nUKUPNO:")
print(f"Broj tabela: {len(report_df):,}")
print(f"Ukupno redova: {report_df['total_rows'].sum():,}")
print(f"Ukupno kolona kroz sve tabele: {report_df['total_columns'].sum():,}")
print(f"Ukupno nedostajućih vrijednosti: {report_df['missing_cells'].sum():,}")

print("\nSAČUVANO:")
print(parquet_path)
print(csv_path)

print("\nNapomena: Izvorne očišćene tabele nisu mijenjane.")

# %%
from pathlib import Path
import pandas as pd

DATA_DIR = Path("/content/tenderlens_clean_v1")

important_tables = [
    "procedures",
    "awards",
    "lots",
    "suppliergroups",
    "suppliers",
    "terminations"
]

column_reports = []

for table in important_tables:
    file = DATA_DIR / f"{table}_clean.parquet"

    columns = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{file.as_posix()}')"
    ).fetchdf()["column_name"].tolist()

    expressions = []

    for col in columns:
        safe_col = '"' + col.replace('"', '""') + '"'
        expressions.append(
            f"""
            SELECT
                '{table}' AS table_name,
                '{col}' AS column_name,
                COUNT(*) AS total_rows,
                COUNT(*) FILTER (
                    WHERE {safe_col} IS NULL
                ) AS missing_values
            FROM read_parquet('{file.as_posix()}')
            """
        )

    query = " UNION ALL ".join(expressions)
    result = con.execute(query).fetchdf()

    result["missing_percent"] = (
        result["missing_values"] / result["total_rows"] * 100
    ).round(2)

    column_reports.append(result)

column_report_df = pd.concat(
    column_reports,
    ignore_index=True
)

column_report_df = column_report_df.sort_values(
    ["table_name", "missing_percent"],
    ascending=[True, False]
)

output = DATA_DIR / "column_quality_report.csv"
column_report_df.to_csv(output, index=False)

print("=" * 90)
print("NEDOSTAJUĆE VRIJEDNOSTI PO KOLONAMA")
print("=" * 90)

for table in important_tables:
    print(f"\n{'=' * 70}")
    print(f"TABELA: {table.upper()}")
    print("=" * 70)

    display(
        column_report_df[
            column_report_df["table_name"] == table
        ][["column_name", "total_rows", "missing_values", "missing_percent"]]
        .reset_index(drop=True)
    )

print("\nIzvještaj sačuvan:", output)

# %%
import pandas as pd
import numpy as np

DATA_DIR = Path("/content/tenderlens_clean_v1")
FEATURE_FILE = DATA_DIR / "procedure_model_features_v1.parquet"

df = pd.read_parquet(FEATURE_FILE)

numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numeric_report = []

for col in numeric_cols:
    series = df[col]

    numeric_report.append({
        "column": col,
        "missing_percent": round(series.isna().mean() * 100, 2),
        "unique_values": series.nunique(dropna=True),
        "minimum": series.min(),
        "median": series.median(),
        "maximum": series.max()
    })

numeric_report_df = pd.DataFrame(numeric_report)

categorical_report = []

for col in categorical_cols:
    series = df[col]

    categorical_report.append({
        "column": col,
        "missing_percent": round(series.isna().mean() * 100, 2),
        "unique_values": series.nunique(dropna=True),
        "most_common": series.mode(dropna=True).iloc[0]
            if not series.mode(dropna=True).empty else None
    })

categorical_report_df = pd.DataFrame(categorical_report)

print("=" * 80)
print("NUMERIČKE KARAKTERISTIKE")
print("=" * 80)
display(numeric_report_df)

print("\n" + "=" * 80)
print("KATEGORIJSKE I LOGIČKE KARAKTERISTIKE")
print("=" * 80)
display(categorical_report_df)

print("\nBroj redova:", len(df))
print("Broj kolona:", len(df.columns))

numeric_report_df.to_csv(
    DATA_DIR / "numeric_features_report.csv",
    index=False
)

categorical_report_df.to_csv(
    DATA_DIR / "categorical_features_report.csv",
    index=False
)

print("\nIzvještaji su sačuvani.")
