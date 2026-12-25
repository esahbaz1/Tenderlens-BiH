"""Preuzimanje, priprema parquet tabela i provjera veza.

Izvezeno iz Colab notebooka bez izmjena logike (putanje /content). Zapis analize izvršene u Colabu; kao samostalna skripta nije testiran.
"""

# %%

import os
from pathlib import Path
import duckdb
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"
OUTPUT_DIR = Path("/content/tenderlens_clean_v1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

api = HfApi()
repo_files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    token=True
)

folders = {
    "procedures": "data/Procedures_full_all_v2/",
    "awards": "data/Awards_full_2020_v1/",
    "lots": "data/Lots_full_2020_v3/"
}

selected_files = {}

for table, folder in folders.items():
    selected_files[table] = [
        f for f in repo_files
        if f.startswith(folder) and f.endswith(".jsonl.gz")
    ]

    if not selected_files[table]:
        raise RuntimeError(f"Nisu pronađeni JSONL.GZ fajlovi za {table}")

    print(f"{table}: {len(selected_files[table])} arhiva")

local_files = {}

for table, filenames in selected_files.items():
    local_files[table] = []

    print(f"\nPreuzimanje: {table}")

    for i, filename in enumerate(sorted(filenames), 1):
        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            token=True
        )
        local_files[table].append(path)

        if i % 10 == 0 or i == len(filenames):
            print(f"  Preuzeto: {i}/{len(filenames)}")

print("\nPreuzimanje završeno.")

con = duckdb.connect()

def sql_file_list(paths):
    return "[" + ", ".join(
        "'" + p.replace("\\", "/").replace("'", "''") + "'"
        for p in paths
    ) + "]"

for table, paths in local_files.items():
    query = f"""
        CREATE OR REPLACE VIEW {table}_raw AS
        SELECT *
        FROM read_json_auto(
            {sql_file_list(paths)},
            format = 'newline_delimited',
            union_by_name = true
        )
    """
    con.execute(query)

    count = con.execute(
        f"SELECT COUNT(*) FROM {table}_raw"
    ).fetchone()[0]

    print(f"{table}: {count:,} učitanih zapisa")

def clean_view(table):
    description = con.execute(
        f"DESCRIBE SELECT * FROM {table}_raw"
    ).fetchall()

    expressions = []

    for row in description:
        column = row[0]
        data_type = row[1]
        quoted = '"' + column.replace('"', '""') + '"'

        if data_type.upper() == "VARCHAR":
            expressions.append(
                f"NULLIF(TRIM({quoted}), '') AS {quoted}"
            )
        else:
            expressions.append(quoted)

    projection = ",\n".join(expressions)

    con.execute(f"""
        CREATE OR REPLACE VIEW {table}_clean AS
        SELECT {projection}
        FROM {table}_raw
    """)

for table in ["procedures", "awards", "lots"]:
    clean_view(table)

for table in ["procedures", "awards", "lots"]:
    output_path = OUTPUT_DIR / f"{table}_clean.parquet"

    con.execute(f"""
        COPY (SELECT * FROM {table}_clean)
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    print(f"Sačuvano: {output_path.name}")

print("\nOsnovno čišćenje završeno.")

# %%

from huggingface_hub import HfApi
from collections import defaultdict

REPO_ID = "IPMIS/tenderlens_bih"

api = HfApi()
repo_files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    token=True
)

folders = defaultdict(list)

for filename in repo_files:
    parts = filename.split("/")

    if (
        len(parts) >= 3
        and parts[0] == "data"
        and filename.endswith(".jsonl.gz")
    ):
        folder = parts[1]
        folders[folder].append(filename)

print("=" * 75)
print("PREGLED DOSTUPNIH TABELA I VERZIJA")
print("=" * 75)

for folder in sorted(folders):
    print(f"{folder:<55} {len(folders[folder]):>4} arhiva")

print("\nUkupno različitih foldera:", len(folders))
print(
    "Ukupno JSONL.GZ arhiva:",
    sum(len(files) for files in folders.values())
)

# %%

import duckdb
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"
OUTPUT_DIR = Path("/content/tenderlens_clean_v1")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if "con" not in globals():
    con = duckdb.connect()

api = HfApi()
repo_files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
    token=True
)

canonical_folders = [
    "AdministrativeUnits_full_2020_v1",
    "AuctionParticipations_full_2020_v1",
    "Auctions_full_2020_v1",
    "Awards_full_2020_v1",
    "BusinessSizeCategories_full_2020_v1",
    "Cities_full_2020_v1",
    "ContractCategories_full_2020_v1",
    "ContractSubcategories_full_2020_v1",
    "ContractingAuthorities_full_2020_v1",
    "ContractingAuthorityActivityTypes_full_2020_v1",
    "Countries_full_2020_v1",
    "CpvCodes_full_2020_v1",
    "ExAnteNotices_full_2020_v1",
    "Exemptions_full_2020_v1",
    "FundingSources_full_2020_v1",
    "LotContracts_full_2020_v1",
    "LotSubcriterions_full_2020_v1",
    "Lots_full_2020_v3",
    "Procedures_full_all_v2",
    "ProcurementPlans_full_2020_v1",
    "RegulationQuotes_full_2020_v1",
    "Regulations_full_2020_v1",
    "StandaloneExAnteNoticeAwards_full_2020_v1",
    "StandaloneExAnteNotices_full_2020_v1",
    "SupplierActivityTypeLinks_full_2020_v1",
    "SupplierActivityTypes_full_2020_v1",
    "SupplierGroupSupplierLinks_full_2020_v1",
    "SupplierGroupUnregisteredSupplierLinks_full_2020_v1",
    "SupplierGroups_full_2020_v2",
    "Suppliers_full_2020_v1",
    "TerminationNotices_full_2020_v1",
    "TerminationTypes_full_2020_v1",
    "Terminations_full_2020_v1",
    "UnregisteredSuppliers_full_2020_v1"
]

special_names = {
    "Awards_full_2020_v1": "awards",
    "Lots_full_2020_v3": "lots",
    "Procedures_full_all_v2": "procedures",
    "SupplierGroups_full_2020_v2": "SupplierGroups"
}

def get_table_name(folder):
    if folder in special_names:
        return special_names[folder]
    return folder.removesuffix("_full_2020_v1")

def make_file_list(paths):
    return "[" + ", ".join(
        "'" + p.replace("\\", "/").replace("'", "''") + "'"
        for p in paths
    ) + "]"

results = []

for index, folder in enumerate(canonical_folders, 1):

    table_name = get_table_name(folder)
    output_path = OUTPUT_DIR / f"{table_name.lower()}_clean.parquet"

    print(f"\n[{index}/{len(canonical_folders)}] {table_name}")

    if output_path.exists():
        count = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{output_path.as_posix()}')"
        ).fetchone()[0]

        print(f"  Već postoji — preskačem. Zapisa: {count:,}")
        results.append((table_name, count, "POSTOJEĆA"))
        continue

    prefix = f"data/{folder}/"

    filenames = sorted([
        f for f in repo_files
        if f.startswith(prefix) and f.endswith(".jsonl.gz")
    ])

    if not filenames:
        print("  GREŠKA: Nisu pronađene arhive.")
        results.append((table_name, 0, "NEDOSTAJE"))
        continue

    print(f"  Arhiva: {len(filenames)}")

    local_paths = []

    for i, filename in enumerate(filenames, 1):
        path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=filename,
            token=True
        )
        local_paths.append(path)

        if i % 10 == 0 or i == len(filenames):
            print(f"  Preuzeto: {i}/{len(filenames)}")

    view_name = f"raw_{table_name.lower()}"

    con.execute(f"""
        CREATE OR REPLACE VIEW "{view_name}" AS
        SELECT *
        FROM read_json_auto(
            {make_file_list(local_paths)},
            format = 'newline_delimited',
            union_by_name = true
        )
    """)

    columns = con.execute(
        f'DESCRIBE SELECT * FROM "{view_name}"'
    ).fetchall()

    expressions = []

    for column in columns:
        name = column[0]
        dtype = column[1]
        quoted = '"' + name.replace('"', '""') + '"'

        if dtype.upper() == "VARCHAR":
            expressions.append(
                f'NULLIF(TRIM({quoted}), \'\') AS {quoted}'
            )
        else:
            expressions.append(quoted)

    projection = ",\n".join(expressions)

    con.execute(f"""
        COPY (
            SELECT {projection}
            FROM "{view_name}"
        )
        TO '{output_path.as_posix()}'
        (FORMAT PARQUET, COMPRESSION ZSTD)
    """)

    count = con.execute(
        f"SELECT COUNT(*) FROM read_parquet('{output_path.as_posix()}')"
    ).fetchone()[0]

    print(f"  Sačuvano: {count:,} zapisa")
    results.append((table_name, count, "ZAVRŠENO"))

print("\n" + "=" * 70)
print("PREGLED PRIPREMLJENIH TABELA")
print("=" * 70)

for name, count, status in results:
    print(f"{name:<48} {count:>12,}  {status}")

print("\nBroj obrađenih tabela:", len(results))
print("Folder:", OUTPUT_DIR)

# %%

from pathlib import Path

DATA_DIR = Path("/content/tenderlens_clean_v1")

parquet_files = sorted(DATA_DIR.glob("*_clean.parquet"))

print("Broj Parquet tabela:", len(parquet_files))

keywords = [
    "id", "procedure", "lot", "supplier",
    "authority", "contract", "group",
    "auction", "notice", "date", "value",
    "number", "status"
]

schema_catalog = {}

for file in parquet_files:
    table = file.stem.replace("_clean", "")

    schema = con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{file.as_posix()}')"
    ).fetchall()

    relevant = [
        (column[0], column[1])
        for column in schema
        if any(word in column[0].lower() for word in keywords)
    ]

    schema_catalog[table] = relevant

    print(f"\n{'=' * 65}")
    print(f"TABELA: {table} | Ukupno kolona: {len(schema)}")
    print("-" * 65)

    for name, dtype in relevant:
        print(f"{name:<48} {dtype}")

print("\nPregled završen.")

# %%

from pathlib import Path
import pandas as pd
import duckdb

DATA_DIR = Path("/content/tenderlens_clean_v1")

if "con" not in globals():
    con = duckdb.connect()

relations = [
    ("auctions", "LotId", "lots"),
    ("auctions", "ProcedureId", "procedures"),
    ("auctionparticipations", "AuctionId", "auctions"),
    ("auctionparticipations", "SupplierGroupId", "suppliergroups"),

    ("lotsubcriterions", "LotId", "lots"),

    ("suppliergroups", "LotId", "lots"),
    ("suppliergroups", "ProcedureId", "procedures"),
    ("suppliergroups", "ExemptionId", "exemptions"),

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

    ("terminations", "ProcedureId", "procedures"),
    ("terminations", "TypeId", "terminationtypes"),

    ("regulationquotes", "RegulationId", "regulations"),
    ("contractsubcategories", "CategoryId", "contractcategories"),

    ("administrativeunits", "HigherUnitId", "administrativeunits"),
    ("administrativeunits", "CountryId", "countries"),
    ("cities", "CountryId", "countries"),

    ("cpvcodes", "RootId", "cpvcodes"),
]

results = []

for source, source_col, target in relations:

    source_path = DATA_DIR / f"{source}_clean.parquet"
    target_path = DATA_DIR / f"{target}_clean.parquet"

    if not source_path.exists() or not target_path.exists():
        print(f"Preskočeno: {source}.{source_col} -> {target}")
        continue

    s = source_path.as_posix()
    t = target_path.as_posix()

    query = f"""
        SELECT
            COUNT(*) FILTER (
                WHERE src."{source_col}" IS NOT NULL
            ) AS nonnull_count,

            COUNT(*) FILTER (
                WHERE src."{source_col}" IS NOT NULL
                  AND dst."Id" IS NOT NULL
            ) AS matched_count

        FROM read_parquet('{s}') src
        LEFT JOIN read_parquet('{t}') dst
          ON src."{source_col}" = dst."Id"
    """

    nonnull_count, matched_count = con.execute(query).fetchone()

    missing_count = nonnull_count - matched_count

    percentage = (
        round(matched_count / nonnull_count * 100, 2)
        if nonnull_count else None
    )

    results.append({
        "Veza": f"{source}.{source_col} -> {target}.Id",
        "Popunjeno": nonnull_count,
        "Povezano": matched_count,
        "Nepovezano": missing_count,
        "Uspjesnost_%": percentage
    })

report = pd.DataFrame(results)

pd.set_option("display.max_rows", None)
pd.set_option("display.max_colwidth", 65)

display(report)

print("\nBroj provjerenih veza:", len(report))
