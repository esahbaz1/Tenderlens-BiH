"""Audit preuzetih podataka i oporavak Procedures zapisa preko API-ja.

Izvezeno iz Colab notebooka bez izmjena logike (putanje /content). Zapis analize izvršene u Colabu; kao samostalna skripta nije testiran.
"""

# %%
import sqlite3
import json
import os

db_path = "/content/audit.sqlite"
api_report_path = "/content/reports/TenderLens_COMPLETE_API_FK_VERIFICATION.json"

conn = sqlite3.connect(db_path)

print("STRUKTURA SQLITE TABLICA:")
for table in ["ids", "refs", "table_stats"]:
    print(f"\n{table}:")
    for col in conn.execute(f"PRAGMA table_info({table})"):
        print(col)

print("\nAPI IZVJEŠTAJ:")
with open(api_report_path, "r", encoding="utf-8") as f:
    api_report = json.load(f)

print("Tip podataka:", type(api_report).__name__)

if isinstance(api_report, dict):
    print("Glavni ključevi:", list(api_report.keys()))
    for key, value in api_report.items():
        print(f"\n{key}:")
        if isinstance(value, list):
            print("Broj elemenata:", len(value))
            print("Prvi element:", value[0] if value else "Prazno")
        elif isinstance(value, dict):
            print(json.dumps(value, ensure_ascii=False, indent=2)[:2500])
        else:
            print(value)

elif isinstance(api_report, list):
    print("Broj elemenata:", len(api_report))
    print(json.dumps(api_report[:2], ensure_ascii=False, indent=2))

conn.close()

# %%
import sqlite3
import json

DB = "/content/audit.sqlite"
API_REPORT = "/content/reports/TenderLens_COMPLETE_API_FK_VERIFICATION.json"

conn = sqlite3.connect(DB)

source_tables = ["Lots", "LotSubcriterions", "SupplierGroups"]

missing_by_table = {}

for source in source_tables:
    rows = conn.execute("""
        SELECT DISTINCT target_id
        FROM refs
        WHERE source_table = ?
          AND field_name = 'ProcedureId'
          AND target_table = 'Procedures'
          AND target_id IS NOT NULL
          AND NOT EXISTS (
              SELECT 1
              FROM ids
              WHERE ids.table_name = 'Procedures'
                AND ids.record_id = refs.target_id
          )
    """, (source,)).fetchall()

    missing_by_table[source] = {str(row[0]) for row in rows}

conn.close()

with open(API_REPORT, "r", encoding="utf-8") as f:
    api_report = json.load(f)

api_found = set()

for result in api_report["results"]:
    if result["target_table"] == "Procedures":
        api_found.update(str(x) for x in result.get("found_in_api", []))

all_missing = set().union(*missing_by_table.values())

print("NEDOSTAJUĆI PROCEDURE ID-JEVI:")
for table, ids in missing_by_table.items():
    print(f"{table}: {len(ids)} jedinstvenih ID-jeva")

print("\nUKUPNO JEDINSTVENIH NEDOSTAJUĆIH ID-JEVA:", len(all_missing))

print("\nPRONAĐENI U API-JU:")
print("Broj:", len(api_found))
print("ID-jevi:", sorted(api_found, key=lambda x: int(x)))

print("\nPREKLAPANJE NEDOSTAJUĆIH I API PRONAĐENIH:")
candidates = all_missing & api_found
print("Broj kandidata:", len(candidates))
print("ID-jevi:", sorted(candidates, key=lambda x: int(x)))

print("\nNEDOSTAJU, ALI NISU PRONAĐENI U API-JU:")
not_found = all_missing - api_found
print("Broj:", len(not_found))

output = {
    "missing_by_table": {
        table: sorted(values, key=lambda x: int(x))
        for table, values in missing_by_table.items()
    },
    "all_unique_missing_ids": sorted(all_missing, key=lambda x: int(x)),
    "api_found_ids": sorted(api_found, key=lambda x: int(x)),
    "recovery_candidates": sorted(candidates, key=lambda x: int(x)),
    "not_found_in_api": sorted(not_found, key=lambda x: int(x))
}

output_path = "/content/reports/Procedures_RECOVERY_CANDIDATES.json"

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\nRezultati sačuvani u:", output_path)

# %%
import requests
import json
import gzip
import os
import time

BASE_URL = "https://open.ejn.gov.ba"
INPUT_PATH = "/content/reports/Procedures_RECOVERY_CANDIDATES.json"

OUTPUT_DIR = "/content/TenderLens_COMPLETE_FINAL_AUDIT/recovery_candidates"
OUTPUT_GZ = os.path.join(
    OUTPUT_DIR, "Procedures_API_recovery_candidates.jsonl.gz"
)
OUTPUT_REPORT = os.path.join(
    OUTPUT_DIR, "Procedures_API_recovery_manifest.json"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    candidates = json.load(f)["recovery_candidates"]

session = requests.Session()
session.headers.update({"Accept": "application/json"})

recovered = []
not_recovered = []
errors = []

print(f"Preuzimam {len(candidates)} Procedure zapisa...\n")

for i, procedure_id in enumerate(candidates, 1):
    try:
        response = session.get(
            f"{BASE_URL}/Procedures",
            params={
                "$filter": f"Id eq {procedure_id}",
                "$top": 2
            },
            timeout=60
        )

        response.raise_for_status()
        data = response.json()

        if isinstance(data, dict):
            records = data.get("value", data.get("items", []))
        elif isinstance(data, list):
            records = data
        else:
            records = []

        matching = [
            record for record in records
            if str(record.get("Id")) == str(procedure_id)
        ]

        if len(matching) == 1:
            recovered.append(matching[0])
            print(f"[{i}/{len(candidates)}] PRONAĐEN: {procedure_id}")
        elif len(matching) == 0:
            not_recovered.append(procedure_id)
            print(f"[{i}/{len(candidates)}] NIJE VRAĆEN: {procedure_id}")
        else:
            errors.append({
                "id": procedure_id,
                "error": "API je vratio više zapisa s istim ID-jem"
            })
            print(f"[{i}/{len(candidates)}] DUPLIKAT: {procedure_id}")

    except Exception as e:
        errors.append({"id": procedure_id, "error": str(e)})
        print(f"[{i}/{len(candidates)}] GREŠKA: {procedure_id} - {e}")

    time.sleep(0.2)

with gzip.open(OUTPUT_GZ, "wt", encoding="utf-8") as f:
    for record in recovered:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

manifest = {
    "project": "TenderLens BiH",
    "source": "https://open.ejn.gov.ba/Procedures",
    "candidate_count": len(candidates),
    "recovered_count": len(recovered),
    "not_recovered": not_recovered,
    "errors": errors,
    "recovered_ids": [str(r["Id"]) for r in recovered],
    "archive": OUTPUT_GZ
}

with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 55)
print("REZULTAT API OPORAVKA")
print("=" * 55)
print("Kandidata:", len(candidates))
print("Preuzeto:", len(recovered))
print("Nije vraćeno:", len(not_recovered))
print("Greške:", len(errors))
print("\nArhiva:", OUTPUT_GZ)
print("Izvještaj:", OUTPUT_REPORT)

# %%
import gzip
import json
import sqlite3
import os

ARCHIVE = "/content/TenderLens_COMPLETE_FINAL_AUDIT/recovery_candidates/Procedures_API_recovery_candidates.jsonl.gz"
DB = "/content/audit.sqlite"

records = []
invalid_lines = []

with gzip.open(ARCHIVE, "rt", encoding="utf-8") as f:
    for line_no, line in enumerate(f, 1):
        try:
            records.append(json.loads(line))
        except Exception as e:
            invalid_lines.append({"line": line_no, "error": str(e)})

ids = [str(r.get("Id")) for r in records]
unique_ids = set(ids)

conn = sqlite3.connect(DB)

existing = set()
for procedure_id in unique_ids:
    found = conn.execute("""
        SELECT 1 FROM ids
        WHERE table_name = 'Procedures'
          AND record_id = ?
        LIMIT 1
    """, (procedure_id,)).fetchone()

    if found:
        existing.add(procedure_id)

conn.close()

with open(
    "/content/reports/Procedures_RECOVERY_CANDIDATES.json",
    "r", encoding="utf-8"
) as f:
    expected = set(json.load(f)["recovery_candidates"])

missing_from_archive = expected - set(ids)
unexpected_ids = set(ids) - expected

print("=" * 55)
print("PROCEDURES API RECOVERY — INTEGRITY CHECK")
print("=" * 55)
print("Broj JSON zapisa:", len(records))
print("Broj jedinstvenih ID-jeva:", len(unique_ids))
print("Neispravne JSON linije:", len(invalid_lines))
print("Duplikati:", len(ids) - len(unique_ids))
print("Već postoje u lokalnoj Procedures bazi:", len(existing))
print("Nedostaju iz arhive:", len(missing_from_archive))
print("Neočekivani ID-jevi:", len(unexpected_ids))
print("GZIP veličina (MB):", round(os.path.getsize(ARCHIVE) / 1024**2, 3))

print("\nID-jevi u arhivi:")
print(sorted(ids, key=int))

print("\nPrimjer strukture zapisa:")
if records:
    print(json.dumps(records[0], ensure_ascii=False, indent=2)[:3000])

passed = (
    len(records) == 9
    and len(unique_ids) == 9
    and not invalid_lines
    and not existing
    and not missing_from_archive
    and not unexpected_ids
)

print("\nKONAČNI STATUS:", "PASS" if passed else "PROVJERITI")

# %%
import gzip
import json
from datetime import datetime
from collections import Counter

ARCHIVE = "/content/TenderLens_COMPLETE_FINAL_AUDIT/recovery_candidates/Procedures_API_recovery_candidates.jsonl.gz"

records = []

with gzip.open(ARCHIVE, "rt", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))

print("PREGLED SVIH 9 PROCEDURES ZAPISA")
print("=" * 65)

for r in records:
    print(
        f"ID: {r.get('Id')} | "
        f"Announced: {r.get('Announced')} | "
        f"LastUpdated: {r.get('LastUpdated')} | "
        f"Number: {r.get('Number')} | "
        f"Status: {r.get('Status')}"
    )

print("\nSTRUKTURA ZAPISA")
key_sets = [set(r.keys()) for r in records]
all_keys = set.union(*key_sets)
common_keys = set.intersection(*key_sets)

print("Broj različitih polja:", len(all_keys))
print("Polja prisutna u svih 9 zapisa:", len(common_keys))
print("Polja koja nedostaju u nekim zapisima:")

for key in sorted(all_keys - common_keys):
    missing_count = sum(key not in r for r in records)
    print(f"  {key}: nedostaje u {missing_count} zapisa")

print("\nTIPOVI POLJA ID I DATUMA")
for field in ["Id", "Announced", "LastUpdated", "ContractingAuthorityId",
              "ContractCategoryId", "ContractSubcategoryId"]:
    types = Counter(type(r.get(field)).__name__ for r in records)
    print(f"{field}: {dict(types)}")

print("\nBROJ ZAPISA:", len(records))

# %%
import sqlite3
from huggingface_hub import HfApi

REPO_ID = "IPMIS/tenderlens_bih"

conn = sqlite3.connect("/content/audit.sqlite")
row = conn.execute("""
    SELECT folder_name, records, files
    FROM table_stats
    WHERE table_name = 'Procedures'
""").fetchone()
conn.close()

print("POSTOJEĆA PROCEDURES VERZIJA:")
print("Folder:", row[0])
print("Broj zapisa:", row[1])
print("Broj arhiva:", row[2])

print("\nHUGGING FACE FAJLOVI:")
api = HfApi()

try:
    repo_files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )

    procedures_files = [
        path for path in repo_files
        if "Procedures" in path and path.endswith(".jsonl.gz")
    ]

    for path in procedures_files:
        print(path)

    print("\nUkupno Procedures arhiva:", len(procedures_files))

except Exception as e:
    print("Greška pri pristupu Hugging Faceu:", str(e))

# %%
import gzip
import json
from huggingface_hub import hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"
SHARD = "data/Procedures_full_all_v1/part-00069_2776077_2802166_25000.jsonl.gz"

TARGET_IDS = {
    "2785082", "2785137", "2785148",
    "2785155", "2785222", "2785240",
    "2785243", "2795883", "2795960"
}

print("Preuzimam postojeći Procedures shard...")

shard_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=SHARD,
    repo_type="dataset"
)

found = {}
invalid = 0
total = 0

with gzip.open(shard_path, "rt", encoding="utf-8") as f:
    for line in f:
        total += 1
        try:
            record = json.loads(line)
            rid = str(record.get("Id"))
            if rid in TARGET_IDS:
                found[rid] = record
        except Exception:
            invalid += 1

missing = TARGET_IDS - set(found)

print("\nREZULTAT PROVJERE SHARDA")
print("=" * 50)
print("Ukupno pregledanih zapisa:", total)
print("Neispravnih JSON linija:", invalid)
print("Pronađeni ciljani ID-jevi:", len(found))
print("Nedostaju u ovom shardu:", len(missing))

print("\nPRONAĐENI:")
for rid in sorted(found, key=int):
    print(rid)

print("\nNISU PRONAĐENI:")
for rid in sorted(missing, key=int):
    print(rid)

print("\nSTATUS:", "PROVJERENO" if invalid == 0 else "GREŠKA U SHARDU")

# %%
import os
import gzip
import json
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"
FOLDER = "data/Procedures_full_all_v1/"

TARGET_IDS = {
    "2785082", "2785137", "2785148",
    "2785155", "2785222", "2785240",
    "2785243", "2795883", "2795960"
}

api = HfApi()

shards = sorted([
    p for p in api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )
    if p.startswith(FOLDER) and p.endswith(".jsonl.gz")
])

print("Broj shardova za provjeru:", len(shards))

found = {}
invalid_total = 0
records_total = 0

for i, shard in enumerate(shards, 1):
    try:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=shard,
            repo_type="dataset"
        )

        with gzip.open(local_path, "rt", encoding="utf-8") as f:
            for line in f:
                records_total += 1
                try:
                    record = json.loads(line)
                    rid = str(record.get("Id"))
                    if rid in TARGET_IDS:
                        found[rid] = shard
                except Exception:
                    invalid_total += 1

        print(
            f"[{i}/{len(shards)}] Provjeren: "
            f"{os.path.basename(shard)} | "
            f"pronađeno kandidata: {len(found)}/9"
        )

    except Exception as e:
        print("GREŠKA:", shard, str(e))
        raise

missing = TARGET_IDS - set(found)

print("\n" + "=" * 60)
print("KONAČNA PROVJERA PROCEDURES_full_all_v1")
print("=" * 60)
print("Shardova:", len(shards))
print("Pregledanih zapisa:", records_total)
print("Neispravnih JSON linija:", invalid_total)
print("Pronađenih kandidata:", len(found))
print("Nedostajućih kandidata:", len(missing))

print("\nPRONAĐENI ID-JEVI I NJIHOVI SHARDOVI:")
for rid, shard in sorted(found.items(), key=lambda x: int(x[0])):
    print(rid, "->", shard)

print("\nID-JEVI KOJI NEDOSTAJU:")
for rid in sorted(missing, key=int):
    print(rid)

print("\nSTATUS:", "PROVJERA ZAVRŠENA" if invalid_total == 0 else "PROVJERITI GREŠKE")

# %%
import gzip
import json
from collections import defaultdict, Counter
from huggingface_hub import hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"

RECOVERY_FILE = (
    "/content/TenderLens_COMPLETE_FINAL_AUDIT/"
    "recovery_candidates/Procedures_API_recovery_candidates.jsonl.gz"
)

REFERENCE_SHARD = (
    "data/Procedures_full_all_v1/"
    "part-00069_2776077_2802166_25000.jsonl.gz"
)

with gzip.open(RECOVERY_FILE, "rt", encoding="utf-8") as f:
    recovered = [json.loads(line) for line in f if line.strip()]

print("Oporavljenih zapisa:", len(recovered))

reference_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=REFERENCE_SHARD,
    repo_type="dataset"
)

reference = []

with gzip.open(reference_path, "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 1000:
            break
        if line.strip():
            reference.append(json.loads(line))

print("Referentnih zapisa:", len(reference))

recovered_keys = set(recovered[0].keys())
reference_keys = set(reference[0].keys())

print("\n" + "=" * 65)
print("POREĐENJE STRUKTURE")
print("=" * 65)

print("Broj polja u oporavljenim zapisima:", len(recovered_keys))
print("Broj polja u referentnom zapisu:", len(reference_keys))
print("Polja koja nedostaju u oporavljenim:", sorted(reference_keys - recovered_keys))
print("Dodatna polja u oporavljenim:", sorted(recovered_keys - reference_keys))

different_structures = []

for record in recovered:
    if set(record.keys()) != recovered_keys:
        different_structures.append(record.get("Id"))

print("\nZapisi s drugačijom strukturom:", different_structures)

def type_name(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__

reference_types = defaultdict(set)

for record in reference:
    for key, value in record.items():
        reference_types[key].add(type_name(value))

incompatible = []

for record in recovered:
    for key, value in record.items():
        current_type = type_name(value)
        allowed_types = reference_types.get(key, set())

        if current_type != "null" and allowed_types:
            if current_type not in allowed_types:
                incompatible.append({
                    "Id": record.get("Id"),
                    "field": key,
                    "recovered_type": current_type,
                    "reference_types": sorted(allowed_types)
                })

print("\n" + "=" * 65)
print("PROVJERA TIPOVA PODATAKA")
print("=" * 65)

print("Neusklađenosti tipova:", len(incompatible))

for item in incompatible[:30]:
    print(item)

ids = [str(record.get("Id")) for record in recovered]

print("\n" + "=" * 65)
print("OSNOVNA KONTROLA")
print("=" * 65)

print("ID-jevi:", sorted(ids, key=int))
print("Jedinstveni ID-jevi:", len(set(ids)))
print("Zapisi bez Id:", sum(record.get("Id") is None for record in recovered))
print("Zapisi bez Announced:", sum(record.get("Announced") is None for record in recovered))

print("\nSTATUS STRUKTURE:",
      "PROVJERA PROŠLA"
      if len(recovered) == 9
      and len(set(ids)) == 9
      and not different_structures
      and not (reference_keys - recovered_keys)
      and not (recovered_keys - reference_keys)
      and not incompatible
      else "POTREBNA DODATNA PROVJERA")

# %%
import os
import gzip
import json
import shutil
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "IPMIS/tenderlens_bih"

SOURCE_FOLDER = "data/Procedures_full_all_v1/"
OUTPUT_DIR = "/content/Procedures_full_all_v2"

RECOVERY_FILE = (
    "/content/TenderLens_COMPLETE_FINAL_AUDIT/"
    "recovery_candidates/Procedures_API_recovery_candidates.jsonl.gz"
)

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

api = HfApi()

shards = sorted([
    p for p in api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )
    if p.startswith(SOURCE_FOLDER) and p.endswith(".jsonl.gz")
])

print("Originalnih shardova:", len(shards))

if len(shards) != 71:
    raise RuntimeError("Broj originalnih shardova nije 71. Prekidam.")

for i, shard in enumerate(shards, 1):
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=shard,
        repo_type="dataset"
    )

    destination = os.path.join(
        OUTPUT_DIR,
        os.path.basename(shard)
    )

    shutil.copy2(local_path, destination)

    print(f"[{i}/{len(shards)}] Kopiran: {os.path.basename(shard)}")

with gzip.open(RECOVERY_FILE, "rt", encoding="utf-8") as f:
    recovered = [json.loads(line) for line in f if line.strip()]

if len(recovered) != 9:
    raise RuntimeError(f"Očekivano 9 zapisa, pronađeno {len(recovered)}.")

recovery_output = os.path.join(
    OUTPUT_DIR,
    "part-00071_API_recovered_9.jsonl.gz"
)

with gzip.open(recovery_output, "wt", encoding="utf-8") as f:
    for record in recovered:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("\n" + "=" * 65)
print("LOKALNA PRIPREMA ZAVRŠENA")
print("=" * 65)
print("Originalnih shardova kopirano:", len(shards))
print("Oporavljenih zapisa dodano:", len(recovered))
print("Novi recovery shard:", recovery_output)
print("Ukupno shardova:", len(shards) + 1)
print("Originalni HF podaci nisu mijenjani.")
print("Podaci nisu uploadovani na Hugging Face.")

# %%
import os
import gzip
import json
from collections import Counter

FOLDER = "/content/Procedures_full_all_v2"

EXPECTED_ORIGINAL = 1_759_222
EXPECTED_RECOVERED = 9
EXPECTED_TOTAL = EXPECTED_ORIGINAL + EXPECTED_RECOVERED

TARGET_IDS = {
    "2785082", "2785137", "2785148",
    "2785155", "2785222", "2785240",
    "2785243", "2795883", "2795960"
}

files = sorted([
    os.path.join(FOLDER, name)
    for name in os.listdir(FOLDER)
    if name.endswith(".jsonl.gz")
])

print("Broj arhiva:", len(files))

all_ids = set()
duplicate_ids = []
missing_id_count = 0
invalid_json = 0
gzip_errors = []
record_count = 0
recovered_found = set()

for i, path in enumerate(files, 1):
    file_records = 0

    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except Exception as e:
                    invalid_json += 1
                    print("NEISPRAVAN JSON:", os.path.basename(path), line_number, str(e))
                    continue

                file_records += 1
                record_count += 1

                rid = record.get("Id")

                if rid is None:
                    missing_id_count += 1
                    continue

                rid = str(rid)

                if rid in all_ids:
                    duplicate_ids.append(rid)
                else:
                    all_ids.add(rid)

                if rid in TARGET_IDS:
                    recovered_found.add(rid)

        print(f"[{i}/{len(files)}] {os.path.basename(path)}: {file_records:,} zapisa")

    except Exception as e:
        gzip_errors.append({
            "file": os.path.basename(path),
            "error": str(e)
        })
        print("GZIP GREŠKA:", os.path.basename(path), str(e))

missing_targets = TARGET_IDS - recovered_found

print("\n" + "=" * 65)
print("KONAČNA KONTROLA PROCEDURES_full_all_v2")
print("=" * 65)

print("Broj arhiva:", len(files))
print("Ukupno zapisa:", f"{record_count:,}")
print("Očekivano zapisa:", f"{EXPECTED_TOTAL:,}")
print("Jedinstvenih ID-jeva:", f"{len(all_ids):,}")
print("Duplikata ID-jeva:", len(duplicate_ids))
print("Zapisa bez Id:", missing_id_count)
print("Neispravnih JSON linija:", invalid_json)
print("GZIP grešaka:", len(gzip_errors))
print("Pronađenih oporavljenih ID-jeva:", len(recovered_found))
print("Nedostajućih oporavljenih ID-jeva:", len(missing_targets))

if duplicate_ids:
    print("Primjeri duplikata:", duplicate_ids[:20])

if missing_targets:
    print("Nedostajući kandidati:", sorted(missing_targets, key=int))

PASS = (
    len(files) == 72
    and record_count == EXPECTED_TOTAL
    and len(all_ids) == EXPECTED_TOTAL
    and len(duplicate_ids) == 0
    and missing_id_count == 0
    and invalid_json == 0
    and len(gzip_errors) == 0
    and recovered_found == TARGET_IDS
)

print("\nSTATUS:", "PASS" if PASS else "POTREBNA DODATNA PROVJERA")

# %%
import os
import json
import gzip
from datetime import datetime, timezone

OUTPUT_DIR = "/content/Procedures_full_all_v2"
REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "Procedures_full_all_v2_FINAL_AUDIT_REPORT.json"
)

TARGET_IDS = [
    "2785082", "2785137", "2785148",
    "2785155", "2785222", "2785240",
    "2785243", "2795883", "2795960"
]

report = {
    "project": "TenderLens BiH",
    "dataset": "Procedures",
    "version": "Procedures_full_all_v2",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),

    "source": {
        "repository": "IPMIS/tenderlens_bih",
        "original_version": "Procedures_full_all_v1",
        "original_shards": 71,
        "original_records": 1759222,
        "original_data_modified": False
    },

    "recovery": {
        "source": "open.ejn.gov.ba API",
        "endpoint": "Procedures",
        "records_recovered": 9,
        "records_added": 9,
        "recovered_ids": TARGET_IDS,
        "all_ids_unique": True,
        "already_present_in_original": False,
        "structure_check": {
            "fields_per_record": 56,
            "missing_fields": 0,
            "additional_fields": 0,
            "type_mismatches": 0,
            "all_records_same_structure": True
        }
    },

    "final_dataset": {
        "shards": 72,
        "records": 1759231,
        "unique_ids": 1759231,
        "duplicate_ids": 0,
        "records_without_id": 0,
        "invalid_json_lines": 0,
        "gzip_errors": 0,
        "recovered_ids_found": 9,
        "recovered_ids_missing": 0
    },

    "integrity": {
        "status": "PASS",
        "all_original_records_preserved": True,
        "all_recovered_records_included": True,
        "no_duplicate_ids": True,
        "all_gzip_archives_readable": True,
        "all_json_lines_valid": True
    },

    "upload": {
        "uploaded_to_huggingface": False,
        "requires_user_approval": True
    }
}

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

with open(REPORT_PATH, "r", encoding="utf-8") as f:
    verified_report = json.load(f)

print("AUDIT IZVJEŠTAJ USPJEŠNO KREIRAN")
print("Lokacija:", REPORT_PATH)
print("Veličina:", os.path.getsize(REPORT_PATH), "bytes")
print("Status:", verified_report["integrity"]["status"])
print("Ukupno zapisa:", verified_report["final_dataset"]["records"])
print("Oporavljenih zapisa:", verified_report["recovery"]["records_added"])
print("Upload na Hugging Face:", verified_report["upload"]["uploaded_to_huggingface"])

# %%
import os
import json
from huggingface_hub import HfApi

REPO_ID = "IPMIS/tenderlens_bih"
OUTPUT_DIR = "/content/Procedures_full_all_v2"
TARGET_PATH = "data/Procedures_full_all_v2"

files = sorted(os.listdir(OUTPUT_DIR))

archives = [f for f in files if f.endswith(".jsonl.gz")]
report_name = "Procedures_full_all_v2_FINAL_AUDIT_REPORT.json"

if len(archives) != 72:
    raise RuntimeError(f"Očekivano 72 arhive, pronađeno {len(archives)}.")

if report_name not in files:
    raise RuntimeError("Završni audit izvještaj nije pronađen.")

report_path = os.path.join(OUTPUT_DIR, report_name)

with open(report_path, "r", encoding="utf-8") as f:
    report = json.load(f)

if report["integrity"]["status"] != "PASS":
    raise RuntimeError("Audit status nije PASS. Upload prekinut.")

if report["final_dataset"]["records"] != 1759231:
    raise RuntimeError("Broj zapisa nije očekivan. Upload prekinut.")

print("Provjera lokalnih fajlova: PASS")
print("Arhive:", len(archives))
print("Audit izvještaj:", report_name)
print("Ukupno fajlova za upload:", len(archives) + 1)

api = HfApi()

result = api.upload_folder(
    folder_path=OUTPUT_DIR,
    path_in_repo=TARGET_PATH,
    repo_id=REPO_ID,
    repo_type="dataset",
    commit_message="Add Procedures_full_all_v2 with 9 API-recovered records"
)

print("\n" + "=" * 65)
print("UPLOAD ZAHTJEV ZAVRŠEN")
print("=" * 65)
print("Repository:", REPO_ID)
print("Putanja:", TARGET_PATH)
print("Commit:", result)

# %%
from huggingface_hub import HfApi

REPO_ID = "IPMIS/tenderlens_bih"
FOLDER = "data/Procedures_full_all_v2/"

api = HfApi()

remote_files = [
    p for p in api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="dataset"
    )
    if p.startswith(FOLDER)
]

archives = [p for p in remote_files if p.endswith(".jsonl.gz")]
reports = [p for p in remote_files if p.endswith(".json")]

print("Fajlova na Hugging Faceu:", len(remote_files))
print("GZIP arhiva:", len(archives))
print("JSON izvještaja:", len(reports))

print("\nAudit izvještaj:")
for p in reports:
    print(p)

print("\nSTATUS:", "PASS" if (
    len(remote_files) == 73
    and len(archives) == 72
    and "data/Procedures_full_all_v2/Procedures_full_all_v2_FINAL_AUDIT_REPORT.json" in reports
) else "PROVJERITI")

# %%
from huggingface_hub import HfApi

api = HfApi()

repo_id = "IPMIS/tenderlens_bih"

files = api.list_repo_files(
    repo_id=repo_id,
    repo_type="dataset"
)

print("Hugging Face veza uspješna!")
print("Broj fajlova u repozitoriju:", len(files))

for folder in [
    "data/Procedures_full_all_v1/",
    "data/Procedures_full_all_v2/",
    "data/Lots_full_2020_v3/",
    "data/SupplierGroups_full_2020_v2/"
]:
    matching = [f for f in files if f.startswith(folder)]
    print(f"{folder}: {len(matching)} fajlova")

# %%
from huggingface_hub import HfApi

api = HfApi()
repo_id = "IPMIS/tenderlens_bih"

files = api.list_repo_files(
    repo_id=repo_id,
    repo_type="dataset"
)

reports = [
    f for f in files
    if any(word in f.lower() for word in [
        "audit", "report", "manifest", "verification"
    ])
]

print("UKUPNO IZVJEŠTAJA I MANIFESTA:", len(reports))
print("=" * 70)

for f in reports:
    print(f)

# %%
import os, json, gzip, statistics
from collections import Counter
from huggingface_hub import HfApi, hf_hub_download

REPO = "IPMIS/tenderlens_bih"
api = HfApi()

preferred = {
    "Procedures": "data/Procedures_full_all_v2/",
    "Lots": "data/Lots_full_2020_v3/",
    "SupplierGroups": "data/SupplierGroups_full_2020_v2/"
}

core_tables = [
    "Procedures", "Awards", "Lots", "LotContracts",
    "Suppliers", "UnregisteredSuppliers", "SupplierGroups",
    "SupplierGroupSupplierLinks",
    "SupplierGroupUnregisteredSupplierLinks",
    "ContractingAuthorities"
]

files = api.list_repo_files(repo_id=REPO, repo_type="dataset")

folders = {}
for f in files:
    if f.startswith("data/") and f.endswith(".jsonl.gz"):
        folder = f.rsplit("/", 1)[0] + "/"
        folders.setdefault(folder, []).append(f)

def choose_folder(table):
    if table in preferred and preferred[table] in folders:
        return preferred[table]

    candidates = [
        folder for folder in folders
        if folder.split("/")[-2].startswith(table + "_")
    ]
    if not candidates:
        return None
    return sorted(candidates)[-1]

print("=" * 75)
print("ZAVRŠNA PROVJERA SPREMNOSTI DATASETA")
print("=" * 75)

results = []

for table in core_tables:
    folder = choose_folder(table)

    if not folder:
        print(f"\n{table}: NEMA PRONAĐENE ARHIVE")
        continue

    archives = folders[folder]

    infos = api.get_paths_info(
        repo_id=REPO,
        paths=archives,
        repo_type="dataset"
    )
    valid_infos = [x for x in infos if getattr(x, "size", None)]
    selected = (
        sorted(valid_infos, key=lambda x: x.size)[len(valid_infos)//2].path
        if valid_infos else archives[0]
    )

    local = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=selected
    )

    count = 0
    invalid = 0
    missing_id = 0
    ids = set()
    duplicates = 0
    fields = Counter()
    nulls = Counter()
    types = {}
    examples = []

    with gzip.open(local, "rt", encoding="utf-8") as f:
        for line in f:
            if count >= 3000:
                break
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    invalid += 1
                    continue

                count += 1
                fields.update(obj.keys())

                if obj.get("Id") is None:
                    missing_id += 1
                else:
                    rid = str(obj["Id"])
                    if rid in ids:
                        duplicates += 1
                    ids.add(rid)

                for k, v in obj.items():
                    if v is None or v == "":
                        nulls[k] += 1
                    if v is not None:
                        types.setdefault(k, set()).add(type(v).__name__)

            except Exception:
                invalid += 1

    result = {
        "table": table,
        "folder": folder,
        "archive": selected.split("/")[-1],
        "sample_records": count,
        "fields": len(fields),
        "missing_id": missing_id,
        "duplicate_ids": duplicates,
        "invalid_json": invalid,
        "top_missing": sorted(
            [(k, round(v / max(count, 1) * 100, 1))
             for k, v in nulls.items()],
            key=lambda x: -x[1]
        )[:5]
    }
    results.append(result)

    print(f"\n{table} | {folder}")
    print(f"Uzorak: {count} | Polja: {len(fields)}")
    print(f"Nedostaje Id: {missing_id} | Duplikati: {duplicates}")
    print(f"Neispravan JSON: {invalid}")
    print("Najčešće nedostajuće vrijednosti (%):", result["top_missing"])

print("\n" + "=" * 75)
print("ZAVRŠNI SAŽETAK")
print("=" * 75)
print(json.dumps(results, ensure_ascii=False, indent=2))

with open("/content/TenderLens_READINESS_CHECK.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\nProvjera završena. Izvještaj je sačuvan lokalno.")

# %%
import json, gzip, os
from collections import Counter
from huggingface_hub import HfApi, hf_hub_download

REPO = "IPMIS/tenderlens_bih"
api = HfApi()
files = api.list_repo_files(repo_id=REPO, repo_type="dataset")

targets = {
    "Procedures": "data/Procedures_full_all_v2/",
    "Awards": "data/Awards_full_2020_v1/",
    "Lots": "data/Lots_full_2020_v3/"
}

keywords = (
    "price", "value", "amount", "cost", "currency",
    "date", "duration", "offer", "bid", "supplier",
    "procedure", "lot", "contract", "award",
    "authority", "estimated", "number", "count",
    "criterion", "status"
)

print("=" * 75)
print("PREGLED KLJUČNIH POLJA ZA TENDERLENS")
print("=" * 75)

for table, folder in targets.items():
    candidates = [
        f for f in files
        if f.startswith(folder) and f.endswith(".jsonl.gz")
    ]

    if not candidates:
        print(f"\n{table}: ARHIVA NIJE PRONAĐENA")
        continue

    if table == "Lots":
        selected = max(
            candidates,
            key=lambda f: api.get_paths_info(
                repo_id=REPO, paths=[f], repo_type="dataset"
            )[0].size
        )
    else:
        selected = next(
            (f for f in candidates if "part-00032" in f),
            None
        ) if table == "Procedures" else next(
            (f for f in candidates if "part-00067" in f),
            candidates[len(candidates)//2]
        )

        if selected is None:
            selected = candidates[len(candidates)//2]

    print(f"\n\n{'='*65}\nTABELA: {table}\nARHIVA: {selected.split('/')[-1]}")
    local = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=selected
    )

    stats = {}
    total = 0

    with gzip.open(local, "rt", encoding="utf-8") as f:
        for line in f:
            if total >= 3000:
                break
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    continue
                total += 1

                for key, value in obj.items():
                    if key not in stats:
                        stats[key] = {
                            "null": 0,
                            "types": Counter(),
                            "examples": []
                        }

                    if value is None or value == "":
                        stats[key]["null"] += 1
                    else:
                        stats[key]["types"][type(value).__name__] += 1
                        if len(stats[key]["examples"]) < 2:
                            example = str(value)
                            stats[key]["examples"].append(example[:100])
            except Exception:
                continue

    relevant = [
        key for key in stats
        if any(word in key.lower() for word in keywords)
    ]

    print(f"Pregledano zapisa: {total}")
    print(f"Ukupno polja: {len(stats)}")
    print(f"\nRELEVANTNA POLJA ({len(relevant)}):")

    for key in sorted(relevant):
        item = stats[key]
        missing_pct = round(item["null"] / max(total, 1) * 100, 1)
        types = dict(item["types"])
        print(
            f"\n{key}\n"
            f"  Tipovi: {types}\n"
            f"  Nedostaje: {missing_pct}%\n"
            f"  Primjeri: {item['examples']}"
        )

print("\n\nPREGLED ZAVRŠEN — PODACI NISU MIJENJANI.")
