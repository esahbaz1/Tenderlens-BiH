# TenderLens BiH

Otkrivanje neuobičajenih javnih nabavki u BiH samonadziranim multimodalnim dubokim učenjem
(tabela, tekst i graf naručilac-dobavljač): od preuzimanja podataka do objašnjenja anomalija.

Preuzimanje podataka sa e-Nabavke BiH OpenAPI-ja (https://open.ejn.gov.ba/docs/index.html)
za projekat (Metode i primjene vještačke inteligencije).

## Struktura
```
config/endpoints.yaml    konfiguracija API-ja
src/tenderlens/          api_explorer, fetch_data (preuzimanje), clean (čišćenje), features
src/tenderlens/research/ modeliranje: model_table, models, run, stages/
tests/                   PYTHONPATH=src pytest -q
```
Podaci se čuvaju na Google Driveu, ne u repozitoriju.

## Brzi start
```bash
pip install -r requirements.txt

# 1) preuzimanje (proba: 2 stranice; bez --max-pages preuzima sve)
PYTHONPATH=src python -m tenderlens.fetch_data --endpoint Awards,Lots --out-dir data/work --max-pages 2

# 2) čišćenje: lokalno preuzeti podaci ...
PYTHONPATH=src python -m tenderlens.clean --raw-dir data/work/store --out-dir data/clean
# ... ili arhive s privatnog Hugging Face repozitorija (treba HF_TOKEN)
PYTHONPATH=src python -m tenderlens.clean --hf-repo IPMIS/tenderlens_bih --raw-dir data/raw --out-dir data/clean

# 3) feature tabela
PYTHONPATH=src python -m tenderlens.pipeline features --data-dir data/clean --out-dir data/features
```

## Testovi
```bash
PYTHONPATH=src pytest -q                          # svi testovi
PYTHONPATH=src pytest -q tests/test_fetch.py      # preuzimanje
PYTHONPATH=src pytest -q tests/test_clean.py      # čišćenje
PYTHONPATH=src pytest -q tests/test_features.py   # feature tabela
```

## Modeliranje i detekcija anomalija
Treniranje traži GPU (npr. Colab T4).
```bash
pip install -r requirements-research.txt

# 4) tabele za model iz očišćenih podataka (postojeće ne prepisuje; --overwrite za ponovnu izradu)
PYTHONPATH=src python -m tenderlens.research.model_table --data-dir data/clean

# 5) baseline-i, graf, TenderFuse, evaluacija, objašnjenja
PYTHONPATH=src python -m tenderlens.research.run --data-dir data/clean --out-dir data/models

PYTHONPATH=src python -m tenderlens.research.run --list                 # popis faza
PYTHONPATH=src python -m tenderlens.research.run ... --skip s24,s50     # bez seed-ova i kontrola
```
| Faze | Sadržaj |
|---|---|
| s00–s06 | konfiguracija, provjera tabela, vremenski split, opis dataseta |
| s10–s13 | baseline modeli, BERTić, FT-Transformer, graf (GraphSAGE) |
| s20–s24 | TenderFuse, ablacija, ansambl, stabilnost |
| s30–s50 | slabe oznake, top liste, grafikoni, kontrolni baseline-i |
| s60–s64 | djelatnost dobavljača, pretreniranje, označene anomalije |
| s70–s71 | objašnjenja, mapa, kartice |
| s80–s81 | kombinacija za dobavljača, profil naručioca |
| s90–s93 | slijepi ručni pregled, žalbe, provjera brojeva |

Ručni pregled: `s90` pravi `pregled_slijepi.csv`. Nakon ocjenjivanja sačuvati ga kao
`pregled_ocijenjen.csv` u `--out-dir` i pokrenuti `--only s91`.

Ranija analiza podataka (audit, oporavak preko API-ja, kvalitet, izvještaj) je u `analysis/`.

Sistem izdvaja neuobičajene obrasce i ne utvrđuje korupciju niti nezakonitost.
Nalazi i ograničenja: [REZULTATI.md](REZULTATI.md).
