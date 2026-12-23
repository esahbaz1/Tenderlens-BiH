# TenderLens BiH

Preuzimanje podataka sa e-Nabavke BiH OpenAPI-ja (https://open.ejn.gov.ba/docs/index.html)
za projekat (Metode i primjene vještačke inteligencije).

## Struktura
```
config/endpoints.yaml    konfiguracija API-ja
src/tenderlens/          api_explorer (otkrivanje specifikacije), fetch_data (preuzimanje)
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

Faze `graph`, `embed` i `baselines` još nisu u repozitoriju.
