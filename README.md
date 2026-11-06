# TenderLens BiH

Preuzimanje podataka sa e-Nabavke BiH OpenAPI-ja (https://open.ejn.gov.ba/docs/index.html)
za semestralni projekat (Metode i primjene vještačke inteligencije).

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
PYTHONPATH=src pytest -q
PYTHONPATH=src python -m tenderlens.api_explorer
PYTHONPATH=src python -m tenderlens.fetch_data --endpoint notices --out-dir <DATA_DIR> --max-pages 2
```
