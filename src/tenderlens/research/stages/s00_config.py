"""Konfiguracija pokretanja: putanje, vremenski split i parametri treniranja."""
from pathlib import Path

QUICK = ARGS["quick"]  # True = mali uzorci i malo epoha, samo da provjeriš da kod radi
SEED  = 42

DATA_DIR  = Path(ARGS["data_dir"])
OUT_DIR   = Path(ARGS["out_dir"])
BACKUP    = Path(ARGS["backup_dir"]) if ARGS["backup_dir"] else None    # npr. sinhronizovani folder
DRIVE     = BACKUP.parent if BACKUP else OUT_DIR / "_bez_backupa"
DRIVE_OUT = BACKUP if BACKUP else DRIVE

TRAIN_END, VAL_END = "2024-03-01", "2025-08-01"         # fiksne granice splita (reproducibilnost)

N_TRAIN   = 20_000 if QUICK else 200_000    # uzorak za trening po grupi postupaka
N_TEST    = 10_000 if QUICK else 50_000     # uzorak testa po grupi postupaka
AE_SEEDS  = 1 if QUICK else 3
AE_EPOCHS = 3 if QUICK else 10
FT_EPOCHS = 2 if QUICK else 8
GS_EPOCHS = 50 if QUICK else 300            # koraka treniranja GraphSAGE-a

MODEL_NAME = "classla/bcms-bertic"
MAX_LEN, EMB_BATCH = 56, 512                 # MAX_LEN = p99 broja tokena nakon transliteracije

FUSE_EPOCHS = 2 if QUICK else 16      # gubitak modaliteta je i poslije 8 epoha još padao
FUSE_VARIANTS = {"tabela": [0, 0, 0], "tabela+tekst": [1, 0, 0],
                 "tabela+graf": [0, 1, 1], "tabela+tekst+graf": [1, 1, 1]}

MAX_YEAR      = 2026                     # gornja granica ispravnog datuma (umjesto pd.Timestamp.today())
SEV_FACTORS   = [1.5, 2, 3, 5, 10, 20, 50]   # množioci vrijednosti za krivulju osjetljivosti
SEV_N         = 500 if QUICK else 2000   # broj ubačenih anomalija po množiocu
SEV_SEEDS     = [0] if QUICK else [0, 1, 2]  # različiti uzorci anomalija
CONTAM_RATES  = [0.005, 0.01, 0.02, 0.05]    # udio anomalija za AP pri različitim stopama kontaminacije
TOPK          = [100, 1000]
