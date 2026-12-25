"""Okruženje, seed i pomoćne funkcije za snimanje izlaza."""
import os, re, json, time, shutil, warnings, random
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 60)

random.seed(SEED); np.random.seed(SEED)
try:
    import torch
    torch.manual_seed(SEED)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    print("PyTorch", torch.__version__, "| uređaj:", DEV,
          "| GPU:", torch.cuda.get_device_name(0) if DEV == "cuda" else "-")
    if DEV == "cpu":
        print("UPOZORENJE: nema GPU-a. faze s11-s13 i treniranje TenderFuse traže GPU."
              )
except ImportError:
    DEV = "cpu"

OUT_DIR.mkdir(parents=True, exist_ok=True)
if BACKUP and BACKUP.exists():
    for p in BACKUP.iterdir():
        if p.is_file() and not (OUT_DIR / p.name).exists():
            shutil.copy(p, OUT_DIR / p.name)

def persist(path):
    """Kopira fajl u backup folder (ako je zadan)."""
    try:
        if DRIVE.exists():
            DRIVE_OUT.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, DRIVE_OUT / Path(path).name)
    except Exception as e:
        print("Backup preskočen:", repr(e)[:100])

def to_py(o):
    if isinstance(o, dict):  return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, np.integer):  return int(o)
    if isinstance(o, (np.floating, float)): return None if np.isnan(o) else float(o)
    return o

def save_json(obj, name):
    p = OUT_DIR / name
    json.dump(to_py(obj), open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    persist(p); print("Sačuvano:", p)
