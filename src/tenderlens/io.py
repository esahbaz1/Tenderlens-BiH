"""Učitavanje Parquet tabela (*_clean) bez učitavanja nepotrebnih kolona."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def find_tables(data_dir: str | Path, exclude_dir: str | Path | None = None) -> dict[str, Path]:
    """Mapa 'naziv tabele (mala slova) -> putanja'. Izlazni folder se preskače (da se izlazi ne miješaju s ulazima)."""
    skip = Path(exclude_dir).resolve() if exclude_dir else None
    tables: dict[str, Path] = {}
    for p in sorted(Path(data_dir).rglob("*.parquet")):
        if skip and skip in p.resolve().parents:
            continue
        tables[p.stem.lower()] = p
    return tables


def columns_of(tables: dict[str, Path], name: str) -> list[str]:
    return pq.read_schema(tables[name]).names


def check_required(tables: dict[str, Path], names: list[str]) -> None:
    missing = [n for n in names if n not in tables]
    if missing:
        raise FileNotFoundError(f"Nedostaju tabele: {missing}. Pronađeno {len(tables)} tabela.")


def read_table(tables: dict[str, Path], name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Čita samo kolone koje postoje (ostale se tiho preskaču)."""
    if name not in tables:
        raise FileNotFoundError(f"Tabela '{name}' nije pronađena.")
    if columns is not None:
        have = set(columns_of(tables, name))
        columns = [c for c in columns if c in have]
    return pd.read_parquet(tables[name], columns=columns)
