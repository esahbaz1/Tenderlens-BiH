"""Pokretanje faza modeliranja.

PYTHONPATH=src python -m tenderlens.research.run --data-dir data/clean --out-dir data/models
PYTHONPATH=src python -m tenderlens.research.run --data-dir ... --out-dir ... --skip s24,s50
PYTHONPATH=src python -m tenderlens.research.run --data-dir ... --out-dir ... --only s71
PYTHONPATH=src python -m tenderlens.research.run --list

Faze dijele varijable u memoriji, pa se --only koristi samo za faze
koje čitaju sačuvane fajlove: s04, s71, s91. Konfiguracija i okruženje (s00, s01) pokreću se uvijek.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

STAGES_DIR = Path(__file__).parent / "stages"
ALWAYS = ("s00", "s01")


def stage_files() -> list[Path]:
    return sorted(STAGES_DIR.glob("s[0-9]*.py"))


def select(only: str | None, skip: str | None) -> list[Path]:
    files = stage_files()
    ids = {f.name.split("_")[0] for f in files}
    want = set(only.split(",")) if only else ids
    drop = set(skip.split(",")) if skip else set()
    unknown = (want | drop) - ids
    if unknown:
        raise SystemExit(f"Nepoznate faze: {sorted(unknown)}")
    return [f for f in files if (k := f.name.split("_")[0]) in ALWAYS or (k in want and k not in drop)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", help="očišćene *_clean.parquet tabele i tabele za model")
    ap.add_argument("--out-dir", help="izlazi (ne idu na GitHub)")
    ap.add_argument("--backup-dir", help="opcionalno: folder u koji se izlazi kopiraju (npr. na Driveu)")
    ap.add_argument("--quick", action="store_true", help="mali uzorci i malo epoha")
    ap.add_argument("--only", help="npr. s71 ili s04,s91")
    ap.add_argument("--skip", help="npr. s24,s50")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(f.stem for f in stage_files()))
        return 0
    if not (args.data_dir and args.out_dir):
        ap.error("potrebni su --data-dir i --out-dir")

    import matplotlib
    matplotlib.use("Agg")
    ns: dict = {"__name__": "tenderlens_stage", "ARGS": vars(args)}
    for path in select(args.only, args.skip):
        print(f"\n########## {path.stem}", flush=True)
        t0 = time.time()
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
        gc.collect()
        print(f"########## {path.stem} gotovo za {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
