"""Pipeline za feature tabelu na nivou dodjela.

PYTHONPATH=src python -m tenderlens.pipeline features --data-dir <clean_tables> --out-dir <izlazi>

Modeliranje je u tenderlens.research.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from . import features, labels
from .config import load_config
from .io import check_required, find_tables, read_table

log = logging.getLogger("pipeline")
FEATURES_FILE = "procedure_features.parquet"


def _write(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_parquet(path, compression="zstd", index=index)
    log.info("Spremljeno: %s (%d redova, %d kolona)", path, len(df), df.shape[1])


def cmd_features(cfg: dict) -> None:
    out = Path(cfg["paths"]["out_dir"])
    tables = find_tables(cfg["paths"]["data_dir"], exclude_dir=out)
    check_required(tables, ["awards_clean", "lots_clean", "suppliergroups_clean"])
    awards = features.load_awards(tables)
    lots = read_table(tables, "lots_clean", ["Id", "ProcedureId", "EstimatedValue"])
    sg = read_table(tables, "suppliergroups_clean", ["Id", "ProcedureId", "LotId"])
    procedures = read_table(tables, "procedures_clean", ["Id", "Status", "AwardCriterion", "Announced",
                                                         "BiddingInvitationType", "IsCentralizedProcurement"]) \
        if "procedures_clean" in tables else None
    proc = features.build_features_from_frames(awards, lots, sg, procedures, cfg)
    proc = labels.add_weak_labels(proc, awards, tables)
    out.mkdir(parents=True, exist_ok=True)
    _write(proc.reset_index(), out / FEATURES_FILE)
    log.info("Režimi: %s", proc["regime"].value_counts().to_dict())


COMMANDS = {"features": cmd_features}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=sorted(COMMANDS))
    ap.add_argument("--config", default="config/pipeline.yaml")
    ap.add_argument("--data-dir")
    ap.add_argument("--out-dir")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = {k: v for k, v in (("data_dir", args.data_dir), ("out_dir", args.out_dir)) if v}
    COMMANDS[args.cmd](load_config(args.config, {"paths": paths}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
