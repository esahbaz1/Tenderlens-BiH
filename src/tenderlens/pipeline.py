"""Pipeline: features -> graph -> embed -> baselines.

PYTHONPATH=src python -m tenderlens.pipeline features  --data-dir <clean_tables> --out-dir <izlazi>
PYTHONPATH=src python -m tenderlens.pipeline graph     --data-dir <clean_tables> --out-dir <izlazi>
PYTHONPATH=src python -m tenderlens.pipeline embed     --out-dir <izlazi>          (treba GPU)
PYTHONPATH=src python -m tenderlens.pipeline baselines --out-dir <izlazi>

Izlazi (u --out-dir; ne idu na GitHub): procedure_features.parquet, award_supplier_edges.parquet,
procedure_features_graph.parquet, embeddings/text_emb_f16.npy, procedure_to_emb_idx.parquet, baseline_scores.parquet
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, labels
from .config import load_config
from .io import check_required, find_tables, read_table

log = logging.getLogger("pipeline")
FEATURES_FILE = "procedure_features.parquet"
GRAPH_FILE = "procedure_features_graph.parquet"


def _write(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_parquet(path, compression="zstd", index=index)
    log.info("Spremljeno: %s (%d redova, %d kolona)", path, len(df), df.shape[1])


def _load_features(out: Path, prefer_graph: bool = True) -> pd.DataFrame:
    path = out / GRAPH_FILE if prefer_graph and (out / GRAPH_FILE).exists() else out / FEATURES_FILE
    log.info("Učitavam %s", path)
    return pd.read_parquet(path).set_index("ProcedureId")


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


def cmd_graph(cfg: dict) -> None:
    from . import graph_features
    out = Path(cfg["paths"]["out_dir"])
    tables = find_tables(cfg["paths"]["data_dir"], exclude_dir=out)
    check_required(tables, ["awards_clean", "suppliergroups_clean", "suppliergroupsupplierlinks_clean",
                            "suppliers_clean"])
    proc = _load_features(out, prefer_graph=False)
    edges = graph_features.build_award_edges(tables, graph_features.load_awards_for_edges(tables))
    edges = graph_features.add_supplier_features(edges, tables)
    edges = graph_features.add_relational_features(edges, proc["near_cap"])
    keep = ["LotId", "ProcId", graph_features.A, graph_features.S, "Value", "ContractDate", "year",
            "group_size", "near_cap"]
    _write(edges[keep], out / "award_supplier_edges.parquet")
    _write(graph_features.aggregate_to_procedures(edges, proc).reset_index(), out / GRAPH_FILE)


def cmd_embed(cfg: dict) -> None:
    from . import embeddings
    out = Path(cfg["paths"]["out_dir"])
    t = cfg["text"]
    df = pd.read_parquet(out / FEATURES_FILE, columns=["ProcedureId", "name_clean"])
    names, emb_idx = embeddings.prepare_names(df)
    log.info("Jedinstvenih naziva: %d (od %d postupaka)", len(names), len(df))
    emb_dir = out / "embeddings"
    embeddings.embed_names(names, emb_dir, t["model"], t["max_len"], t["chunk"], t["batch"])
    emb = embeddings.assemble_embeddings(emb_dir, len(names), t["chunk"])
    np.save(emb_dir / "text_emb_f16.npy", emb)
    _write(pd.DataFrame({"ProcedureId": df["ProcedureId"], "emb_idx": emb_idx}), emb_dir / "procedure_to_emb_idx.parquet")


def cmd_baselines(cfg: dict) -> None:
    from . import baselines
    out = Path(cfg["paths"]["out_dir"])
    proc = _load_features(out)
    _write(baselines.run_baselines(proc, cfg).reset_index(), out / "baseline_scores.parquet")


COMMANDS = {"features": cmd_features, "graph": cmd_graph, "embed": cmd_embed, "baselines": cmd_baselines}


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
