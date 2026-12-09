"""Slabe oznake (SAMO za validaciju, nikad kao ulaz modela) i oznake kvaliteta podataka.

y_has_termination : postupak (ili neki njegov lot) ima zapis o poništenju u terminations_clean
y_legal_remedies  : u bar jednoj dodjeli korišteni pravni lijekovi (awards.LegalRemediesUsed)
dq_flag_*         : gotove oznake grešaka iz tabele award_quality_flags (ako postoji)

Napomena: ove oznake postoje gotovo samo kod konkurentskih postupaka (direktni sporazumi ≈ 0%),
pa se validacija radi unutar režima 'competitive'.
"""
from __future__ import annotations

import pandas as pd

from .io import read_table

QUALITY_FLAGS = ["flag_extreme_contract_value", "flag_extreme_received_offers",
                 "flag_acceptable_exceeds_received", "flag_value_equals_received_offers", "flag_review"]


def _as_bool(s: pd.Series) -> pd.Series:
    return s.map(lambda v: v is True or v == 1 or (isinstance(v, str) and v.strip().lower() == "true")).astype(bool)


def add_weak_labels(proc: pd.DataFrame, awards: pd.DataFrame, tables) -> pd.DataFrame:
    proc = proc.drop(columns=[c for c in proc.columns if c.startswith("y_") or c.startswith("dq_flag_")])

    if "terminations_clean" in tables:
        term = read_table(tables, "terminations_clean", ["ProcedureId"])
        proc["y_has_termination"] = proc.index.isin(term["ProcedureId"].dropna().unique()).astype("int8")
    else:
        proc["y_has_termination"] = 0

    if "LegalRemediesUsed" in awards.columns:
        lr = _as_bool(awards["LegalRemediesUsed"]).groupby(awards["ProcedureId"]).max()
        proc["y_legal_remedies"] = lr.reindex(proc.index).fillna(False).astype("int8")
    else:
        proc["y_legal_remedies"] = 0

    if "award_quality_flags" in tables:
        qf = read_table(tables, "award_quality_flags", ["ProcedureId"] + QUALITY_FLAGS)
        cols = [c for c in QUALITY_FLAGS if c in qf.columns]
        for c in cols:
            qf[c] = _as_bool(qf[c])
        agg = qf.groupby("ProcedureId")[cols].max().reindex(proc.index).fillna(False).astype("int8")
        proc = proc.join(agg.add_prefix("dq_"))
    return proc
