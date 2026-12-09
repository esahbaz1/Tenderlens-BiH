import pandas as pd

from tenderlens import labels
from tests.conftest import build_tables


def test_weak_labels(tmp_path):
    tables = build_tables(tmp_path)
    awards = pd.read_parquet(tables["awards_clean"])
    proc = pd.DataFrame(index=pd.Index([101, 102, 103, 104], name="ProcedureId"))
    out = labels.add_weak_labels(proc, awards, tables)
    assert out["y_legal_remedies"].tolist() == [0, 1, 0, 0]
    assert out["y_has_termination"].tolist() == [0, 0, 1, 0]
