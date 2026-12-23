import pandas as pd

from tenderlens.config import load_config
from tenderlens.io import find_tables, read_table


def test_find_tables_skips_out_dir(tmp_path):
    pd.DataFrame({"Id": [1]}).to_parquet(tmp_path / "Awards_clean.parquet")
    out = tmp_path / "features"
    out.mkdir()
    pd.DataFrame({"x": [1]}).to_parquet(out / "procedure_features.parquet")
    t = find_tables(tmp_path, exclude_dir=out)
    assert set(t) == {"awards_clean"}


def test_read_table_ignores_missing_columns(tmp_path):
    pd.DataFrame({"Id": [1], "A": [2]}).to_parquet(tmp_path / "t.parquet")
    df = read_table(find_tables(tmp_path), "t", ["Id", "Nepostoji"])
    assert list(df.columns) == ["Id"]


def test_config_override_merges_nested():
    cfg = load_config(None, {"paths": {"out_dir": "/x"}})
    assert cfg["paths"]["out_dir"] == "/x" and cfg["paths"]["data_dir"] == "data/clean"
    assert cfg["thresholds"]["cap_quantile"] == 0.995

def test_repo_yaml_thresholds_are_numbers():
    cfg = load_config("config/pipeline.yaml")
    assert all(isinstance(v, (int, float)) for v in cfg["thresholds"].values())
