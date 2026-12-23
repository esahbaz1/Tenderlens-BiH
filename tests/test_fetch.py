import gzip
import json

import pytest

from tenderlens import fetch_data as fd


class FakeApi:
    def __init__(self, ids, page_size=2):
        self.ids = ids
        self.cfg = {"pagination": {"page_size": page_size, "list_keys": ["value"]}}
        self.sent = []

    def count(self, entity, flt=None):
        return len(self.ids)

    def get(self, path, params):
        self.sent.append(params)
        last = int(params["$filter"].rsplit("Id gt ", 1)[1].rstrip(")"))
        return {"value": [{"Id": i} for i in self.ids if i > last][: params["$top"]]}


def stored_ids(tmp_path, name):
    out = []
    for p in sorted((tmp_path / "store" / "data" / name).glob("part-*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            out += [json.loads(line)["Id"] for line in f]
    return out


EP = {"name": "t", "path": "/t", "id_field": "Id"}


def test_extract_records_variants():
    keys = ["items", "data"]
    assert fd.extract_records([{"a": 1}], keys) == [{"a": 1}]
    assert fd.extract_records({"items": [1, 2]}, keys) == [1, 2]
    assert fd.extract_records({"meta": 1, "foo": [3]}, keys) == [3]
    assert fd.extract_records({}, keys) == []


def test_fetch_all_pages_and_mark_done(tmp_path):
    api = FakeApi([1, 2, 3, 4, 5])
    assert fd.fetch_endpoint(api, EP, fd.Store(tmp_path), shard_records=2) is True
    assert stored_ids(tmp_path, "t") == [1, 2, 3, 4, 5]
    assert (tmp_path / "store" / "data" / "t" / "_DONE.json").exists()
    calls = len(api.sent)
    assert fd.fetch_endpoint(api, EP, fd.Store(tmp_path)) is True
    assert len(api.sent) == calls                     # gotova tabela se ne preuzima ponovo


def test_resume_after_partial_run(tmp_path):
    api = FakeApi([1, 2, 3, 4, 5])
    assert fd.fetch_endpoint(api, EP, fd.Store(tmp_path), max_pages=1) is False
    assert fd.fetch_endpoint(api, EP, fd.Store(tmp_path)) is True
    assert stored_ids(tmp_path, "t") == [1, 2, 3, 4, 5]


def test_date_and_raw_filters_are_sent(tmp_path):
    api = FakeApi([])
    ep = {**EP, "date_field": "Announced"}
    fd.fetch_endpoint(api, ep, fd.Store(tmp_path), "Id ge 10", date_from="2023-01-01")
    assert api.sent[0]["$filter"].startswith("(Announced ge 2023-01-01T00:00:00Z) and (Id ge 10)")
    assert api.sent[0]["$orderby"] == "Id asc"


def test_missing_id_column_raises(tmp_path):
    api = FakeApi([1])
    api.get = lambda path, params: {"value": [{"Id": 1}]}
    with pytest.raises(RuntimeError):
        fd.fetch_endpoint(api, {**EP, "id_field": "Nema"}, fd.Store(tmp_path))


def test_odata_date_filter():
    assert fd.odata_date_filter(None, "2023-01-01", None) is None
    assert fd.odata_date_filter("Announced", None, None) is None
    assert fd.odata_date_filter("Announced", "2023-01-01", "2024-01-01") == (
        "Announced ge 2023-01-01T00:00:00Z and Announced lt 2024-01-01T00:00:00Z")