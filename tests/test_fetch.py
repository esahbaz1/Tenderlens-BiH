"""Testovi za fetch_data (bez mreže): PYTHONPATH=src pytest -q"""
import json

from tenderlens import fetch_data as fd


def test_extract_records_variants():
    keys = ["items", "data"]
    assert fd.extract_records([{"a": 1}], keys) == [{"a": 1}]
    assert fd.extract_records({"items": [1, 2]}, keys) == [1, 2]
    assert fd.extract_records({"meta": 1, "foo": [3]}, keys) == [3]
    assert fd.extract_records({}, keys) == []


def test_record_key_uses_id_or_hash():
    assert fd.record_key({"id": 7}, "id") == "7"
    a = fd.record_key({"x": 1, "y": 2}, None)
    b = fd.record_key({"y": 2, "x": 1}, None)
    assert a == b and a.startswith("h:")


def test_fetch_pagination_dedup_and_resume(tmp_path, monkeypatch):
    pages = {1: [{"id": 1}, {"id": 2}], 2: [{"id": 3}], 3: []}

    def fake_get_json(session, url, params, req_cfg):
        return {"items": pages[params["page"]]}

    monkeypatch.setattr(fd, "get_json", fake_get_json)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    cfg = {
        "base_url": "http://x",
        "request": {},
        "pagination": {"page_param": "page", "size_param": "size", "first_page": 1,
                       "page_size": 2, "list_keys": ["items"]},
    }
    ep = {"name": "t", "path": "/t", "id_field": "id"}
    assert fd.fetch_endpoint(cfg, ep, tmp_path, "", 0, None, None) == 3
    lines = (tmp_path / "raw" / "t" / "t.jsonl").read_text().splitlines()
    assert [json.loads(l)["id"] for l in lines] == [1, 2, 3]
    # drugi poziv: state kaže done -> ništa novo
    assert fd.fetch_endpoint(cfg, ep, tmp_path, "", 0, None, None) == 3


def test_offset_pagination_follows_server_page_cap(tmp_path, monkeypatch):
    data = [{"Id": n} for n in range(1, 6)]
    seen = []

    def fake_get_json(session, url, params, req_cfg):
        skip = params["$skip"]
        seen.append(skip)
        return {"value": data[skip:skip + 2]}  # server vraca max 2, iako je trazeno 5

    monkeypatch.setattr(fd, "get_json", fake_get_json)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    cfg = {
        "base_url": "http://x", "request": {},
        "pagination": {"mode": "offset", "page_param": "$skip", "size_param": "$top",
                       "first_page": 1, "page_size": 5, "list_keys": ["value"]},
    }
    ep = {"name": "o", "path": "/o", "id_field": "Id"}
    assert fd.fetch_endpoint(cfg, ep, tmp_path, "", 0, None, None) == 5
    assert seen == [0, 2, 4, 5]
    ids = [json.loads(l)["Id"] for l in (tmp_path / "raw/o/o.jsonl").read_text().splitlines()]
    assert ids == [1, 2, 3, 4, 5]


def test_odata_date_filter():
    assert fd.odata_date_filter(None, "2023-01-01", None) is None
    assert fd.odata_date_filter("Announced", None, None) is None
    assert fd.odata_date_filter("Announced", "2023-01-01", "2024-01-01") == (
        "Announced ge 2023-01-01T00:00:00Z and Announced lt 2024-01-01T00:00:00Z")


def test_date_filter_is_sent_as_filter_param(tmp_path, monkeypatch):
    sent = []

    def fake_get_json(session, url, params, req_cfg):
        sent.append(dict(params))
        return {"value": []}

    monkeypatch.setattr(fd, "get_json", fake_get_json)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    cfg = {"base_url": "http://x", "request": {},
           "pagination": {"mode": "offset", "page_param": "$skip", "size_param": "$top",
                          "first_page": 1, "page_size": 50, "list_keys": ["value"]}}
    ep = {"name": "p", "path": "/p", "id_field": "Id", "date_field": "Announced",
          "params": {"$orderby": "Id"}}
    fd.fetch_endpoint(cfg, ep, tmp_path, "2023", 0, "2023-01-01", "2024-01-01")
    assert sent[0]["$filter"].startswith("Announced ge 2023-01-01T00:00:00Z")
    assert sent[0]["$orderby"] == "Id" and sent[0]["$skip"] == 0


def test_raw_odata_filter_is_sent(tmp_path, monkeypatch):
    sent = []

    def fake_get_json(session, url, params, req_cfg):
        sent.append(dict(params))
        return {"value": []}

    monkeypatch.setattr(fd, "get_json", fake_get_json)
    monkeypatch.setattr(fd.time, "sleep", lambda s: None)
    cfg = {"base_url": "http://x", "request": {},
           "pagination": {"mode": "offset", "page_param": "$skip", "size_param": "$top",
                          "first_page": 1, "page_size": 50, "list_keys": ["value"]}}
    ep = {"name": "p", "path": "/p", "id_field": "Id"}
    fd.fetch_endpoint(cfg, ep, tmp_path, "a", 0, None, None, "Id ge 10 and Id lt 20")
    assert sent[0]["$filter"] == "Id ge 10 and Id lt 20"
