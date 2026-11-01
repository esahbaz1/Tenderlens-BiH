#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import requests
import yaml

log = logging.getLogger("fetch")



def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_session(cfg: dict) -> requests.Session:
    s = requests.Session()
    s.headers.update(
        {"Accept": "application/json", "User-Agent": "TenderLens-BiH student research project"}
    )
    s.headers.update(cfg.get("request", {}).get("headers") or {})
    return s


def get_json(session: requests.Session, url: str, params: dict, req_cfg: dict):
    """GET s retry/backoff logikom. Diže izuzetak tek kad se potroše pokušaji."""
    retries = req_cfg.get("max_retries", 5)
    timeout = req_cfg.get("timeout", 60)
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 30))
                log.warning("429 Too Many Requests, čekam %ss", wait)
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                raise requests.HTTPError(f"{r.status_code} server error", response=r)
            r.raise_for_status()  # ostali 4xx -> odmah greška (loš parametar, auth...)
            return r.json()
        except (requests.ConnectionError, requests.Timeout) as exc:
            err = exc
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code < 500:
                raise
            err = exc
        wait = min(2 ** attempt, 60)
        log.warning("Pokušaj %d/%d nije uspio (%s), čekam %ss", attempt, retries, err, wait)
        time.sleep(wait)
    raise RuntimeError(f"Neuspjelo nakon {retries} pokušaja: {url} {params}")


def odata_date_filter(field: str | None, date_from: str | None, date_to: str | None) -> str | None:
    """OData $filter po datumu: od (uključivo) do (isključivo), npr. 2023-01-01 .. 2024-01-01."""
    if not field or not (date_from or date_to):
        return None
    parts = []
    if date_from:
        parts.append(f"{field} ge {date_from}T00:00:00Z")
    if date_to:
        parts.append(f"{field} lt {date_to}T00:00:00Z")
    return " and ".join(parts)


def extract_records(payload, list_keys: list[str]) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in list_keys:
            if isinstance(payload.get(k), list):
                return payload[k]
        for v in payload.values():  # rezervno: prva lista u odgovoru
            if isinstance(v, list):
                return v
    return []


def record_key(rec: dict, id_field: str | None) -> str:
    if id_field and isinstance(rec, dict) and rec.get(id_field) is not None:
        return str(rec[id_field])
    blob = json.dumps(rec, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return "h:" + hashlib.sha1(blob).hexdigest()


def load_existing_keys(path: Path, id_field: str | None) -> set[str]:
    keys: set[str] = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    keys.add(record_key(json.loads(line), id_field))
                except json.JSONDecodeError:
                    continue  # nedovršen zadnji red nakon prekida
    return keys


# ------------------------------------------------------------ glavna logika
def fetch_endpoint(cfg, ep, out_dir: Path, tag, max_pages, date_from, date_to, extra_filter=None) -> int:
    pg = cfg["pagination"]
    req = cfg.get("request", {})
    session = build_session(cfg)

    suffix = f"_{tag}" if tag else ""
    data_path = out_dir / "raw" / ep["name"] / f"{ep['name']}{suffix}.jsonl"
    state_path = out_dir / "raw" / "_state" / f"{ep['name']}{suffix}.json"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    state = {"next_page": pg.get("first_page", 1), "done": False, "total": 0, "offset": 0}
    if state_path.exists():
        state.update(json.loads(state_path.read_text()))
        if state["done"]:
            log.info("%s%s je već završen (obrišite state fajl za ponovno preuzimanje)", ep["name"], suffix)
            return state["total"]
        log.info("Nastavljam od stranice %s", state["next_page"])

    seen = load_existing_keys(data_path, ep.get("id_field"))
    url = cfg["base_url"].rstrip("/") + ep["path"]
    page = state["next_page"]
    pages_done = 0
    empty_dup_pages = 0

    with open(data_path, "a", encoding="utf-8") as out:
        while True:
            params = dict(ep.get("params") or {})
            if pg.get("mode") == "offset":
                # OData: $skip = broj već primljenih zapisa (server može vratiti manje od $top)
                params[pg["page_param"]] = state["offset"]
            else:
                params[pg["page_param"]] = page
            params[pg["size_param"]] = pg["page_size"]
            if date_from and ep.get("date_param_from"):
                params[ep["date_param_from"]] = date_from
            if date_to and ep.get("date_param_to"):
                params[ep["date_param_to"]] = date_to
            flt = odata_date_filter(ep.get("date_field"), date_from, date_to)
            if extra_filter:
                flt = f"({flt}) and ({extra_filter})" if flt else extra_filter
            if flt:
                params["$filter"] = f"({params['$filter']}) and {flt}" if params.get("$filter") else flt

            payload = get_json(session, url, params, req)
            records = extract_records(payload, pg.get("list_keys", []))
            if not records:
                state["done"] = True
                log.info("Prazna stranica %s -> kraj.", page)
                break

            state["offset"] += len(records)
            new = 0
            for rec in records:
                k = record_key(rec, ep.get("id_field"))
                if k in seen:
                    continue
                seen.add(k)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new += 1
            out.flush()

            state["total"] += new
            log.info("%s stranica %s: %d zapisa (%d novih), ukupno %d",
                     ep["name"], page, len(records), new, state["total"])

            # zaštita: API ignoriše page parametar i vraća uvijek istu stranicu
            empty_dup_pages = empty_dup_pages + 1 if new == 0 else 0
            if empty_dup_pages >= 2:
                log.warning("2 uzastopne stranice bez novih zapisa - stajem (provjeri paginaciju!)")
                state["done"] = True
                break

            page += 1
            pages_done += 1
            state["next_page"] = page
            state_path.write_text(json.dumps(state))
            if max_pages and pages_done >= max_pages:
                log.info("Dostignut --max-pages=%d (probni uzorak).", max_pages)
                break
            time.sleep(req.get("sleep_between_requests", 0.5))

    state_path.write_text(json.dumps(state))
    log.info("GOTOVO %s%s: %d zapisa -> %s", ep["name"], suffix, state["total"], data_path)
    return state["total"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config/endpoints.yaml")
    ap.add_argument("--endpoint", required=True, help="name iz config/endpoints.yaml ili 'all'")
    ap.add_argument("--out-dir", required=True, help="npr. /content/drive/MyDrive/TenderLens/data")
    ap.add_argument("--max-pages", type=int, default=0, help="0 = bez ograničenja (probni uzorak: 2)")
    ap.add_argument("--date-from")
    ap.add_argument("--date-to")
    ap.add_argument("--filter", dest="odata_filter",
                    help='sirovi OData $filter, npr. "Id ge 1030000 and Id lt 1100000" (podjela po Id-u)')
    ap.add_argument("--sleep", type=float, default=None,
                    help="pauza između zahtjeva u sekundama (prepisuje config, npr. 0.1)")
    ap.add_argument("--tag", default="", help="sufiks fajla, npr. 2023 (da više osoba ne piše u isti fajl)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "logs" / "fetch.log", encoding="utf-8")],
    )

    cfg = load_config(args.config)
    if args.sleep is not None:
        cfg.setdefault("request", {})["sleep_between_requests"] = args.sleep
    eps = cfg["endpoints"] if args.endpoint == "all" else [e for e in cfg["endpoints"] if e["name"] == args.endpoint]
    if not eps:
        log.error("Endpoint '%s' ne postoji u %s", args.endpoint, args.config)
        return 1
    for ep in eps:
        if "TODO" in ep["path"]:
            log.error("Endpoint '%s' još ima TODO putanju - popunite config/endpoints.yaml.", ep["name"])
            return 1
        fetch_endpoint(cfg, ep, out_dir, args.tag, args.max_pages, args.date_from, args.date_to,
                       args.odata_filter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
