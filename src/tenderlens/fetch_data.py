from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path

import requests
import yaml

log = logging.getLogger("fetch")
PART_RE = re.compile(r"part-(\d+)_(\d+)_(\d+)_(\d+)\.jsonl\.gz$")  


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_session(cfg: dict) -> requests.Session:
    s = requests.Session()
    s.headers.update({"Accept": "application/json", "User-Agent": "TenderLens-BiH student research project"})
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
            r.raise_for_status()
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


def odata_date_filter(field, date_from, date_to):
    if not field or not (date_from or date_to):
        return None
    parts = []
    if date_from:
        parts.append(f"{field} ge {date_from}T00:00:00Z")
    if date_to:
        parts.append(f"{field} lt {date_to}T00:00:00Z")
    return " and ".join(parts)


def extract_records(payload, list_keys):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in list_keys:
            if isinstance(payload.get(k), list):
                return payload[k]
        for v in payload.values():
            if isinstance(v, list):
                return v
    return []


class Api:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = cfg["base_url"].rstrip("/")
        self.req = cfg.get("request", {})
        self.session = build_session(cfg)

    def get(self, path: str, params: dict):
        r = get_json(self.session, self.base + path, params, self.req)
        time.sleep(self.req.get("sleep_between_requests", 0))
        return r

    def count(self, entity: str, flt: str | None = None):
        p = {"$top": 1, "$count": "true"}
        if flt:
            p["$filter"] = flt
        return self.get(f"/{entity}", p).get("@odata.count")

    def max_id(self, entity: str) -> int:
        return int(self.get(f"/{entity}", {"$top": 1, "$orderby": "Id desc"})["value"][0]["Id"])

    def find_threshold(self, entity: str, wrong_cond: str, tol: int = 200) -> int:
        """Najmanji X takav da je broj 'pogrešnih' zapisa s Id >= X najviše tol."""
        lo, hi = 1, self.max_id(entity)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.count(entity, f"Id ge {mid} and {wrong_cond}") <= tol:
                hi = mid
            else:
                lo = mid + 1
        return lo


class Store:

    def __init__(self, out_dir, hf_repo: str | None = None):
        self.out = Path(out_dir)
        self.tmp = self.out / "tmp"
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.hf_repo = hf_repo
        self.api = None
        if hf_repo:
            from huggingface_hub import HfApi
            self.api = HfApi(token=os.environ.get("HF_TOKEN"))
            self.api.create_repo(hf_repo, repo_type="dataset", private=True, exist_ok=True)

    def list(self, prefix: str) -> list[str]:
        if self.api:
            return [f for f in self.api.list_repo_files(self.hf_repo, repo_type="dataset") if f.startswith(prefix)]
        base = self.out / "store"
        if not base.exists():
            return []
        rel = (p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file())
        return [f for f in rel if f.startswith(prefix)]

    def put(self, local: Path, remote: str):
        local = Path(local)
        if self.api:
            for attempt in range(1, 9):
                try:
                    self.api.upload_file(path_or_fileobj=str(local), path_in_repo=remote,
                                         repo_id=self.hf_repo, repo_type="dataset",
                                         commit_message=f"add {remote}")
                    break
                except Exception as e:
                    wait = min(90, 10 * attempt)
                    log.warning("upload %s nije uspio (%s: %s), ponovo za %ss",
                                remote, type(e).__name__, str(e)[:100], wait)
                    time.sleep(wait)
            else:
                raise RuntimeError(f"upload nije uspio: {remote}")
            local.unlink(missing_ok=True)
        else:
            dest = self.out / "store" / remote
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(local), dest)


def fetch_endpoint(api: Api, ep: dict, store: Store, flt: str | None = None, tag: str = "",
                   shard_records: int = 25_000, max_pages: int = 0,
                   date_from: str | None = None, date_to: str | None = None) -> bool:
    """Vraća True ako je tabela kompletna. Nastavlja od zadnjeg shard-a u pohrani."""
    pg = api.cfg.get("pagination", {})
    page_size = pg.get("page_size", 50)
    idf = ep.get("id_field", "Id")
    name = ep["name"] + (f"_{tag}" if tag else "")
    prefix = f"data/{name}/"

    files = store.list(prefix)
    if prefix + "_DONE.json" in files:
        log.info("[%s] već završeno", name)
        return True
    last = n = got = 0
    for f in files:
        m = PART_RE.search(f)
        if m:
            n = max(n, int(m[1])); last = max(last, int(m[3])); got += int(m[4])

    conds = []
    d= odata_date_filter(ep.get("date_field"), date_from, date_to)
    if d:
        conds.append(d)
    if flt:
        conds.append(flt)
    expected = api.count(ep["path"].lstrip("/"), " and ".join(f"({c})" for c in conds) or None)
    log.info("[%s] očekivano %s | nastavlja od %s > %s (već %s)", name, f"{expected:,}" if expected else "?", idf, last, f"{got:,}")

    state = {"buf": [], "n": n, "got": got}

    def flush():
        buf = state["buf"]
        if not buf:
            return
        num = state["n"] + 1
        fname = f"part-{num:05d}_{buf[0][idf]}_{buf[-1][idf]}_{len(buf)}.jsonl.gz"
        local = store.tmp / f"{name}_{fname}"
        with gzip.open(local, "wt", encoding="utf-8") as fh:
            for r in buf:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        store.put(local, prefix + fname)
        state["n"] = num
        state["got"] += len(buf)
        state["buf"] = []
        log.info("[%s] shard %d poslan | %s/%s", name, num, f"{state['got']:,}", f"{expected:,}" if expected else "?")

    pages = 0
    try:
        while True:
            c = conds + [f"{idf} gt {last}"]
            params = {"$filter": " and ".join(f"({x})" for x in c),
                      "$orderby": f"{idf} asc", "$top": page_size}
            recs = extract_records(api.get(ep["path"], params), pg.get("list_keys", []))
            if not recs:
                break
            if idf not in recs[0]:
                raise RuntimeError(f"{name}: zapis nema kolonu '{idf}', podesi id_field u configu")
            new_last = int(recs[-1][idf])
            if new_last <= last:
                raise RuntimeError(f"{name}: paginacija ne napreduje (Id {new_last} <= {last})")
            state["buf"] += recs
            last = new_last
            pages += 1
            if len(state["buf"]) >= shard_records:
                flush()
            if max_pages and pages >= max_pages:
                flush()
                log.info("[%s] dostignut --max-pages=%d (probni uzorak)", name, max_pages)
                return False
    except BaseException:
        try:
            flush() 
        except Exception as e:
            log.error("flush nije uspio: %s", e)
        raise
    flush()

    got = state["got"]
    ok = expected is None or got >= expected * 0.995
    if not ok:
        log.error("[%s] !!! preuzeto %s od očekivanih %s, nije označeno gotovim", name, f"{got:,}", f"{expected:,}")
        return False
    done = store.tmp / f"done_{name}.json"
    done.write_text(json.dumps({"expected": expected, "got": got, "filter": flt}))
    store.put(done, prefix + "_DONE.json")
    log.info("[%s] GOTOVO %s/%s", name, f"{got:,}", f"{expected:,}" if expected else "?")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default="config/endpoints.yaml")
    ap.add_argument("--endpoint", required=True, help="name, više njih odvojeno zarezom, ili 'all'")
    ap.add_argument("--out-dir", required=True, help="lokalni radni folder, npr. /content/work")
    ap.add_argument("--hf-repo", default=None, help="USER/repo (treba env HF_TOKEN); bez toga piše lokalno")
    ap.add_argument("--filter", dest="odata_filter", help='OData $filter, npr. "Id ge 2229325"')
    ap.add_argument("--tag", default="", help="sufiks (da više osoba ne piše u isti folder)")
    ap.add_argument("--date-from")
    ap.add_argument("--date-to")
    ap.add_argument("--shard-records", type=int, default=25_000)
    ap.add_argument("--max-pages", type=int, default=0, help="0 = bez ograničenja (proba: 3)")
    ap.add_argument("--sleep", type=float, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "logs" / "fetch.log", encoding="utf-8")])

    cfg = load_config(args.config)
    if args.sleep is not None:
        cfg.setdefault("request", {})["sleep_between_requests"] = args.sleep
    wanted = [w.strip() for w in args.endpoint.split(",")]
    eps = cfg["endpoints"] if wanted == ["all"] else [e for e in cfg["endpoints"] if e["name"] in wanted]
    if wanted != ["all"] and len(eps) != len(set(wanted)):
        log.error("Nepoznati endpointi: %s", set(wanted) - {e["name"] for e in eps})
        return 1

    api, store = Api(cfg), Store(out_dir, args.hf_repo)
    failed = []
    for ep in eps:
        try:
            if not fetch_endpoint(api, ep, store, args.odata_filter, args.tag, args.shard_records,
                                  args.max_pages, args.date_from, args.date_to):
                failed.append(ep["name"])
        except Exception as exc:
            log.error("[%s] GREŠKA: %s", ep["name"], exc)
            failed.append(ep["name"])
    if failed:
        log.error("Nije završeno: %s (pokreni ponovo)", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())