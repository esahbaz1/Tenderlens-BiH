#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
import yaml

DOCS_URL = "https://open.ejn.gov.ba/docs/index.html"
CANDIDATE_PATHS = [
    "/docs/v1/swagger.json",
    "/swagger/v1/swagger.json",
    "/docs/v1/swagger.json",
    "/docs/swagger.json",
    "/docs/openapi.json",
    "/docs/openapi.yaml",
    "/swagger.json",
    "/openapi.json",
    "/openapi.yaml",
    "/api-docs",
    "/v3/api-docs",
]
HEADERS = {"User-Agent": "TenderLens-BiH student research project"}
SPEC_RE = re.compile(r"""["'(=]\s*([^"'()\s<>]+\.(?:json|ya?ml))""", re.I)
SRC_RE = re.compile(r"""src=["']([^"']+\.js)["']""", re.I)


def get(url: str, timeout: int = 30) -> requests.Response | None:
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        return r if r.ok else None
    except requests.RequestException as exc:
        print(f"  [!] {url} -> {exc}")
        return None


def parse_spec(text: str) -> dict | None:
    for loader in (json.loads, yaml.safe_load):
        try:
            data = loader(text)
            if isinstance(data, dict) and ("paths" in data):
                return data
        except Exception:
            continue
    return None


def find_spec(docs_url: str) -> tuple[str, dict] | None:
    origin = "{0.scheme}://{0.netloc}".format(urlparse(docs_url))
    candidates: list[str] = []

    page = get(docs_url)
    if page is not None:
        html = page.text
        candidates += [urljoin(docs_url, m) for m in SPEC_RE.findall(html)]
        # Swagger UI često drži URL u zasebnom .js fajlu (npr. swagger-initializer.js)
        for src in SRC_RE.findall(html):
            js = get(urljoin(docs_url, src))
            if js is not None:
                candidates += [urljoin(docs_url, m) for m in SPEC_RE.findall(js.text)]
    candidates = [origin + p for p in CANDIDATE_PATHS] + candidates
    candidates = [c for c in candidates if re.fullmatch(r"https?://[\w./:%~\-]+", c)]

    seen = set()
    for url in candidates:
        if url in seen:
            continue
        seen.add(url)
        print(f"Probam: {url}")
        r = get(url)
        if r is None:
            continue
        spec = parse_spec(r.text)
        if spec:
            return url, spec
    return None


def summarize(spec: dict) -> str:
    lines = []
    info = spec.get("info", {})
    lines.append(f"# {info.get('title', 'API')} (verzija {info.get('version', '?')})\n")
    if info.get("description"):
        lines.append(info["description"].strip() + "\n")
    servers = [s.get("url") for s in spec.get("servers", [])] or [spec.get("basePath", "")]
    lines.append(f"**Serveri / basePath:** {', '.join(map(str, servers))}\n")
    if spec.get("security") or spec.get("components", {}).get("securitySchemes"):
        lines.append("**Autentikacija:** specifikacija navodi sigurnosne šeme - provjeriti ručno!\n")
    lines.append("## Endpointi\n")
    for path, methods in sorted(spec.get("paths", {}).items()):
        for method, op in methods.items():
            if method.lower() not in {"get", "post", "put", "delete", "patch"}:
                continue
            lines.append(f"### `{method.upper()} {path}`")
            if op.get("summary") or op.get("description"):
                lines.append((op.get("summary") or op.get("description")).strip())
            params = op.get("parameters", [])
            if params:
                lines.append("\n| parametar | gdje | obavezan | tip | opis |\n|---|---|---|---|---|")
                for p in params:
                    schema = p.get("schema", {})
                    typ = schema.get("type", p.get("type", ""))
                    desc = (p.get("description") or "").replace("\n", " ")
                    lines.append(
                        f"| {p.get('name')} | {p.get('in')} | {p.get('required', False)} | {typ} | {desc} |"
                    )
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs-url", default=DOCS_URL)
    ap.add_argument("--spec-url", help="Direktan link na OpenAPI json/yaml, ako je poznat")
    ap.add_argument("--out", default="data/api_spec")
    args = ap.parse_args()

    if args.spec_url:
        r = get(args.spec_url)
        spec = parse_spec(r.text) if r is not None else None
        found = (args.spec_url, spec) if spec else None
    else:
        found = find_spec(args.docs_url)

    if not found:
        print("\nSpecifikacija nije pronađena automatski.")
        print("Otvorite dokumentaciju u pregledniku (F12 -> Network), nađite .json/.yaml")
        print("i pokrenite ponovo sa --spec-url <link>.")
        return 1

    url, spec = found
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "openapi.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    md = summarize(spec)
    (out / "endpoints.md").write_text(md, encoding="utf-8")
    print(f"\nSpecifikacija: {url}")
    print(f"Sačuvano u {out}/openapi.json i {out}/endpoints.md\n")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
