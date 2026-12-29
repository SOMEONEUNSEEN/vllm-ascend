"""Collect public Recipes evidence for a selected probe matrix. No auth or redirects."""

import argparse
import json
import re
import socket
import ssl
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection, IncompleteRead
from pathlib import Path
from threading import Lock, local
from urllib.parse import parse_qsl, urlsplit

PROD = "recipes.vllm.ai"
LIMIT = 8 * 1024 * 1024
RETRY_DELAY = 0.25
MODEL = re.compile(r"[\w-][\w.-]*/[\w-][\w.:-]*", re.ASCII)
PARAMS = set(
    """hardware variant strategy nodes features fmode advanced preset point frontend kv_offload
kv_instances kv_instance dcp prefill_nodes decode_nodes prefill_mode decode_mode prefill_rank decode_rank
prefill_instance decode_instance pd_router pd_connector pd_transport pool_mode task""".split()
)


def public_query(raw):
    return bool(re.fullmatch(r"[A-Za-z0-9_.,%:+&=~-]{0,4096}", raw)) and all(
        k in PARAMS and re.fullmatch(r"[\w.,:+ ~-]*", v, re.ASCII)
        for k, v in parse_qsl(raw, keep_blank_values=True)
    )


def requests_for(args):
    matrix = json.loads(args.matrix.read_text(encoding="utf-8-sig"))
    if not isinstance(matrix, list) or not matrix:
        raise ValueError("Expected a nonempty probe matrix")
    entries = []
    for job in matrix:
        queries = job.get("queries", [])
        if not MODEL.fullmatch(job["id"]) or not isinstance(queries, list):
            raise ValueError("Expected org/model and an array of queries")
        entries.extend((job["id"], q) for q in queries or [""])
    pick = {int(n) for n in args.pick.split(",")} if args.pick else range(1, len(entries) + 1)
    if not pick or min(pick) < 1 or max(pick) > len(entries):
        raise ValueError("--pick uses 1-based matrix positions")

    preview = re.fullmatch(r"https://(vllm-recipes-[a-z0-9-]+\.vercel\.app)/?", args.preview)
    if not preview:
        raise ValueError("Use a verified https://vllm-recipes-....vercel.app origin")
    pre = preview[1]
    if not args.no_marker:
        yield ("pre", pre, "/preview.json", "marker", "preview.json")
    seen = set()
    for i in sorted(pick):
        model, query = entries[i - 1]
        # Validate decoded fields but send the original string, including repeated keys and empty values.
        raw = query.removeprefix("?")
        if not public_query(raw):
            raise ValueError(f"Non-public or unsupported selection query at position {i}")
        suffix = query if not query or query.startswith("?") else "?" + query
        for kind in ["json"] + (["md"] if args.markdown else []) + (["html"] if args.html else []):
            path = "/" + model + ("" if kind == "html" else "." + kind) + suffix
            if path in seen:
                continue
            seen.add(path)
            for site, host in (("pre", pre), ("prod", PROD)):
                yield site, host, path, kind, f"{site}-{i}.{kind}"


def check(kind, path, mime, body):
    text = body.decode("utf-8-sig")
    target = path.split("?")[0]
    if kind == "html":
        if (
            mime == "text/html"
            and target[1:] in text
            and re.search(r"<html\b", text, re.I)
            and not re.search(
                r"<title[^>]*>[^<]*(authentication|sign in|security checkpoint|not found|access denied)",
                text,
                re.I,
            )
        ):
            return "html"
    elif kind == "md":
        if mime in ("text/markdown", "text/plain") and text.startswith("# ") and target[1:-3] in text:
            return "md"
    elif mime == "application/json":
        obj = json.loads(text)
        if isinstance(obj, dict) and not obj.get("error"):
            if kind == "marker":
                if (
                    obj.get("repo")
                    and obj.get("pr")
                    and all(re.fullmatch(r"[0-9a-f]{40}", str(obj.get(k))) for k in ("sha", "tree_sha"))
                ):
                    return "marker"
            elif isinstance(obj.get("hf_id"), str) and MODEL.fullmatch(obj["hf_id"]):
                page = urlsplit(obj.get("page_url", "")).path
                direct = obj["hf_id"] == target[1:-5] or page == target[:-5]
                if not path.partition("?")[2] and obj.get("variants") and obj.get("model"):
                    return "static" if direct else "unexpected-content"
                sel = obj.get("selection")
                if isinstance(sel, dict) and sel.get("hardware") and obj.get("deploy_type"):
                    # Some renderer versions canonicalize a checkpoint URL to
                    # the parent. Preserve its bytes, but require a probe match.
                    if not direct:
                        return "parent-to-check" if page == "/" + obj["hf_id"] else "unexpected-content"
                    return "adjusted" if sel.get("adjusted") else "selection"
    return "unexpected-content"


def transient(exc):
    if isinstance(exc, socket.gaierror):
        return exc.errno == socket.EAI_AGAIN
    if isinstance(exc, ssl.SSLError):
        return (
            isinstance(exc, ssl.SSLEOFError)
            or getattr(exc, "reason", None) == "UNEXPECTED_EOF_WHILE_READING"
        )
    return isinstance(exc, (TimeoutError, ConnectionError, IncompleteRead))


def collect(args):
    jobs = list(requests_for(args))
    args.out.mkdir(parents=True)
    context = ssl.create_default_context()
    failed = Counter()
    lock = Lock()
    # Each worker handles only one origin. Reuse a TLS connection after
    # consuming a complete body; never reuse a partial or failed response.
    worker = local()
    connections = []
    # A long, healthy queue should not be cut short by the other site's timeouts.
    progress = dict.fromkeys(("pre", "prod"), time.monotonic())

    def fetch_once(job):
        site, host, path, kind, name = job
        record = dict(site=site, f=name, kind=kind, url="https://" + host + path, status=None, ok=False)
        record.update(
            at_utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"), attempted=False
        )
        with lock:
            if failed[site] >= 2 or time.monotonic() - progress[site] >= 3 * args.timeout:
                return dict(record, result="host-backoff" if failed[site] >= 2 else "host-stalled")
        record["attempted"] = True
        # Direct TLS only. No cookies, proxy credentials, automatic redirects or remote-selected paths.
        conn = getattr(worker, "connection", None)
        record["reused"] = conn is not None
        if conn is None:
            conn = HTTPSConnection(host, timeout=args.timeout, context=context)
            with lock:
                connections.append(conn)
        worker.connection = None
        try:
            conn.request("GET", path, headers={"User-Agent": "Recipes-Review/1.0"})
            response = conn.getresponse()
            record["status"] = response.status
            mime = response.headers.get_content_type()
            if response.status in (301, 302, 303, 307, 308):
                # Record a public same-site recipe destination, never request it implicitly.
                url = urlsplit(response.headers.get("Location", ""))
                if (
                    (not url.scheme or url.scheme == "https")
                    and (not url.netloc or url.netloc == host)
                    and url.path.startswith("/")
                    and MODEL.fullmatch(url.path[1:])
                    and public_query(url.query)
                    and not url.fragment
                ):
                    record["redirect"] = url.path + ("?" + url.query if url.query else "")
            rejection = response.status == 422 and kind == "json" and mime == "application/json"
            if response.status != 200 and not rejection:
                with lock:
                    failed[site] = 0
                return dict(record, result=f"http-{response.status}")
            data = response.read(LIMIT + 1)
            if response.length or (response.chunked and not response.isclosed()):
                if len(data) <= LIMIT:
                    raise IncompleteRead(data)
            if len(data) <= LIMIT and not response.will_close and response.isclosed():
                worker.connection = conn
            with lock:
                failed[site] = 0
                progress[site] = time.monotonic()
            if len(data) > LIMIT:
                return dict(record, result="oversize")
            if rejection:
                result = "rejected" if json.loads(data).get("error") else "unexpected-content"
            else:
                result = check(kind, path, mime, data)
        except (OSError, HTTPException) as exc:
            retryable = record["status"] in (None, 200) and transient(exc)
            if record["status"] is None or retryable:
                with lock:
                    failed[site] += 1
            return dict(record, result=type(exc).__name__, retryable=retryable)
        except (ValueError, AttributeError, TypeError, RecursionError):
            return dict(record, result="invalid-content")
        finally:
            if worker.connection is None:
                conn.close()
        if result != "unexpected-content":
            (args.out / name).write_bytes(data)
        return dict(record, result=result, ok=result in ("marker", "selection", "static", "md", "html"))

    def fetch(job, previous=None):
        start = time.monotonic()
        record = fetch_once(job)
        attempt = {k: record[k] for k in ("at_utc", "attempted", "status", "result")}
        attempt["elapsed_ms"] = round((time.monotonic() - start) * 1000)
        history = previous["attempts"] if previous else []
        if previous and not record["attempted"]:
            record = previous
        return dict(record, attempts=history + [attempt])

    def collect_site(site, workers):
        queue = [job for job in jobs if job[0] == site]
        with ThreadPoolExecutor(workers) as pool:
            records = dict(zip(queue, pool.map(fetch, queue)))
            if args.no_retry or any(
                r.get("retryable") is False and r["status"] is None for r in records.values()
            ):
                return records
            pending = [job for job, r in records.items() if r.get("retryable")]
            if not pending:
                return records
            pending.extend(job for job, r in records.items() if not r["attempted"])
            # One probe bounds the extra cost of a continuing outage, regardless of matrix size.
            time.sleep(RETRY_DELAY)
            failed[site] = 0
            progress[site] = time.monotonic()
            probe = pending.pop(0)
            records[probe] = fetch(probe, records[probe])
            if records[probe]["ok"] or records[probe]["result"] in (
                "adjusted",
                "rejected",
                "parent-to-check",
            ):
                retries = {job: pool.submit(fetch, job, records[job]) for job in pending}
                records.update((job, future.result()) for job, future in retries.items())
            return records

    # Reserve workers per host. One hanging origin cannot block the other queue or its retry.
    n = args.workers // 2
    try:
        with ThreadPoolExecutor(2) as sites:
            pre = sites.submit(collect_site, "pre", args.workers - n)
            prod = sites.submit(collect_site, "prod", n)
            by_job = pre.result() | prod.result()
    finally:
        for connection in connections:
            connection.close()
    records = [by_job[job] for job in jobs]
    # Keep missing dynamic inputs in the comparison, but bare JSON is a static catalogue.
    manifest = [r for r in records if r["kind"] == "json" and urlsplit(r["url"]).query]
    for name, rows in (("status.json", records), ("manifest.json", manifest)):
        (args.out / name).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(Counter(r["result"] for r in records)))
    return int(any(not r["ok"] for r in records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("out", type=Path, help="New directory for local evidence")
    parser.add_argument("--preview", required=True)
    parser.add_argument("--pick", help="Comma-separated 1-based indices across all queries")
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--html", action="store_true")
    parser.add_argument("--no-marker", action="store_true")
    parser.add_argument(
        "--no-retry", action="store_true", help="Disable the per-site transient connection retry"
    )
    parser.add_argument("--timeout", type=int, choices=range(1, 21), default=6)
    parser.add_argument("--workers", type=int, choices=range(2, 13), default=10)
    try:
        return collect(parser.parse_args())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
