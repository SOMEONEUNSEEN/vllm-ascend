"""Fetch one Recipes CI report from an explicit completed GitHub Actions run."""

import argparse
import hashlib
import io
import json
import re
import runpy
import stat
import subprocess
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

NAME = "ascend-recipe-configurations"
MAX_BYTES = 64 * 1024 * 1024


def api(path):
    result = subprocess.run(
        ["gh", "api", "--hostname", "github.com", "--method", "GET", path],
        capture_output=True,
        timeout=60,
    )
    if result.returncode:
        raise ValueError(f"gh GET {path} failed: {result.stderr.decode(errors='replace')[:200]}")
    return result.stdout


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("missing timezone")
    return dt


def select_artifact(run, listing, run_id):
    if run["id"] != run_id or run["status"] != "completed" or run["run_attempt"] < 1:
        raise ValueError("expected the specified completed run and a positive attempt")
    if not re.fullmatch("[0-9a-fA-F]{40}", run["head_sha"]):
        raise ValueError("invalid run head_sha")
    if listing["total_count"] != len(listing["artifacts"]):
        raise ValueError("incomplete artifact listing")
    matches = [row for row in listing["artifacts"] if row["name"] == NAME]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one {NAME} artifact, found {len(matches)}")
    artifact = matches[0]
    if artifact["expired"] is not False or not 0 < artifact["size_in_bytes"] <= MAX_BYTES:
        raise ValueError("expired, empty or oversized artifact")
    source = artifact["workflow_run"]
    if source["id"] != run_id or source["head_sha"] != run["head_sha"]:
        raise ValueError("artifact run or head mismatch")
    # The artifact endpoint can include uploads from previous attempts of the same run.
    created = timestamp(artifact["created_at"])
    if not timestamp(run["run_started_at"]) <= created <= timestamp(run["updated_at"]):
        raise ValueError("artifact outside the current attempt's time window")
    if source.get("run_attempt", run["run_attempt"]) != run["run_attempt"]:
        raise ValueError("artifact attempt mismatch")
    return artifact


def read_report(data, artifact, metadata):
    if len(data) != artifact["size_in_bytes"]:
        raise ValueError("archive size mismatch")
    actual = "sha256:" + hashlib.sha256(data).hexdigest()
    metadata["archive_digest"] = actual
    expected = artifact.get("digest")
    if not expected:
        metadata["needs_followup"].append("GitHub digest unavailable. Archive integrity unverified.")
    elif expected.lower() != actual:
        raise ValueError("archive digest mismatch or unsupported algorithm")
    metadata["digest_check"] = "match" if expected else "unknown"
    # Never use archive paths for filesystem operations.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        reports = [f for f in archive.infolist() if f.orig_filename == "report.json"]
        if len(reports) != 1:
            raise ValueError("expected a unique report.json at the ZIP root")
        entry = reports[0]
        if entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("unsupported report compression")
        if (
            stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
            or entry.file_size > MAX_BYTES
        ):
            raise ValueError("invalid report file type or size")
        return archive.read(entry)


def fetch(repo, run_id, metadata):
    actions = f"repos/{repo}/actions"
    path = f"{actions}/runs/{run_id}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        listing = pool.submit(api, f"{path}/artifacts?name={NAME}&per_page=100")
        run = json.loads(api(path))
        keys = (
            "id",
            "html_url",
            "path",
            "event",
            "head_sha",
            "run_attempt",
            "run_started_at",
            "updated_at",
            "status",
            "conclusion",
        )
        metadata["run"] = {key: run.get(key) for key in keys}
        artifact = select_artifact(run, json.loads(listing.result()), run_id)
    keys = ("id", "name", "created_at", "expires_at", "size_in_bytes", "digest", "workflow_run")
    metadata["artifact"] = {key: artifact.get(key) for key in keys}
    metadata["attempt_evidence"] = "run ID, head SHA and upload time within current attempt"
    data = api(f"{actions}/artifacts/{int(artifact['id'])}/zip")
    raw = read_report(data, artifact, metadata)
    index_report = runpy.run_path(str(Path(__file__).resolve().with_name("ci-coverage.py")))[
        "index_report"
    ]
    index = index_report(json.loads(raw), [], None)
    for key in ("created_at", "renderer_sha", "mode", "summary", "provenance", "baseline_provenance"):
        metadata[key] = index[key]
    metadata["sources_without_sha"] = [k for k, v in index["provenance"].items() if not v["sha"]]
    metadata["report_sha256"] = hashlib.sha256(raw).hexdigest()
    metadata["scope"] = (
        "Run head does not establish the tested checkout. Check logs and compare target model inputs "
        "and workers with ci-coverage.py before reuse."
    )
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", type=int, metavar="RUN_ID")
    parser.add_argument("directory", type=Path, metavar="NEW_DIR")
    parser.add_argument("--repo", default="vllm-project/vllm-ascend")
    args = parser.parse_args()
    if args.run_id < 1 or not re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", args.repo):
        parser.error("expected a positive run ID and owner/repo")
    if args.directory.exists():
        parser.error("NEW_DIR already exists")
    metadata = {"repo": args.repo, "run_id": args.run_id, "needs_followup": []}
    try:
        raw = fetch(args.repo, args.run_id, metadata)
        metadata["fetched_at"] = datetime.now(timezone.utc).isoformat()
        metadata["status"] = "unverified" if metadata["needs_followup"] else "downloaded"
        args.directory.mkdir(parents=True)
        (args.directory / "report.json").write_bytes(raw)
        (args.directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        RuntimeError,
        EOFError,
        subprocess.TimeoutExpired,
        zipfile.BadZipFile,
        zlib.error,
    ) as exc:
        metadata["status"] = "unavailable"
        metadata["needs_followup"].append(str(exc)[:300])
        print(json.dumps(metadata))
        return 2
    print(json.dumps(metadata))
    return int(bool(metadata["needs_followup"]))


if __name__ == "__main__":
    raise SystemExit(main())
