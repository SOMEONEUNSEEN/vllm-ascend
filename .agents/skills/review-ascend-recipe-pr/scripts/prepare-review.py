"""Stage immutable Ascend recipe inputs, full and incremental diffs, and an entry plan.

Uses local Git objects. No fetch, checkout, hooks, or execution from the reviewed tree.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
OVERLAY = re.compile(r"recipes/overlays/([\w.-]+/[\w.:-]+)\.yaml")
DIFF = ("diff", "--no-ext-diff", "--no-textconv", "--no-color", "--ignore-submodules=none")


def git(repo, *args, data=None):
    return subprocess.run(
        ["git", "--no-lazy-fetch", "--no-replace-objects", "-C", repo, *args],
        input=data,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def commit(value):
    if not re.fullmatch("[0-9a-fA-F]{40}", value):
        raise ValueError("Use the full 40-character commit SHA from the PR snapshot")
    return value.lower()


def stage(repo, sha, directory):
    # Read exact blob bytes. No checkout filters, export-ignore, or symlink extraction.
    entries = git(repo, "ls-tree", "-rz", sha, "--", "recipes/").split(b"\0")
    files = []
    for entry in filter(None, entries):
        meta, raw = entry.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = raw.decode()
        parts = path.split("/")
        if (
            mode not in (b"100644", b"100755")
            or kind != b"blob"
            or parts[0] != "recipes"
            or any(p in ("", ".", "..") or "\\" in p or ":" in p for p in parts)
        ):
            raise ValueError(f"Unsupported source path or mode: {path!r}")
        target = directory / path
        if target.is_reserved() or not target.resolve().is_relative_to(directory):
            raise ValueError(f"Invalid destination: {path!r}")
        files.append((target, oid))
    if not files:
        raise ValueError(f"No recipes/ source at {sha}")
    stream = BytesIO(git(repo, "cat-file", "--batch", data=b"".join(oid + b"\n" for _, oid in files)))
    for target, oid in files:
        actual, kind, size = stream.readline().split()
        blob = stream.read(int(size))
        if actual != oid or kind != b"blob" or len(blob) != int(size) or stream.read(1) != b"\n":
            raise ValueError("Incomplete raw blob")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(blob)
    return git(repo, "rev-parse", sha + ":recipes").decode().strip()


def helper(name, *args):
    return subprocess.run(
        [sys.executable, "-X", "utf8", TOOLS / name, *args], stdout=subprocess.PIPE, check=False
    )


def precheck(out, path):
    head, base = out / "head" / path, out / "base" / path
    if not head.is_file():
        return {"path": path, "status": "removed"}
    result = helper("check-overlay-text.py", head, *(["--base", base] if base.is_file() else []))
    if result.returncode not in (0, 1) or not result.stdout:
        return {"path": path, "status": "error"}
    return json.loads(result.stdout)


def prepare(args):
    repo, out = args.repo.resolve(strict=True), args.out.resolve()
    base, head = commit(args.base), commit(args.head)
    old, include = None, args.include
    if args.previous:
        if re.fullmatch("[0-9a-fA-F]{40}", args.previous):
            old = commit(args.previous)
        else:
            previous = Path(args.previous)
            old = commit(json.loads((previous / "review.json").read_bytes())["head"])
            include = include or previous / "matrix.json"
    merge = commit(git(repo, "merge-base", "--all", base, head).decode().strip())
    out.mkdir()
    info = {"base": base, "head": head, "merge_base": merge, "previous": old}
    with ThreadPoolExecutor(4) as pool:
        staged = {
            side: pool.submit(stage, repo, sha, out / side)
            for side, sha in (("base", merge), ("head", head))
        }
        for name, start in (("pr", merge), ("delta", old)):
            if start:
                (out / (name + ".diff")).write_bytes(git(repo, *DIFF, start, head, "--"))
                paths = git(repo, *DIFF, "--no-renames", "--name-only", "-z", start, head, "--")
                info[name] = list(filter(None, paths.decode().split("\0")))
        for side, job in staged.items():
            info[side + "_recipes"] = job.result()
        overlays = [path for path in info["pr"] if OVERLAY.fullmatch(path)]
        models = [OVERLAY.fullmatch(path)[1] for path in overlays]
        if not models:
            raise ValueError("No standard Ascend overlays in pr.diff. Use the general review workflow.")
        jobs = [pool.submit(precheck, out, path) for path in overlays]
        plan = helper(
            "plan-queries.py",
            out / "base/recipes",
            out / "head/recipes",
            *models,
            *(["--include", include] if include else []),
            *(["--report", args.report] if args.report else []),
        )
        checks = [job.result() for job in jobs]
    (out / "text.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    info["candidates"] = {
        model: item.get("status", len(item.get("findings", []))) for model, item in zip(models, checks)
    }
    if plan.returncode == 0:
        info["queries"] = sum(len(row.get("queries") or [""]) for row in json.loads(plan.stdout))
        (out / "matrix.json").write_bytes(plan.stdout)
    else:
        info["plan_error"] = True
    (out / "review.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))
    return int(bool(plan.returncode or any(item.get("status") == "error" for item in checks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo", type=Path, help="Local vllm-ascend repository with all requested commits"
    )
    parser.add_argument("base", help="Current PR base SHA, not necessarily the merge base")
    parser.add_argument("head")
    parser.add_argument("out", type=Path, help="New directory under an existing temporary folder")
    parser.add_argument("--previous", help="Prior output directory or previous full head SHA")
    parser.add_argument(
        "--report", type=Path, help="Include explicit scenarios from a v1 Ascend CI report"
    )
    parser.add_argument(
        "--include", type=Path, help="Additional probe matrix, overrides prior matrix path"
    )
    try:
        raise SystemExit(prepare(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
