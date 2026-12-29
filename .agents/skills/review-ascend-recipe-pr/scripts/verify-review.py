"""Run an inspected Ascend review plan and its independent evidence checks together."""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TOOLS = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def run(out, filename, tool, *args, cwd=None):
    started = time.monotonic()
    runtime = ["node"] if tool.endswith(".mjs") else [sys.executable, "-X", "utf8"]
    dest = out / filename
    with dest.open("xb") as stdout, dest.with_suffix(".log").open("xb") as stderr:
        try:
            code = subprocess.run(
                [*runtime, TOOLS / tool, *args], cwd=cwd, stdout=stdout, stderr=stderr
            ).returncode
        except OSError as error:
            stderr.write(str(error).encode())
            code = 2
    return {"exit": code, "seconds": round(time.monotonic() - started, 2)}


def matrix(work, out, models, report, public, stages):
    # Merge the explicit public requests locally too. Never send CI or local-only inputs online.
    source = read(work / "matrix.json")
    if public:
        if not isinstance(public, list):
            raise ValueError("Invalid public request list")
        seen = {(g["id"], q) for g in source for q in g.get("queries") or [""]}
        for group in public:
            extra = []
            for query in group.get("queries") or [""]:
                key = group["id"], query
                if key not in seen:
                    extra.append(query)
                    seen.add(key)
            if extra:
                source.append({"id": group["id"], "queries": extra})
    path = out / "requests.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    if report:
        stages["plan"] = run(
            out,
            "expanded.json",
            "plan-queries.py",
            work / "base/recipes",
            work / "head/recipes",
            *models,
            "--include",
            path,
            "--report",
            report,
        )
        if stages["plan"]["exit"] == 0:
            return out / "expanded.json"
    return path


def verify(args):
    work = args.work.resolve()
    meta = read(work / "review.json")
    models = list(meta["candidates"])
    public = read(args.public) if args.public else None
    if args.public and (not isinstance(public, list) or not public):
        raise ValueError("Expected a nonempty public request list")
    out = (args.out or work / "verification").resolve()
    out.mkdir()
    stages = {}
    summary = {
        "head": meta["head"],
        "merge_base": meta["merge_base"],
        "output": str(out),
        "stages": stages,
    }
    pair = out / "pair"
    probe = pair / "probe-head.json"
    with ThreadPoolExecutor(1) as pool:
        if args.public:
            # Only send the reviewed public list. Both local and online checks
            # use this exact snapshot even if the caller edits the original.
            planned = out / "public.json"
            planned.write_text(json.dumps(public), encoding="utf-8")
            sites = pool.submit(
                run,
                out,
                "sites.json",
                "fetch-sites.py",
                planned,
                out / "sites",
                "--preview",
                args.preview,
                "--markdown",
                "--html",
            )
        plan = matrix(work, out, models, args.report, public, stages)
        flags = ["--removed-device", args.removed_device] if args.removed_device else []
        stages["replay"] = run(
            out,
            "replay.json",
            "replay-pair.mjs",
            "--source",
            "vllm-ascend",
            "--markdown",
            *flags,
            plan,
            work / "base/recipes",
            work / "head/recipes",
            pair,
            cwd=args.renderer,
        )
        complete = (out / "replay.json").stat().st_size and (pair / "diff.json").exists()
        if complete:
            diff = read(out / "replay.json")
            summary.update(
                counts=diff["counts"],
                transitions=diff["transitions"],
                model_errors=[m["id"] for m in diff["models"] if m.get("modelError")],
            )
            counts = Counter()
            for model in diff["models"]:
                for group in model.get("groups", []):
                    for flag in group.get("headFlags", []):
                        counts[flag] += len(group["indices"])
            summary["flags"] = dict(counts)
        else:
            summary["incomplete_replay"] = True
        if args.report:
            flags = ["--renderer-sha", args.renderer_sha] if args.renderer_sha else []
            if complete:
                flags += ["--probe", probe, "--assembled", pair / "head-work/.content/latest"]
            stages["ci"] = run(
                out,
                "coverage.json",
                "ci-coverage.py",
                args.report,
                *models,
                "--recipes",
                work / "head/recipes",
                *flags,
            )
            if (out / "coverage.json").stat().st_size:
                ci = read(out / "coverage.json")
                summary["ci"] = {k: ci.get(k) for k in ("status", "renderer_check", "file_gaps")}
                summary["workers"] = {
                    name: {"rows": len(m["results"]), "unmatched": m.get("unmatched_rows")}
                    for name, m in ci.get("models", {}).items()
                }
        manifest = args.responses
        if args.public:
            stages["sites"] = sites.result()
            manifest = out / "sites/manifest.json"
            if (out / "sites.json").stat().st_size:
                summary["sites"] = read(out / "sites.json")
        if complete and manifest and manifest.is_file() and (rows := read(manifest)):
            details = out / "fields.json"
            flags = ["--by-request", "--details", details] if all(row.get("url") for row in rows) else []
            if args.contains:
                flags += ["--contains", args.contains]
            if args.expect_pairs:
                flags += ["--expect-pairs", str(args.expect_pairs)]
            stages["deployment"] = run(
                out, "deployment.md", "deployment-table.py", probe, manifest, *flags
            )
            if details.is_file():
                summary["field_gaps"] = [r["entry"] for r in read(details) if r["differences"]]
            summary["deployment"] = [
                line
                for line in (out / "deployment.md").read_text(encoding="utf-8").splitlines()
                if line.startswith(("- 预览可比", "- 生产可比"))
            ]
        elif manifest and (
            not manifest.is_file() or (complete and (args.expect_pairs or args.responses))
        ):
            summary["missing_manifest"] = True
    result = json.dumps(summary, ensure_ascii=False)
    (out / "summary.json").write_text(result, encoding="utf-8")
    print(result)
    return int(
        bool(
            not complete
            or summary.get("missing_manifest")
            or summary.get("field_gaps")
            or any(v["exit"] for v in stages.values())
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Reviewed prepare-review.py directory")
    parser.add_argument("renderer", type=Path, help="Trusted, prepared Recipes renderer")
    parser.add_argument("--out", type=Path, help="Fresh evidence directory, default WORK/verification")
    parser.add_argument("--report", type=Path, help="Validated CI report.json")
    parser.add_argument("--renderer-sha")
    parser.add_argument(
        "--public", type=Path, help="Explicit public-only probe matrix to send to both sites"
    )
    parser.add_argument("--preview", help="Verified public Ascend preview origin")
    parser.add_argument(
        "--responses", type=Path, help="Saved response manifest instead of live requests"
    )
    parser.add_argument("--expect-pairs", type=int)
    parser.add_argument("--removed-device")
    parser.add_argument("--contains")
    args = parser.parse_args()
    if bool(args.public) != bool(args.preview) or (args.public and args.responses):
        parser.error("Choose --public with --preview, --responses, or local checks only")
    if args.renderer_sha and not args.report:
        parser.error("--renderer-sha requires --report")
    if args.expect_pairs is not None and (args.expect_pairs < 1 or not (args.public or args.responses)):
        parser.error("--expect-pairs requires a positive count and deployment inputs")
    try:
        raise SystemExit(verify(args))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
