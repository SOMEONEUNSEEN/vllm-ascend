"""Index an offline validate-ascend v1 report. Exit 0 means located, not CI success."""

import argparse
import hashlib
import json
import re
from pathlib import Path


SHA = re.compile(r"[0-9a-fA-F]{40}")
DIMS = ("hardware", "variant", "strategy", "preset", "point")
RESULT = (*DIMS, "status", "frontend", "nodes", "pdNodes", "router")
CATEGORIES = ("additions", "existing", "resolved", "blocking")


def require(condition, field):
    if not condition:
        raise ValueError(field)


def rows(report, key, model):
    require(isinstance(report[key], list), key)
    for i, row in enumerate(report[key]):
        require(isinstance(row["model"], str), key)
        if row["model"] == model:
            yield i, row


def model_index(report, model):
    inputs = [
        {k: v for k, v in row.items() if k in ("recipe_sha256", "overlay_sha256", "assembled_sha256")}
        for _, row in rows(report, "inputs", model)
    ]
    for item in inputs:
        require("assembled_sha256" in item and len(item) >= 2, "inputs")
        require(all(re.fullmatch(r"[a-f0-9]{64}", v) for v in item.values()), "inputs.sha256")
    results, by_dims = [], {}
    for i, row in rows(report, "results", model):
        key = tuple(row[k] for k in DIMS)
        require(all(isinstance(k, str) and k for k in key[:3]), "hardware/variant/strategy")
        require(key not in by_dims and row["status"] in ("pass", "fail", "warning"), "results")
        by_dims[key] = i
        workers = row["workers"]
        require(isinstance(workers, list) and workers, "workers")
        roles = [worker["role"] for worker in workers]
        require(all(isinstance(role, str) and role for role in roles), "role")
        results.append([i, *(row.get(k) for k in RESULT), roles])
    require(len(inputs) <= 1 and (inputs or not results), "inputs")
    issues = []

    def findings(source, category):
        # Same message can have different evidence. Keep each original array index.
        refs = []
        for i, row in rows(source, category, model):
            issue = {k: row[k] for k in ("code", "severity", "message")}
            issue["role"] = row.get("role")
            if issue not in issues:
                issues.append(issue)
            # Source errors can lack a result. Resolved issues belong to the baseline.
            dims = {k: row.get(k) for k in DIMS}
            ref = None if category == "resolved" else by_dims.get(tuple(dims.values()))
            refs.append([i, issues.index(issue), dims if ref is None else ref])
        return refs

    skipped = [
        {"index": i, **{k: row[k] for k in (*DIMS, "reason") if k in row}}
        for i, row in rows(report, "skipped", model)
    ]
    current = findings(report, "findings")
    comparison = {key: findings(report["comparison"], key) for key in CATEGORIES}
    for issue in issues:
        if len(issue["message"]) > 180:
            issue["message"] = issue["message"][:180] + "…"
    return {
        "status": "indexed" if results else "no_results" if inputs or current or skipped else "missing",
        "inputs": inputs,
        "results": results,
        "issues": issues,
        "findings": current,
        "skipped": skipped,
        "comparison": comparison,
    }


def sources(data):
    return {
        name: {k: row.get(k) for k in ("repo", "path", "role", "sha", "local")}
        for name, row in data.items()
    }


def index_report(report, models, expected):
    require(report["version"] == 1 and report["mode"] in ("strict", "no-new-errors"), "version/mode")
    require(SHA.fullmatch(report["renderer_sha"]), "renderer_sha")
    require(isinstance(report["coverage"], str) and isinstance(report["limitations"], list), "scope")
    require(isinstance(report["provenance"], dict) and report["provenance"], "provenance")
    summary = report["summary"]
    require(summary["models"] == len(report["inputs"]), "summary.models")
    require(summary["scenarios"] == len(report["results"]), "summary.scenarios")
    require(summary["blocking"] == len(report["comparison"]["blocking"]), "summary.blocking")
    output = {
        k: report[k]
        for k in ("version", "created_at", "renderer_sha", "mode", "summary", "coverage", "limitations")
    }
    baseline = report["baseline_provenance"]
    output["provenance"] = sources(report["provenance"])
    output["baseline_provenance"] = (
        "same_as_head" if baseline == report["provenance"] else sources(baseline) if baseline else None
    )
    mismatch = bool(expected and expected.lower() != report["renderer_sha"].lower())
    output["renderer_check"] = "mismatch" if mismatch else "match" if expected else "not_requested"
    output["result_columns"] = ["report_index", *RESULT, "worker_roles"]
    output["finding_and_comparison_columns"] = [
        "source_array_index",
        "issue_index",
        "result_index_or_dimensions",
    ]
    output["models"] = {model: model_index(report, model) for model in dict.fromkeys(models)}
    missing = any(item["status"] != "indexed" for item in output["models"].values())
    output["status"] = "renderer_mismatch" if mismatch else "incomplete" if missing else "indexed"
    output["scope"] = "Index only. Verify run/head, inputs and requested selections independently."
    return output


def verify_files(output, recipes, assembled):
    roots = {
        "overlay_sha256": recipes / "overlays" if recipes else None,
        "recipe_sha256": recipes / "models" if recipes else None,
        "assembled_sha256": assembled / "models" if assembled else None,
    }
    mismatches = []
    for model, item in output["models"].items():
        for expected in item["inputs"]:
            for field, digest in expected.items():
                root = roots[field]
                if root is None:
                    continue
                path = root / (model + ".yaml")
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("invalid model path")
                try:
                    content = path.read_bytes()
                    actual = hashlib.sha256(content).hexdigest()
                except OSError:
                    actual = None
                state = "missing" if not actual else "match" if actual == digest else "mismatch"
                if state == "mismatch" and field == "assembled_sha256":
                    header, lf, body = content.partition(b"\n")
                    if header.startswith(b"# Assembled from ") and lf:
                        normalized = header.replace(b"\\", b"/") + lf + body
                        if hashlib.sha256(normalized).hexdigest() == digest:
                            state = "header_path_only"  # Still report the raw byte mismatch.
                item.setdefault("file_checks", {})[field] = {"status": state, "actual": actual}
                if state != "match":
                    mismatches.append([model, field, state])
    output["file_gaps"] = mismatches
    if mismatches and output["status"] == "indexed":
        output["status"] = "input_mismatch"


def processes(render):
    """Only the actual server argv/env represented by the v1 checker."""
    dtype = render["deploy_type"]
    if dtype == "pd_cluster":
        for role in ("prefill", "decode"):
            group = render[role]
            if not render.get("pd_launch"):
                yield role, group["argv"], group["env"]
                continue
            nodes = group["node_commands"]
            require(len(nodes) == group["nodes"] and nodes, "node count")
            for node in nodes:
                require(node["processes"], "empty host")
                for task in node["processes"]:
                    require(task["id"], "missing process")
                    yield role + "/" + task["id"], task["serve_argv"], task["env"]
    elif dtype == "multi_node":
        require(len(render["worker_argvs"]) + 1 == render["node_count"], "worker count")
        yield "head", render["head_argv"], render["env"]
        for i, argv in enumerate(render["worker_argvs"], 1):
            yield f"worker-{i}", argv, render["env"]
    elif dtype == "single_node":
        yield "server", render["argv"], render["env"]


def align_workers(output, report, probe):
    # A match is scoped to a specific raw input, never the entire model.
    groups = probe if isinstance(probe, list) else [probe]
    require(groups, "empty probe")
    dimensions = (*DIMS, "frontend")
    for model, item in output["models"].items():
        cases = {}
        skipped = []
        for i, group in enumerate(groups):
            if group.get("parent") != model:
                continue
            for j, case in enumerate(group["cases"]):
                try:
                    selection, render = case["selection"], case["rendering"]
                    if case.get("error") or case.get("unrecognized") or selection.get("adjusted"):
                        raise ValueError
                    # validate-ascend v1 names the absence of a rendered preset "baseline".
                    actual = dict(
                        selection,
                        preset=render.get("preset") or "baseline",
                        point=render.get("preset_point"),
                    )
                    key = tuple(actual.get(k) for k in dimensions)
                    workers = list(processes(render))
                    require(workers and all(a and isinstance(e, dict) for _, a, e in workers), "worker")
                    cases.setdefault(key, []).append((i, j, workers))
                except (KeyError, TypeError, ValueError, AttributeError):
                    skipped.append([i, j])
        matches = {}
        for index, *_ in item["results"]:
            row = report["results"][index]
            require(
                all(w["argv"] and isinstance(w["env"], dict) for w in row["workers"]), "CI worker fields"
            )
            expected = [(w["role"], w["argv"], w["env"]) for w in row["workers"]]
            key = tuple(row.get(k) for k in dimensions)
            matches[index] = [[i, j] for i, j, workers in cases.get(key, []) if workers == expected]
        item["worker_matches"] = matches
        item["unmatched_rows"] = [k for k, v in matches.items() if not v]
        item["unchecked_cases"] = skipped
        if item["unmatched_rows"] and output["status"] == "indexed":
            output["status"] = "worker_gaps"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("models", metavar="org/model", nargs="+")
    parser.add_argument("--renderer-sha", help="Expected full 40-character renderer commit")
    parser.add_argument(
        "--recipes", type=Path, help="Compare raw models/ and overlays/ under this recipes tree"
    )
    parser.add_argument(
        "--assembled", type=Path, help="Compare models/ under the assembled content directory"
    )
    parser.add_argument(
        "--probe", type=Path, help="Locate full local probe cases matching CI role, argv and env"
    )
    args = parser.parse_args()
    if any(not re.fullmatch(r"[^/\s]+/[^/\s]+", m) for m in args.models):
        parser.error("use exact model IDs in org/model format")
    if args.renderer_sha is not None and not SHA.fullmatch(args.renderer_sha):
        parser.error("--renderer-sha requires a full commit SHA")
    try:
        with args.report.open(encoding="utf-8-sig") as f:
            report = json.load(f)
    except (OSError, ValueError) as exc:
        print(json.dumps({"status": "invalid_input", "error": str(exc)}))
        return 2
    try:
        output = index_report(report, args.models, args.renderer_sha)
        if args.recipes or args.assembled:
            if not all(re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", m) for m in args.models):
                parser.error("file comparison requires plain org/model IDs")
            verify_files(output, args.recipes, args.assembled)
        if args.probe:
            align_workers(output, report, json.loads(args.probe.read_bytes()))
    except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
        print(json.dumps({"status": "unsupported_report", "error": str(exc)[:180]}))
        return 2
    print(json.dumps(output, ensure_ascii=False, separators=(",", ":")))
    return int(output["status"] != "indexed")


if __name__ == "__main__":
    raise SystemExit(main())
