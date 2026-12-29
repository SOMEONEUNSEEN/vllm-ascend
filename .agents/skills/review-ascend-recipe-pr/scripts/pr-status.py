"""Read GitHub PR status once. Keep raw evidence locally and compare selected fields."""

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


CORE = """url number title state isDraft mergedAt closedAt baseRefName baseRefOid headRefName headRefOid
          changedFiles mergeable mergeStateStatus reviewDecision"""
PAGE = "totalCount pageInfo { hasNextPage endCursor }"
COMMENT = "id url author { login } createdAt updatedAt body"
FIELDS = {
    "body": "body",
    "comments": "comments(first:100) { %s nodes { %s } }" % (PAGE, COMMENT),
    "reviews": """reviews(first:100) { %s nodes {
        id url author { login } state submittedAt updatedAt commit { oid } body } }"""
    % PAGE,
    "threads": """reviewThreads(first:100) { %s nodes {
        id path line isResolved isOutdated resolvedBy { login } comments(first:20) { %s nodes { %s } } } }"""
    % (PAGE, PAGE, COMMENT),
    "checks": """commits(last:1) { nodes { commit { oid statusCheckRollup {
        state contexts(first:100) { %s nodes { __typename
        ... on CheckRun { id name status conclusion detailsUrl startedAt completedAt }
        ... on StatusContext { id context state targetUrl createdAt description }
    } } } } } }"""
    % PAGE,
}


def fetch(repo, number, groups):
    query = """query($owner:String!, $name:String!, $number:Int!) {
      repository(owner:$owner, name:$name) { pullRequest(number:$number) {
      %s
    } } }""" % "\n".join([CORE, *(FIELDS[k] for k in groups)])
    owner, name = repo.split("/")
    variables = {"owner": owner, "name": name, "number": number}
    result = subprocess.run(
        ["gh", "api", "graphql", "--hostname", "github.com", "--input", "-"],
        input=json.dumps({"query": query, "variables": variables}),
        encoding="utf-8",
        capture_output=True,
        timeout=40,
    )
    try:
        response = json.loads(result.stdout)
    except ValueError:
        response = {"unparsed": result.stdout}
    return {
        "repo": repo,
        "number": number,
        "groups": groups,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "exit": result.returncode,
        "response": response,
        "stderr": result.stderr,
    }


def summarize(snapshot):
    groups, response = snapshot["groups"], snapshot["response"]
    gaps, counts, data = [], {}, {}
    if snapshot["exit"] or response.get("errors"):
        gaps.append("gh/GraphQL error: inspect saved response.errors and stderr")
    pr = ((response.get("data") or {}).get("repository") or {}).get("pullRequest") or {}
    gate = data["core"] = {k: pr.get(k) for k in CORE.split()}
    out = {
        "fetched_at": snapshot["fetched_at"],
        "gate": dict(gate),
        "counts": counts,
        "needs_followup": gaps,
    }
    if not pr or pr.get("number") != snapshot["number"]:
        gaps.append("pullRequest missing or mismatched")
        return out, {}
    if (
        not gate["headRefOid"]
        or not gate["baseRefOid"]
        or not gate["state"]
        or not gate.keys() <= pr.keys()
    ):
        gaps.append("core fields missing")
    # A merged or closed PR no longer has live merge eligibility.
    if gate["state"] == "OPEN" and any(
        gate[k] in (None, "UNKNOWN") for k in ("mergeable", "mergeStateStatus")
    ):
        gaps.append("mergeability unknown")

    def page(connection, label):
        nodes = connection["nodes"]
        count = connection["totalCount"]
        if "/" not in label:
            counts[label] = count
        rows = {row["id"]: row for row in nodes if row}
        if connection["pageInfo"]["hasNextPage"] or len(rows) != count:
            gaps.append(f"{label}: {len(rows)}/{count}, fetch remaining pages")
        return rows

    for key in groups:
        try:
            if key == "body":
                if not isinstance(pr[key], str):
                    raise ValueError
                data[key] = pr[key]
            elif key == "threads":
                threads = page(pr["reviewThreads"], key)
                out["unresolved"] = [uid for uid, t in threads.items() if not t["isResolved"]]
                data[key] = {
                    uid: {**t, "comments": page(t["comments"], "threads/" + uid)}
                    for uid, t in threads.items()
                }
            elif key == "checks":
                commit = pr["commits"]["nodes"][0]["commit"]
                if commit["oid"] != gate["headRefOid"]:
                    raise ValueError
                rollup = commit["statusCheckRollup"]
                gate["rollup"] = out["gate"]["rollup"] = rollup["state"]
                data[key] = page(rollup["contexts"], key)
                # Expose the run and job in the first snapshot. Never infer an
                # Actions run ID from a check URL containing only a job ID.
                prefix = "https://github.com/" + snapshot["repo"] + "/actions/runs/"
                runs = {}
                for row in data[key].values():
                    url = row.get("detailsUrl") or ""
                    match = re.fullmatch(re.escape(prefix) + r"(\d+)/job/(\d+)", url)
                    if match:
                        runs.setdefault(match[1], []).append([row.get("name"), match[2]])
                out["actions"] = runs
                out["gate"]["checks"] = [
                    [
                        row.get("name") or row.get("context"),
                        row.get("conclusion") or row.get("status") or row.get("state"),
                    ]
                    for row in data[key].values()
                ]
            else:
                data[key] = page(pr[key], key)
        except (KeyError, IndexError, TypeError, ValueError):
            gaps.append(f"{key}: missing or inconsistent data")
    return out, data


def compare(out, data, previous):
    old, prior = summarize(previous)
    gaps = out["needs_followup"]
    if old["needs_followup"]:
        out["prior_gaps"] = old["needs_followup"]
        gaps.append("previous snapshot incomplete")
    changes = out["changes"] = {}
    for k in sorted(data.keys() | prior.keys()):
        if k not in data or k not in prior:
            gaps.append(f"{k}: not in both snapshots")
        elif data[k] != prior[k]:
            if k == "body":
                changes[k] = "edited"
            else:
                a, b = prior[k], data[k]
                changes[k] = {
                    "current_only": sorted(b.keys() - a.keys()),
                    "previous_only": sorted(a.keys() - b.keys()),
                    "updated": sorted(i for i in a.keys() & b.keys() if a[i] != b[i]),
                }
    out["comparison"] = "incomplete" if gaps else "changed" if changes else "unchanged_in_scope"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    parser.add_argument("--repo", default="vllm-project/vllm-ascend")
    parser.add_argument(
        "--only", default=",".join(FIELDS), help="core or comma-separated groups: " + ",".join(FIELDS)
    )
    parser.add_argument(
        "--save", type=Path, required=True, help="New private file, including comment bodies"
    )
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    groups = [] if args.only == "core" else list(dict.fromkeys(args.only.split(",")))
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo) or args.number < 1 or set(groups) - FIELDS.keys():
        parser.error("expected OWNER/REPO, positive PR number and known groups")
    try:
        previous = None
        if args.previous:
            previous = json.loads(args.previous.read_text(encoding="utf-8-sig"))
            if (previous["repo"], previous["number"]) != (args.repo, args.number):
                parser.error("previous snapshot belongs to a different PR")
        if args.save.exists():
            parser.error("--save must name a new file")
        snapshot = fetch(args.repo, args.number, groups)
        with args.save.open("x", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False)
        out, data = summarize(snapshot)
        out["groups"] = groups
        if previous:
            compare(out, data, previous)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, subprocess.TimeoutExpired) as exc:
        parser.error(str(exc))
    print(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return int(bool(out["needs_followup"]))


if __name__ == "__main__":
    raise SystemExit(main())
