"""Compare saved Recipes JSON responses with a full probe. Offline, no shell execution."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

DISPLAY = ("hardware", "variant", "strategy", "preset", "point", "pool_mode")
PUBLIC_FIELDS = DISPLAY + ("nodes", "frontend", "kv_offload")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def response_path(root, name):
    if (
        not isinstance(name, str)
        or ":" in name
        or name.startswith(("/", "\\"))
        or ".." in Path(name).parts
    ):
        raise ValueError("Expected a relative JSON filename")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".json":
        raise ValueError("Response must be a JSON file inside the manifest directory")
    return path


def link(label, obj, site):
    # Only publish an actual public recipe link. Drop private hosts, credentials,
    # tokens, fragments and unrecognised query parameters instead of echoing them.
    url = obj.get("page_url") or obj.get("markdown_url") or ""
    if not isinstance(url, str) or not re.fullmatch(r"https://[a-zA-Z0-9./_?&=,%:+-]+", url):
        return label
    parts = urlsplit(url)
    if site == "prod":
        allowed = parts.netloc == "recipes.vllm.ai"
    else:
        allowed = re.fullmatch(
            r"vllm-recipes-git-preview-[a-z0-9-]+-inferact-inc\.vercel\.app", parts.netloc
        )
    selection = obj["selection"]
    if not allowed or parts.path.removesuffix(".md") != "/" + obj["hf_id"]:
        return label
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key not in PUBLIC_FIELDS or value != str(selection.get(key, "")):
            return label
    return f"[{label}]({url})"


def commands(r):
    # Prefer complete host / instance / node lists to the selected rank's alias.
    if "pd_launch" in r:
        launch = r["pd_launch"]
        hosts = launch["steps"]["container"]["hosts"]
        result = {h["host"]: h["command"] for h in hosts}
        if len(result) != len(hosts) or set(launch.get("hosts", result)) != set(result):
            raise ValueError
        return result
    if "prefill" in r or "decode" in r or r.get("deploy_type") == "pd_cluster":
        result = {}
        for role in ("prefill", "decode"):
            group = r[role]
            instances = group.get("instances", [group])
            if not instances:
                raise ValueError
            for i, instance in enumerate(instances):
                nodes = instance.get("node_commands", [instance])
                if not nodes or len(nodes) != group.get("nodes", len(nodes)):
                    raise ValueError
                for rank, node in enumerate(nodes):
                    key = (role, instance.get("instance_index", i), node.get("node_rank", rank))
                    if key in result:
                        raise ValueError
                    result[key] = node["docker_command"]
            if "docker_command" in group:
                selected = (role, group.get("current_instance", 0), group.get("currentNode", 0))
                if result[selected] != group["docker_command"]:
                    raise ValueError
        return result
    if "head_docker_command" in r or r.get("deploy_type") == "multi_node":
        workers = r["worker_docker_commands"]
        if len(workers) + 1 != r["node_count"]:
            raise ValueError
        return dict(enumerate([r["head_docker_command"], *workers]))
    return {"single": r["docker_command"]}


def key(model, obj):
    selection = obj.get("selection")
    if not isinstance(model, str) or not re.fullmatch(r"[\w.-]+/[\w.:-]+", model):
        return None
    if not isinstance(selection, dict):
        return None
    fields = {k: v for k, v in selection.items() if k != "adjusted"}
    if not all(fields.get(k) for k in ("hardware", "variant", "strategy")):
        return None
    for k in DISPLAY:
        value = fields.get(k)
        if value is not None and (not isinstance(value, str) or not re.fullmatch(r"[\w.+:-]+", value)):
            return None
    return model, json.dumps(fields, sort_keys=True)


def inspect(obj):
    if obj.get("unrecognized"):
        return "未知参数"
    if obj.get("error") or obj.get("rendering", obj) is None:
        return "拒绝或报错"
    if obj["selection"].get("adjusted"):
        return "已调整"
    r = obj.get("rendering", obj)
    pairs = {
        "hardware": "hardware",
        "strategy": "strategy",
        "variant": "variant",
        "preset": "preset",
        "preset_point": "point",
        "node_count": "nodes",
    }
    if not isinstance(r, dict):
        return "命令不全"
    if any(k in r and r[k] != obj["selection"].get(v) for k, v in pairs.items()):
        return "选择冲突"
    pool = r.get("pd_launch")
    if (
        isinstance(pool, dict)
        and "pool_mode" in pool
        and pool["pool_mode"] != obj["selection"].get("pool_mode")
    ):
        return "选择冲突"
    try:
        data = commands(r)
        if data and all(isinstance(c, str) and c.strip() for c in data.values()):
            return data
    except (KeyError, TypeError, AttributeError, ValueError):
        pass
    return "命令不全"


def compare(items, local, needle):
    if not items:
        return "缺失", None
    rows = [inspect(item) for item in items]
    first = rows[0]
    if len(rows) > 1 and (not local or any(row != first for row in rows[1:])):
        return "多义", None
    if isinstance(first, str):
        return first, None
    label = f"{len(first)} 条"
    if needle:
        label += f"·命中 {sum(needle in c for c in first.values())}"
        if needle.startswith("/dev/"):
            counts = [len(re.findall(r"(?<!\S)--device(?=[\s=])", c)) for c in first.values()]
            label += "·每条 --device " + (
                str(counts[0]) if len(set(counts)) == 1 else "/".join(map(str, counts))
            )
    return label, first


def describe(model, selection):
    values = (model, *(selection.get(k) for k in DISPLAY))
    return " · ".join(f"`{v}`" for v in values if v)


def by_route(probe):
    index = defaultdict(list)
    for group in probe if isinstance(probe, list) else [probe]:
        for case in group["cases"]:
            route = group["requested"], case["input"].removeprefix("?")
            index[route].append((group["parent"], case))
    return index


def compare_fields(cases, obj):
    if not cases:
        return ["no_local_request"]
    parent, case = cases[0]
    if any(row != cases[0] for row in cases[1:]):
        return ["ambiguous_local_request"]
    if not case.get("rendering") or case.get("error") or case.get("unrecognized"):
        return ["inspect_local_result"]
    expected = {**case["rendering"], "hf_id": parent, "selection": case["selection"]}
    return [field for field, value in expected.items() if field not in obj or obj[field] != value]


def table(args):
    rows = defaultdict(lambda: defaultdict(list))
    manifest = load(args.manifest)
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("Expected a nonempty manifest array")
    errors, missing, routes = [], defaultdict(list), {}
    probe = load(args.probe)
    if args.details:
        local = by_route(probe)
        production = by_route(load(args.production_probe)) if args.production_probe else local
        details = []
    root = args.manifest.resolve().parent
    for i, entry in enumerate(manifest, 1):
        site = entry["site"]
        if site not in ("pre", "prod"):
            raise ValueError("site must be pre or prod")
        path = response_path(root, entry["f"])
        slot = 0
        if args.by_request:
            parts = urlsplit(entry["url"])
            if not parts.path.endswith(".json") or not parts.query:
                raise ValueError("Use the dynamic manifest with public request URLs")
            route = (parts.path[1:-5], parts.query)
            slot = routes.setdefault(route, len(routes) + 1)
        if args.details:
            detail = {"entry": i, "site": site, "slot": slot, "differences": ["unavailable"]}
            details.append(detail)
        try:
            obj = load(path)
            if isinstance(obj, dict) and obj.get("error"):
                if args.details:
                    detail["differences"] = ["rejection_or_error"]
                errors.append(f"清单第 {i} 项（{site}）返回拒绝或错误，需对照预期错误码。")
                continue
            identity = key(obj.get("hf_id"), obj)
        except (OSError, ValueError, AttributeError):
            identity = None
        if identity is None:
            missing[site].append(str(i))
        else:
            rows[slot, identity][site].append(obj)
            if args.details:
                ref = production if site == "prod" else local
                detail["differences"] = compare_fields(ref[route], obj)
                detail["adjusted"] = bool(obj["selection"].get("adjusted"))
    if args.details:
        with args.details.open("x", encoding="utf-8") as f:
            json.dump(details, f, indent=2)
    for site, indices in missing.items():
        errors.append(f"清单第 {', '.join(indices)} 项（{site}）缺失或无法识别，需核对原始响应。")

    for group in probe if isinstance(probe, list) else [probe]:
        for case in group["cases"]:
            identity = key(group["parent"], case)
            slot = 0
            if args.by_request:
                route = (group["requested"], case["input"].removeprefix("?"))
                slot = routes.get(route)
            if (slot, identity) in rows:
                rows[slot, identity]["local"].append(case)

    print("| 模型 · 硬件 · 权重 · 策略 · 预设 · 点位 · 池模式 | 本地 | 预览 | 生产 | 比对 |")
    print("| --- | --- | --- | --- | --- |")
    complete = 0
    totals = {"预览": [0, 0, 0], "生产": [0, 0, 0]}
    for (slot, (model, fields)), sources in sorted(rows.items()):
        labels, data = [], []
        for site in ("local", "pre", "prod"):
            items = sources[site]
            label, result = compare(items, site == "local", args.contains)
            if site != "local" and len(items) == 1:
                label = link(label, items[0], site)
            labels.append(label)
            data.append(result)
        complete += int(all(data))
        parts = []
        for name, remote in zip(totals, data[1:]):
            if not data[0] or not remote:
                parts.append(name + "待核")
                continue
            same = remote == data[0]
            parts.append(name + ("同本地" if same else "异于本地"))
            totals[name][0] += 1
            totals[name][1] += len(remote)
            totals[name][2] += int(same)
        status = "，".join(parts)
        prefix = f"请求 {slot} · " if slot else ""
        print("|", " | ".join([prefix + describe(model, json.loads(fields)), *labels, status]), "|")
    print(
        f"\n按两站已识别的选择比对容器命令原文，完成 {complete}/{len(rows)} 组。"
        + ("命中按包含指定字面量的命令条数计算。" if args.contains else "")
    )
    if args.by_request:
        print(f"- 原始动态请求 {len(routes)} 对，跨站选择不同会分行。")
    actual_count = len(routes) if args.by_request else len(rows)
    if args.expect_pairs is not None and actual_count != args.expect_pairs:
        errors.append(
            f"计划 {args.expect_pairs} 组，实际识别 {actual_count} 组。请核对请求清单和实际选择。"
        )
    for name, (compared, commands_count, identical) in totals.items():
        print(f"- {name}可比 {compared} 组（{commands_count} 条命令），与本地完全相同 {identical} 组。")
    for error in errors:
        print("-", error)
    return int(bool(errors) or complete != len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="Full probe-selection.mjs JSON, single or batch")
    parser.add_argument(
        "manifest", type=Path, help='JSON array of {"site":"pre" or "prod","f":"relative.json"}'
    )
    parser.add_argument("--contains", help="Count commands containing this exact text")
    parser.add_argument(
        "--details", type=Path, help="Write selection and rendering field differences per raw request"
    )
    parser.add_argument(
        "--production-probe", type=Path, help="Separate reference for production in --details only"
    )
    parser.add_argument(
        "--by-request", action="store_true", help="Also require the same original model and raw query"
    )
    parser.add_argument(
        "--expect-pairs", type=int, help="Planned distinct selections (requests with --by-request)"
    )
    try:
        args = parser.parse_args()
        if (args.details and not args.by_request) or (args.production_probe and not args.details):
            parser.error("Use --by-request with --details before adding --production-probe")
        if args.expect_pairs is not None and args.expect_pairs < 1:
            parser.error("--expect-pairs must be positive")
        return table(args)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
