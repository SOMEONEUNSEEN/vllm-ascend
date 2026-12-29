"""Draft a probe-selection.mjs --batch matrix from two Ascend overlay trees."""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

import yaml


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[\w-][\w.-]*/[\w-][\w.-]*", value)


def previous(path):
    jobs = json.loads(path.read_text(encoding="utf-8-sig")) if path else []
    if not isinstance(jobs, list):
        raise ValueError("--include expects an array of batch requests")
    for index, job in enumerate(jobs):
        if (
            not isinstance(job, dict)
            or not valid_id(job.get("id"))
            or job.keys() - {"id", "queries"}
            or not isinstance(job.get("queries", []), list)
            or not all(isinstance(q, str) for q in job.get("queries", []))
        ):
            raise ValueError(f"--include: invalid batch request at index {index}")
    return jobs


def pool_modes(select, launch):
    files = launch.get("pool_config", [])
    if select.get("kv_offload") == "ascend_store_memcache" and (files or launch.get("pool_service")):
        yield "existing"
        if files and all("memcache_template" in entry for entry in files):
            yield "new"


def plan(model, doc, add):
    meta = doc.get("meta", {})
    variants, presets = doc.get("variants", {}), doc.get("presets", {})
    limits, defaults = meta.get("supported_variants", {}), meta.get("default_variant", {})
    strategies = doc.get("strategy_hardware", {})
    devices = {}

    def register(keys, variant=None):
        if not isinstance(keys, (list, dict)):
            raise ValueError(f"expected hardware list or mapping, got {keys!r}")
        for hw in keys:
            if isinstance(hw, str) and hw.startswith("ascend_"):
                matched = devices.setdefault(hw, {})
                if variant:
                    matched[variant] = None

    add(model)
    for field in [
        meta.get("hardware", {}),
        limits,
        defaults,
        doc.get("hardware_overrides", {}),
        doc.get("hardware_notes", {}),
        doc.get("hardware_opt_in_features", {}),
        *strategies.values(),
    ]:
        register(field)
    for key, item in variants.items():
        for field in ("supported_hardware", "hardware_overrides"):
            register(item.get(field, {}), key)
        if isinstance(item.get("tp"), dict):
            register(item["tp"], key)
        checkpoint = item.get("model_id")
        if checkpoint and checkpoint != model:
            if valid_id(checkpoint):
                add(checkpoint)
                add(checkpoint, variant="default")
            else:
                print(f"{model}: skipped non-route model_id {checkpoint!r}", file=sys.stderr)
    for name, preset in presets.items():
        hw = preset["hardware"]
        register([hw])
        if hw not in devices:
            raise ValueError(f"{name}: expected an explicit Ascend hardware id")
        if "variants" in preset and (not isinstance(preset["variants"], list) or not preset["variants"]):
            raise ValueError(f"{name}: expected a nonempty variants list")
        for key in preset.get("variants", []):
            register([hw], key)
    if not devices:
        print(f"{model}: no explicit Ascend profiles, expand selectors manually", file=sys.stderr)

    for hw, matched in devices.items():
        add(model, hardware=hw)
        if meta.get("hardware", {}).get(hw) == "unsupported":
            continue  # hardware-only negative control
        choices = limits.get(hw, list(matched))
        if not isinstance(choices, list) or (hw in limits and not choices):
            raise ValueError(f"{hw}: invalid supported_variants")
        lanes = {name: p for name, p in presets.items() if p["hardware"] == hw}
        if lanes:
            add(model, hardware=hw, preset="baseline")
        if doc.get("features") or hw in doc.get("hardware_opt_in_features", {}):
            add(model, hardware=hw, features="none")
        for key in dict.fromkeys([defaults.get(hw), *choices, "default"]):
            if not key:
                continue
            add(model, hardware=hw, variant=key)
            if hw in limits and key not in choices:
                continue  # e.g. an excluded owner default
            item = variants.get(key, {})
            checkpoint = item.get("model_id")
            if valid_id(checkpoint) and checkpoint != model:
                add(checkpoint, hardware=hw)
                add(checkpoint, hardware=hw, variant="default")
            if item.get("supported_features"):
                add(model, hardware=hw, variant=key, features="none")
        for strategy in dict.fromkeys([*strategies, *(p.get("strategy") for p in lanes.values())]):
            if strategy and (
                strategies.get(strategy, {}).get(hw) in ("supported", "verified")
                or any(p.get("strategy") == strategy for p in lanes.values())
            ):
                add(model, hardware=hw, strategy=strategy)
                if any(p.get("strategy") == strategy and p.get("default") for p in lanes.values()):
                    add(model, hardware=hw, strategy=strategy, preset="baseline")
        for name, preset in lanes.items():
            add(model, hardware=hw, preset=name)
            # Unrestricted presets use the implicit variant. Only expand declared associations.
            for key in preset.get("variants", [None]):
                params = dict(hardware=hw, variant=key, strategy=preset.get("strategy"), preset=name)
                add(model, **params)
                for point, delta in (preset.get("points") or {None: {}}).items():
                    query = dict(params, point=point)
                    add(model, **query)
                    select = {**preset.get("select", {}), **delta.get("select", {})}
                    launch = {**preset.get("pd_launch", {}), **delta.get("pd_launch", {})}
                    if any(select.get("features", {}).values()):
                        add(model, **query, features="none")
                    if select.get("kv_offload") not in (None, "off", False):
                        add(model, **query, kv_offload="off")
                    for mode in pool_modes(select, launch):
                        add(model, **query, pool_mode=mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, metavar="BASE_RECIPES_DIR")
    parser.add_argument("head", type=Path, metavar="HEAD_RECIPES_DIR")
    parser.add_argument("models", nargs="+", metavar="org/model")
    parser.add_argument(
        "--include", type=Path, metavar="previous.json", help="keep previous batch queries first"
    )
    parser.add_argument(
        "--report", type=Path, help="Also cover explicit scenarios in a v1 Ascend CI report"
    )
    args = parser.parse_args()
    try:
        jobs = previous(args.include)
        index = {job["id"]: job for job in jobs}
        seen = {(job["id"], q) for job in jobs for q in job.get("queries") or [""]}

        def add(model, **params):
            query = urlencode([(k, v) for k, v in params.items() if v is not None])
            if (model, query) in seen:
                return
            seen.add((model, query))
            if model not in index:
                index[model] = {"id": model, "queries": []}
                jobs.append(index[model])
            job = index[model]
            if not job.get("queries") and (model, "") in seen and query:
                job["queries"] = [""]  # preserve the probe's implicit bare request
            job["queries"].append(query)

        for root in (args.base, args.head):
            if not root.is_dir():
                raise ValueError(f"missing recipes directory: {root}")
        for model in dict.fromkeys(args.models):
            if not valid_id(model):
                raise ValueError(f"invalid org/model: {model!r}")
            found = False
            for root in (args.base, args.head):
                path = root / "overlays" / f"{model}.yaml"
                if not path.is_file():
                    print(f"Missing overlay: {path}", file=sys.stderr)
                    continue
                found = True
                try:
                    doc = yaml.load(
                        path.read_text(encoding="utf-8-sig"),
                        Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
                    )
                    plan(model, doc, add)
                except (AttributeError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            if not found:
                raise ValueError(f"no overlay in either tree for {model}")
        if args.report:
            report = json.loads(args.report.read_bytes())
            if report["version"] != 1 or not isinstance(report["results"], list):
                raise ValueError("Expected a v1 Ascend CI report")
            for row in report["results"]:
                if row["model"] in args.models:
                    params = {k: row[k] for k in ("hardware", "variant", "strategy", "preset", "point")}
                    if row.get("nodes") and row["nodes"] > 1:
                        params["nodes"] = row["nodes"]
                    add(row["model"], **params)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        "Draft only. Check assembled defaults, restrictions, sibling profiles, checkpoint redirects, "
        "negative cases, old URLs and feature modes manually.",
        file=sys.stderr,
    )
    print(json.dumps(jobs, indent=2))


if __name__ == "__main__":
    main()
