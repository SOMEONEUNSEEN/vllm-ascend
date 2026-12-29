"""Offline v2.17 text precheck. No network, no rendering and no hardware claims."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import yaml


PRECISIONS = frozenset(
    "BF16 FP16 FP8 INT8 INT4 W8A8 W8A8C8 W4A8 W4A8C8 W4A4 W4A4C8 MXFP8 MXFP4 NVFP4 MXFP".split()
)
PRESET = re.compile(
    r"(?:(?:AgentX|Chat|Coding|RAG) )?(?:(?:LowLatency|HighThroughput|LongContext) )?"
    r"(?P<n>[1-9]\d*) (?P<unit>nodes?) (?P<mode>PD|Colocated)"
    r"(?: (?P<pool>Memcache|MooncakeStore))? (?P<context>\d+)K"
)
POOLS = {"ascend_store_memcache": "Memcache", "ascend_store_mooncake": "MooncakeStore"}
MODEL_PAGE = re.compile(r"https://(?:www\.modelscope\.cn/models|huggingface\.co)/[\w.-]+/[\w.-]+/?")
DATE = re.compile(r"(?:0[1-9]|1[012])(?:0[1-9]|[12]\d|3[01])")
RELATIVE = re.compile(
    r"\b(?:latest|recently|last week|this week|today|yesterday)\b|最近|上周|目前最新", re.I
)
URL = re.compile(r"https?://\S+")
CLI = re.compile(r"```|(?<!\w)--[a-z]|\bvllm serve\b|\bdocker run\b")
DESCRIPTION_LIMIT = 300
PRESET_LIMIT = 80
MIN_SENTENCE_WORDS = 6


def mapping(value):
    return value if isinstance(value, dict) else {}


def text(value):
    return value if isinstance(value, str) else ""


def unique_fields(node):
    # Do not report the position of a key whose value was silently shadowed.
    seen = set()
    for key, value in node.value:
        if key.value in seen:
            raise ValueError(f"Duplicate YAML key {key.value!r} at line {key.start_mark.line + 1}")
        seen.add(key.value)
        yield key, value


def field_locations(root):
    for group, section in unique_fields(root):
        if group.value not in ("variants", "presets"):
            continue
        if not isinstance(section, yaml.MappingNode):
            raise ValueError(f"Expected a mapping at {group.value}")
        for key, node in unique_fields(section):
            if not isinstance(node, yaml.MappingNode):
                raise ValueError(f"Expected a mapping at {group.value}.{key.value}")
            lines = {k.value: k.start_mark.line + 1 for k, _ in unique_fields(node)}
            yield group.value, key.value, lines, key.start_mark.line + 1


def entries(path):
    raw = path.read_text(encoding="utf-8-sig")
    # LibYAML accepts some tabs rejected by the Python loader.
    loader = yaml.SafeLoader if "\t" in raw else getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    try:
        root = yaml.compose(raw, Loader=loader)
        # Record physical keys before SafeConstructor expands << merges in place.
        locations = list(field_locations(root)) if isinstance(root, yaml.MappingNode) else []
        doc = yaml.constructor.SafeConstructor().construct_document(root) if root is not None else None
    except (yaml.YAMLError, TypeError, ValueError):
        # Preserve SafeLoader diagnostics and original error order on malformed input.
        doc = yaml.safe_load(raw)
        locations = field_locations(yaml.compose(raw, Loader=yaml.SafeLoader))
    if not isinstance(doc, dict) or not {"variants", "presets"}.intersection(doc):
        raise ValueError("Expected an overlay with variants or presets")
    for group, key, lines, start in locations:
        yield group, key, doc[group][key], lines, start


def precision_valid(words):
    if "MXFP" in words:
        # The specification and its example differ on the order. Review that manually.
        return len(words) == 2 and bool({"W8A8", "W4A8", "W4A8C8"}.intersection(words))
    return 1 <= len(words) <= 2 and set(words) <= PRECISIONS


def variant_checks(key, item, ids, report):
    desc = text(item.get("description"))
    prose = URL.sub("", desc)
    if re.search(
        r"\b(?:tested on|measured on|verified on|coverage includes|port \d+|nightly|not been tested)\b",
        prose,
        re.I,
    ):
        report("description", "DV-3", "核实测试环境、覆盖和验证状态是否应移至 Runbook")
    links = URL.findall(desc)
    if CLI.search(prose) or any(not MODEL_PAGE.fullmatch(link) for link in links):
        report("description", "DV-4", "移出代码、命令、参数和模型详情页以外的链接")
    if RELATIVE.search(prose):
        report("description", "DV-5", "改为明确版本或去掉相对时间")
    if "(Ascend)" in desc:
        report("description", "DV-6", "删除重复的平台段")
    if item.get("model_id"):
        if len(links) != 1 or not MODEL_PAGE.fullmatch(links[0]) or not desc.rstrip().endswith(links[0]):
            report("description", "DV-7", "末尾需唯一的发布页 URL，另核实权重身份")
    label = text(item.get("label"))
    if not label and key == "default":
        return
    if not label and not any(k in item for k in ("model_id", "precision", "description")):
        return  # A hardware-only addition to an owner variant can inherit the label.
    body = label.removesuffix(" (Ascend)")
    words = body.split(" ")
    date = words.pop() if DATE.fullmatch(words[-1]) else None
    if "(" in body or ")" in body or (words in (["BF16"], ["FP16"]) and label != body):
        report("label", "V-2", "复核平台写法和原生精度")
    if re.search(r"\b(?:A[235]|910[BC]|950(?:DT|PR)|8x)\b", label, re.I):
        report("label", "V-6", "移除硬件代际")
    if "·" in label:
        report("label", "V-9", "移除来源后缀")
    if len(ids) > 1 and not date:
        report("label", "V-10", "同精度多份权重，缺有效 MMDD，核实 checkpoint 自带日期")
    if words[:1] == ["P"]:
        i = words.index("D") if "D" in words else len(words)
        p, d = words[1:i], words[i + 1 :]
        if not precision_valid(p) or not precision_valid(d) or p == d:
            report("label", "V-11", "P/D 需两组不同的有效精度")
    elif not precision_valid(words):
        report("label", "V-1/V-8", "检查精度词、日期、空格和多余内容")
    elif len(words) == 1:
        precision = text(item.get("precision")).lower()
        if (precision == "int8" and words[0].startswith("W4")) or (
            precision == "int4" and words[0].startswith("W8")
        ):
            report("label", "V-4", f"核实标签与 precision={precision} 是否一致")


def repeated_sentence(body):
    normalized = re.sub(r"^#{1,6}[ \t]+.*$", "\n", body.casefold(), flags=re.M)
    normalized = re.sub(r"[`*]", "", normalized)
    normalized = re.sub(r"(?<!\w)_+|_+(?!\w)", "", normalized)
    seen = set()
    for sentence in re.split(r"(?<=[.!?。！？])\s+|\n\s*\n", normalized):
        words = tuple(sentence.strip().rstrip(".!?。！？").split())
        if len(words) >= MIN_SENTENCE_WORDS and words in seen:
            return True
        seen.add(words)
    return False


def simple_context(item, roles):
    # Only use explicit, unambiguous token limits. Let the renderer resolve
    # inherited defaults, points and process/instance overrides.
    if item.get("points") or any(r.get("instances") or r.get("processes") for r in roles.values()):
        return None

    def limit(layer, inherited):
        flag = "--max-model-len"
        if flag in layer.get("remove_args", []):
            inherited = None
        args = layer.get("args", [])
        for i, arg in enumerate(args):
            if arg == flag:
                inherited = args[i + 1] if i + 1 < len(args) else None
            elif arg.startswith(flag + "="):
                inherited = arg.split("=", 1)[1]
        return inherited

    common = limit(item, None)
    values = {limit(r, common) for r in roles.values()} or {common}
    if len(values) == 1 and re.fullmatch(r"[0-9]+", text(value := values.pop())):
        return (int(value) + 512) // 1024
    return None


def simple_hosts(item, roles):
    if item.get("points"):
        return None
    if item.get("shared_node") is True:
        return 1
    if not roles:
        return mapping(item.get("select")).get("nodes")
    if any(r.get("instances") or r.get("processes") for r in roles.values()):
        return None
    if set(roles) == {"prefill", "decode"} and all(type(r.get("nodes")) is int for r in roles.values()):
        return sum(r["nodes"] for r in roles.values())
    return None


def preset_checks(item, report):
    label = text(item.get("label"))
    roles = mapping(item.get("roles"))
    split = {"prefill", "decode"} <= roles.keys()
    mode = "PD" if split or item.get("strategy") == "pd_cluster" else "Colocated"
    if len(label) > PRESET_LIMIT:
        report("label", "P-7", "超过 80 字符")
    match = PRESET.fullmatch(label)
    if not match:
        report("label", "P-1/P-5/P-6/P-8/P-9", "复核空格、词表、顺序、节点数及整数 K 格式")
    else:
        n = int(match["n"])
        hosts = simple_hosts(item, roles)
        if (n == 1) != (match["unit"] == "node") or (hosts is not None and n != hosts):
            report("label", "P-2", "核对物理主机总数及 node/nodes")
        if match["mode"] != mode:
            report("label", "P-3", f"按 strategy 和 roles 核对 {mode}")
        pool = text(mapping(item.get("select")).get("kv_offload"))
        if pool in POOLS and match["pool"] != POOLS[pool]:
            report("label", "P-4", f"已声明的池应标 {POOLS[pool]}")
        context = simple_context(item, roles)
        if context is not None and int(match["context"]) != context:
            report("label", "P-5", f"显式 --max-model-len 对应 {context}K，复核最终命令")
    desc = text(item.get("description"))
    if not desc.strip():
        report("description", "DP-2", "缺实例分工和切分说明")
    if re.search(r"\b(?:measured|highest|lowest|not been tested|tok/s)\b|\d\s*(?:ms\b|%)", desc, re.I):
        report("description", "DP-3", "复核实测数据、排名或验证状态，移入配置解释")
    if URL.search(desc) or CLI.search(desc):
        report("description", "DP-4", "移出链接、代码或参数")
    if RELATIVE.search(URL.sub("", desc)):
        report("description", "DP-5", "去掉相对时间")
    body = text(item.get("runbook"))
    if RELATIVE.search(URL.sub("", body)):
        report("runbook", "D-7", "核实相对时间、浮动镜像或版本")
    if not re.match(r"^Measured on .+ with \S+", body):
        report("runbook", "D-2", "检查实测首行，须另核实硬件、镜像和证据")
    titles = re.findall(r"^##[ \t]+(.*?)[ \t]*$", body, re.M)
    if titles != ["Deployment", "Config rationale"]:
        report("runbook", "D-1", "二级标题应仅有 Deployment、Config rationale 并按此排序")
    if split:
        for field, rule, value in (("description", "DP-7", desc), ("runbook", "D-12", body)):
            if not re.search(
                r"Prefill:\s+\d+ hosts?\b.*?Decode:\s+\d+ hosts?\b", value, re.S
            ) or re.search(r"\b\d+\s*P\s*\+?\s*\d+\s*D\b", value, re.I):
                report(field, rule, "按 Prefill、Decode 顺序写各自 host 数，核实切分与实例")
    rationale = re.split(r"^##[ \t]+Config rationale[ \t]*$", body, flags=re.M)
    if len(rationale) > 1:
        explanation = re.split(r"^##[ \t]+", rationale[1], flags=re.M)[0].strip()
        if not explanation:
            report("runbook", "X-0", "配置解释为空")
        elif len(re.findall(r"`[^`\n]+`", explanation)) < 2:
            report("runbook", "X-1", "配置解释至少引用两处参数或环境变量")
    if repeated_sentence(body):
        report("runbook", "D-13", "发现疑似重复长句，核对原文和改写前限定条件")


def scan(path):
    objects = list(entries(path))
    weights = defaultdict(lambda: defaultdict(list))
    for group, key, item, _, _ in objects:
        if group == "variants" and item.get("model_id") and item.get("precision"):
            weights[item["precision"]][item["model_id"].casefold()].append(key)
    findings = []
    for group, key, item, lines, start in objects:

        def report(field, rule, reason, *, name=f"{group}.{key}", loc=lines, fallback=start):
            findings.append(
                {
                    "path": f"{name}.{field}",
                    "line": loc.get(field, fallback),
                    "rule": rule,
                    "reason": reason,
                }
            )

        if len(text(item.get("description"))) > DESCRIPTION_LIMIT:
            report("description", "DV-1" if group == "variants" else "DP-1", "超过 300 字符")
        if group == "variants":
            ids = weights.get(item.get("precision"), {})
            matches = ids.get(text(item.get("model_id")).casefold(), [])
            if len(matches) > 1 and matches[0] != key:
                report("model_id", "V-7", f"与 {matches[0]} 同权重同精度")
            variant_checks(key, item, ids, report)
        else:
            preset_checks(item, report)
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overlay", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    try:
        findings = scan(args.overlay)
        if args.base:
            previous = {(f["path"], f["rule"], f["reason"]) for f in scan(args.base)}
            for f in findings:
                f["also_in_base"] = (f["path"], f["rule"], f["reason"]) in previous
    except (OSError, yaml.YAMLError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {"file": str(args.overlay), "check": "partial-v2.17", "findings": findings},
            ensure_ascii=False,
            indent=2,
        )
    )
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
