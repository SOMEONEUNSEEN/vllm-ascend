// Compare complete probe outputs locally. Report locations, never copy the
// generated commands, environment values or raw queries into the summary.
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";

const { positionals: files, values } = parseArgs({
  allowPositionals: true,
  options: { compact: { type: "boolean" }, "removed-device": { type: "string" } },
});
const device = values["removed-device"];
if (device !== undefined && (!values.compact || !/^\/dev\/[\w./-]+$/.test(device))) {
  throw new Error("Use --compact --removed-device /dev/<device>");
}

function read(file) {
  const data = JSON.parse(readFileSync(file, "utf8").replace(/^\uFEFF/, ""));
  return Array.isArray(data) ? data : [data];
}

// Retain ordering inside options and command arrays. A difference needs
// inspection, it does not by itself mean that the deployment regressed.
function changed(a, b) {
  const fields = new Set([...Object.keys(a), ...Object.keys(b)]);
  return [...fields].filter(k => JSON.stringify(a[k]) !== JSON.stringify(b[k]));
}

function flags(entry) {
  const result = [];
  if (entry.error != null) result.push("error");
  if (entry.rendering == null) result.push("no rendering");
  if (entry.unrecognized?.length) result.push("unrecognized");
  if (entry.selection?.adjusted?.length) result.push("adjusted");
  return result;
}

// A narrow optional witness. Compare *all* other fields as well. Unknown
// representations simply stay in the "changed" group for manual review.
function onlyRemovedDevice(x, y) {
  if (!device || !x.rendering || !y.rendering || JSON.stringify(y).includes(device)) return false;
  let removed = false;
  function matches(a, b, key) {
    if (typeof a === "string" && ["docker_command", "command", "markdown"].includes(key)) {
      const stripped = a.replace(/ --device (\/dev\/[\w./-]+)(?=\s|$)/g, (match, path) => path === device ? "" : match);
      if (stripped !== a && key !== "markdown") removed = true;
      return stripped === b;
    }
    if (Array.isArray(a)) {
      if (key === "devices") a = a.filter(value => value !== device);
      if (key === "docker_argv") {
        a = a.filter((v, i) => !((v === "--device" && a[i+1] === device) ||
          (v === device && a[i-1] === "--device")));
      }
      return Array.isArray(b) && a.length === b.length && a.every((v, i) => matches(v, b[i], i));
    }
    if (a && typeof a === "object") {
      if (!b || typeof b !== "object" || Array.isArray(b)) return false;
      let keys = Object.keys(a), other = Object.keys(b);
      // A derived devices list may move to the end of the container object.
      // Keep ordering strict for its contents and all other fields.
      if (Array.isArray(a.devices) && a.devices.includes(device)) {
        if (!matches(a.devices, b.devices ?? [], "devices") || b.devices === null) return false;
        keys = keys.filter(k => k !== "devices");
        other = other.filter(k => k !== "devices");
      }
      return JSON.stringify(keys) === JSON.stringify(other) && keys.every(k => matches(a[k], b[k], k));
    }
    return a === b;
  }
  return matches(x, y) && removed;
}

function compare(base, head, index) {
  const { cases: a, ...before } = base;
  const { cases: b, ...after } = head;
  const id = base.requested;
  if (!id || head.requested !== id) throw new Error("Different model at index " + index);
  for (const m of [base, head]) {
    if (!Array.isArray(m.cases) || (!m.cases.length && !m.error)) {
      throw new Error("Invalid result for " + id);
    }
  }
  const record = { id, metadata: changed(before, after), count: [a.length, b.length], inspect: [] };
  if (base.error || head.error) {
    record.modelError = { base: Boolean(base.error), head: Boolean(head.error) };
    return record;
  }
  if (a.length !== b.length) throw new Error("Different case count for " + id);
  const groups = new Map();
  for (const [i, x] of a.entries()) {
    const y = b[i];
    const where = id + " cases[" + i + "]";
    if (typeof x.input !== "string" || x.input !== y.input) throw new Error("Query mismatch at " + where);
    for (const c of [x, y]) {
      if ("summary" in c || (!c.error && (!c.selection || !c.rendering || !c.options))) {
        throw new Error("Need complete probe output at " + where);
      }
    }
    if (!x.error && !y.error && ("markdown" in x) !== ("markdown" in y)) {
      throw new Error("Different Markdown modes at " + where);
    }
    const fields = changed(x, y);
    const left = flags(x), right = flags(y);
    if (values.compact) {
      const kind = !x.rendering || !y.rendering ? "noRendering" :
        !fields.length ? "unchanged" : onlyRemovedDevice(x, y) ? "removedDeviceOnly" : "changed";
      const descriptor = {
        kind, hardware: y.selection?.hardware, fields,
        ...(fields.includes("rendering") && { rendering: changed(x.rendering ?? {}, y.rendering ?? {}) }),
        ...(left.length && { baseFlags: left }), ...(right.length && { headFlags: right }),
        baseError: x.error?.code ?? x.error_type, headError: y.error?.code ?? y.error_type,
      };
      // Retain the full "changed" classification, even when only the guide
      // prevents an otherwise exact match. The guide still needs review.
      if (kind === "changed" && fields.includes("markdown")) {
        if (fields.length === 1) descriptor.excludingMarkdown = "unchanged";
        else if (device && onlyRemovedDevice({ ...x, markdown: "" }, { ...y, markdown: "" })) {
          descriptor.excludingMarkdown = "removedDeviceOnly";
        }
      }
      const key = JSON.stringify(descriptor);
      if (!groups.has(key)) groups.set(key, { ...descriptor, indices: [] });
      groups.get(key).indices.push(i);
      continue;
    }
    if (fields.length || left.length || right.length) {
      const item = { index: i, fields };
      if (left.length || right.length) item.flags = { base: left, head: right };
      if (fields.includes("rendering")) item.rendering = changed(x.rendering ?? {}, y.rendering ?? {});
      record.inspect.push(item);
    }
  }
  if (values.compact) return { id, metadata: record.metadata, count: record.count, groups: [...groups.values()] };
  return record;
}

if (files.length !== 2) throw new Error("Usage: node diff-probes.mjs [--compact] <base.json> <head.json>");
const base = read(files[0]), head = read(files[1]);
if (!base.length || base.length !== head.length) throw new Error("Empty or different request lists");
const report = base.map((m, i) => compare(m, head[i], i));
if (!values.compact) {
  console.log(JSON.stringify(report));
} else {
  const counts = {};
  const transitions = [];
  for (const model of report) {
    for (const group of model.groups ?? []) {
      counts[group.kind] = (counts[group.kind] ?? 0) + group.indices.length;
      const before = !!group.baseFlags?.includes("no rendering");
      const after = !!group.headFlags?.includes("no rendering");
      if (before !== after) transitions.push({
        id: model.id, indices: group.indices, rendering: after ? "lost" : "gained",
        hardware: group.hardware, error: after ? group.headError : group.baseError,
      });
    }
  }
  console.log(JSON.stringify({ counts, transitions, removedDevice: device, models: report }));
}
