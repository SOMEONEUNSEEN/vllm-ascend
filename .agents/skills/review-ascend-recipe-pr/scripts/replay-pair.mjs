// Offline only. Run with a trusted renderer and its dependencies already present.
// Separate processes prevent module/loader caches from mixing base and head.
import { spawn } from "node:child_process";
import { closeSync, existsSync, openSync, readFileSync, realpathSync } from "node:fs";
import { cp, mkdir, writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: {
    source: { type: "string" }, "base-renderer": { type: "string" },
    markdown: { type: "boolean" }, "removed-device": { type: "string" },
  },
});
if (positionals.length !== 4 || (values.source !== undefined && !/^[\w-]+$/.test(values.source))) {
  throw new Error("Usage from renderer: replay-pair.mjs [--source NAME] [--base-renderer DIR] " +
    "[--markdown] [--removed-device PATH] matrix.json base-dir head-dir new-output-dir");
}
const [matrix, base, head, out] = positionals.map(p => resolve(p));
const tools = dirname(fileURLToPath(import.meta.url));
const renderer = process.cwd();
const env = { ...process.env, CI: "true" };
for (const k of Object.keys(env)) if (/^RECIPES_/i.test(k)) delete env[k];
const json = p => JSON.parse(readFileSync(p, "utf8").replace(/^\uFEFF/, ""));
const requests = json(matrix);
if (!Array.isArray(requests) || !requests.length) throw new Error("Empty or invalid matrix");

function run(label, cwd, args) {
  const stdout = openSync(join(out, label + (label.endsWith("-assembly") ? ".txt" : ".json")), "wx");
  const stderr = openSync(join(out, label + ".log"), "wx");
  try {
    const child = spawn(process.execPath, args, { cwd, stdio: ["ignore", stdout, stderr], env });
    return new Promise((ok, fail) => {
      child.on("error", fail);
      child.on("close", code => ok(code));
    });
  } finally {
    closeSync(stdout);
    closeSync(stderr);
  }
}

// The upstream latest-channel assembler roots its reads and destructive
// .content swap at cwd. Stage its data in a fresh directory on each side.
async function assemble(side, repo, input) {
  const work = join(out, side + "-work");
  await mkdir(work);
  if (existsSync(join(repo, "sources.local.yaml"))) throw new Error("Use a clean renderer without local overrides");
  if (!existsSync(join(input, "models")) && !existsSync(join(input, "overlays"))) {
    throw new Error(side + ": expected a source containing models or overlays");
  }
  const entries = ["sources.yaml", "sources.lock.json", ".sources", "models", "overlays", "manifest.yaml",
    "taxonomy.yaml", "platforms.yaml", "strategies", "kv_store", "quickstart"];
  for (const entry of entries) {
    const file = join(repo, entry);
    if (existsSync(file)) await cp(file, join(work, entry), { recursive: true, verbatimSymlinks: true });
  }
  const label = side + "-assembly";
  const code = await run(label, work, [join(repo, "scripts/assemble-content.mjs"),
    "--strict", "--channel", "latest", "--override", values.source + "=" + input]);
  if (code !== 0) throw new Error("Assembly failed. See " + label + ".log");
  const content = join(work, ".content/latest");
  const sources = json(join(content, "provenance.json")).sources;
  if (!sources?.[values.source]?.local) throw new Error(side + ": requested override not applied");
  return content;
}

async function replay(side, repo, input) {
  const content = values.source ? await assemble(side, repo, input) : input;
  const label = "probe-" + side;
  const code = await run(label, repo, [join(tools, "probe-selection.mjs"),
    ...(values.markdown ? ["--markdown"] : []), "--batch", join(out, "matrix.json"), content]);
  // A normal negative case exits 1. Keep comparing, but never treat an
  // interrupted process or incomplete response as an expected rejection.
  if (code !== 0 && code !== 1) throw new Error("Probe failed. See " + label + ".log");
  const data = json(join(out, label + ".json"));
  if (!Array.isArray(data) || data.length !== requests.length || data.some((m, i) => {
    const q = requests[i].queries?.length ? requests[i].queries : [""];
    return m.requested !== requests[i].id || !Array.isArray(m.cases) ||
      (!m.error && (m.cases.length !== q.length || m.cases.some((c, j) => c.input !== q[j])));
  })) throw new Error(side + ": output does not match matrix");
  const errors = data.filter(m => m.error).length;
  return { side, probeExit: code, modelErrors: errors, content, renderer: realpathSync(repo) };
}

await mkdir(out); // Refuse to overwrite or reuse a previous result.
await writeFile(join(out, "matrix.json"), JSON.stringify(requests));
const results = await Promise.allSettled([
  replay("base", resolve(values["base-renderer"] || renderer), base), replay("head", renderer, head),
]);
const runs = results.map((r, i) => r.status === "fulfilled" ? r.value :
  { side: ["base", "head"][i], error: r.reason.message || String(r.reason) });
await writeFile(join(out, "runs.json"), JSON.stringify(runs, null, 2));
if (runs.some(r => r.error)) throw new Error(JSON.stringify(runs));
const diff = await run("diff", out, [join(tools, "diff-probes.mjs"), "--compact",
  ...(values["removed-device"] !== undefined ? ["--removed-device", values["removed-device"]] : []),
  "probe-base.json", "probe-head.json"]);
if (diff !== 0) throw new Error("Comparison failed. See diff.log");
console.log(JSON.stringify({ runs, ...json(join(out, "diff.json")) }));
if (runs.some(r => r.probeExit || r.modelErrors)) process.exitCode = 1;
