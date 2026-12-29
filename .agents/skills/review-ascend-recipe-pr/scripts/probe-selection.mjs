// Run from an inspected renderer checkout. Import its own resolver, never execute
// generated commands. The assembly is explicit to prevent repo-root fallback.
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values, positionals } = parseArgs({
  options: { markdown: { type: "boolean" }, summary: { type: "boolean" }, batch: { type: "string" } },
  allowPositionals: true,
});
const [content, id, ...queries] = positionals;
const validId = (value) => typeof value === "string" && /^[^/?#\s]+\/[^/?#\s]+$/.test(value);
const batch = values.batch !== undefined;
if ((values.summary && values.markdown) || !content || (batch ? !values.batch || id !== undefined : !validId(id))) {
  throw new Error("Usage: node probe-selection.mjs [--summary|--markdown] <assembled-dir> <org/model> [query ...]\n" +
    "   or: node probe-selection.mjs [--summary|--markdown] --batch <requests.json> <assembled-dir>");
}
function readRequests(file) {
  const jobs = JSON.parse(readFileSync(file, "utf8").replace(/^\uFEFF/, ""));
  if (!Array.isArray(jobs) || !jobs.length) throw new Error("Expected a nonempty JSON array of requests");
  for (const [i, job] of jobs.entries()) {
    if (!validId(job?.id) || Object.keys(job).some((k) => k !== "id" && k !== "queries") ||
        (job.queries !== undefined && !(Array.isArray(job.queries) && job.queries.every((q) => typeof q === "string")))) {
      throw new Error("Invalid request at index " + i + ': expected {"id":"org/model","queries":["..."]}');
    }
  }
  return jobs;
}
const requests = batch ? readRequests(values.batch) : [{ id, queries }];
const root = resolve(content);
const provenance = JSON.parse(readFileSync(resolve(root, "provenance.json"), "utf8"));
process.env.RECIPES_CONTENT_DIR = root;
const lib = (name) => resolve("src/lib", name + ".js");
const load = (name) => import(pathToFileURL(lib(name)).href);
// Older renderers lack these modules. Don't suppress errors importing an existing one.
const optional = (name) => existsSync(lib(name)) ? load(name) : {};
const { contentDir } = await load("content-root");
if (resolve(contentDir()) !== root) throw new Error("Renderer did not select the supplied assembly");
const { getRecipeByHfId, findVariantRedirect, checkpointVariantKey } = await load("recipes");
const { resolveSelection, SELECTION_PARAMS } = await load("recipe-render");
const { recipeCoverage, derivedVariantInfo } = await optional("recipe-coverage");
const { AscendMountConflictError } = await optional("ascend-docker");
const allStrategies = (await load("strategies")).loadStrategies();
const allTaxonomy = (await load("taxonomy")).loadTaxonomy();
const md = values.markdown ? await load("recipe-markdown") : null;

function probe({ id, queries = [] }) {
  const parts = id.split("/");
  const direct = getRecipeByHfId(...parts);
  const redirect = direct ? null : findVariantRedirect(...parts);
  // The renderer caches all parsed YAML. Each job gets the same isolation
  // as an individual invocation without re-reading the entire content tree.
  const raw = direct ?? redirect?.parent;
  const recipe = batch ? structuredClone(raw) : raw;
  if (!recipe) throw new Error("No assembled recipe or variant redirect for " + id);
  const source = provenance.recipes?.[recipe.hf_id];
  if (!source || !recipe.source) throw new Error("No assembly provenance for " + recipe.hf_id);

  const strategies = batch ? structuredClone(allStrategies) : allStrategies;
  const taxonomy = batch ? structuredClone(allTaxonomy) : allTaxonomy;
  const coverage = recipeCoverage?.(recipe, taxonomy);
  const checkpoint = redirect && recipe.meta?.supported_variants
    ? recipe.variants[redirect.variantKey].model_id : undefined;
  const cases = [];
  for (const input of queries.length ? queries : [""]) {
    const entry = { input };
    cases.push(entry);
    try {
      if (input.includes("#") || input.includes("://")) throw new Error("Pass only the query string");
      const query = new URLSearchParams(input);
      // Match the dynamic .json/.md route. A checkpoint may have distinct keys per hardware.
      const suffix = md ? ".md" : ".json";
      for (const [key, value] of [...query]) {
        if (value.endsWith(suffix)) query.set(key, value.slice(0, -suffix.length));
      }
      if (checkpoint) {
        const key = checkpointVariantKey(recipe, checkpoint, query, taxonomy.hardware_profiles);
        if (key) query.set("variant", key);
      } else if (redirect && !query.get("variant")) query.set("variant", redirect.variantKey);
      entry.query = query.toString();
      entry.unrecognized = [...new Set(query.keys())].filter((k) => !SELECTION_PARAMS.includes(k));
      const resolved = resolveSelection(recipe, query, strategies, taxonomy, { checkpoint });
      const { selection, options, rendering } = resolved;
      entry.selection = selection;
      if (coverage) entry.coverage = coverage;
      const derived = !resolved.error && derivedVariantInfo?.(recipe, selection.variant);
      if (derived) entry.derived = derived;
      if (!values.summary) Object.assign(entry, { options, rendering });
      if (!rendering) {
        entry.rendering = null;
        entry.error = resolved.error ?? "No rendering for this selection";
        process.exitCode = 1;
      } else if (values.summary) {
        const { deploy_type, docker_image, checkpoint_url, hub, pd_connector } = rendering;
        entry.summary = { deploy_type, docker_image, checkpoint_url, hub, pd_connector };
        for (const role of ["prefill", "decode"]) {
          if (!rendering[role]) continue;
          const { nodes, parallelism, tp, pp, pcp, dpLocal, dpSize } = rendering[role];
          entry.summary[role] = { nodes, parallelism, tp, pp, pcp, dpLocal, dpSize };
        }
      }
      if (md && (rendering || resolved.error)) {
        const urls = md.selectionUrls("https://offline.invalid", checkpoint || recipe.hf_id, query, selection.hardware);
        entry.markdown = md.selectionMarkdown(recipe, resolved, { strategies, taxonomy, urls });
      }
    } catch (error) {
      entry.error = error.message;
      if (AscendMountConflictError && error instanceof AscendMountConflictError) {
        entry.error_type = "AscendMountConflictError";
        entry.rendering = null;
        if (md) entry.markdown = error.message + "\n";
      }
      process.exitCode = 1;
    }
  }
  return {
    channel: provenance.channel, requested: id, parent: recipe.hf_id,
    redirect: redirect?.variantKey ?? null, checkpoint, source, cases,
  };
}

// Write one record at a time. A missing model must not discard other jobs.
if (batch) process.stdout.write("[\n");
for (const [i, job] of requests.entries()) {
  if (i) process.stdout.write(",\n");
  try {
    process.stdout.write(JSON.stringify(probe(job), null, 2));
  } catch (error) {
    if (!batch) throw error;
    process.exitCode = 1;
    process.stdout.write(JSON.stringify({
      channel: provenance.channel, requested: job.id, error: error.message, cases: [],
    }));
  }
}
process.stdout.write(batch ? "\n]\n" : "\n");
