/**
 * Concept-extraction phase (Phase 1) for the compilation pipeline.
 *
 * Owns the single responsibility of turning source files into
 * {@link ExtractionResult}s via the LLM: reading each source, sending it (with
 * a bounded extraction context as dedup context) to the extraction model, and
 * fanning the batch out under a shared concurrency limit with first-failure
 * short-circuit. Expands the directly-changed batch to any unchanged sources
 * whose concepts overlap newly-extracted slugs. No pages are written here — the
 * results feed the page-generation phase in the orchestration spine.
 */

import { readFile } from "fs/promises";
import path from "path";
import { callClaude } from "../utils/llm.js";
import {
  CONCEPT_EXTRACTION_TOOL,
  buildExtractionPrompt,
  parseConcepts,
} from "./prompts.js";
import {
  findLateAffectedSources,
  type ExtractionResult,
} from "./deps.js";
import * as output from "../utils/output.js";
import { verbose } from "../utils/output.js";
import { SOURCES_DIR } from "../utils/constants.js";
import {
  createExtractionContext,
  type SelectedConceptCandidate,
} from "./extraction-context.js";
import pLimit from "p-limit";
import type {
  ExtractedConcept,
  SourceChange,
  WikiState,
} from "../utils/types.js";

/**
 * Extract a batch of sources in parallel under a shared concurrency limit.
 *
 * Promise.all preserves input order within each wave, so the result matches the old serial
 * order that mergeExtractions relies on when reconciling same-slug concepts.
 * On the first hard failure a shared `aborted` flag short-circuits every
 * not-yet-started source: pLimit keeps draining its queue after Promise.all
 * rejects, and without this guard those queued sources would still issue their
 * (now-pointless) LLM calls — wasted cost/quota exactly when the provider is
 * already failing. In-flight sources still finish; only the queue is skipped.
 */
async function extractSourcesLimited(
  root: string,
  files: string[],
  limit: ReturnType<typeof pLimit>,
  context: Awaited<ReturnType<typeof createExtractionContext>>,
): Promise<ExtractionResult[]> {
  let aborted = false;
  return Promise.all(files.map((file) => limit(async () => {
    if (aborted) throw new Error(`extraction skipped for ${file}: a prior source failed`);
    try {
      return await extractForSource(root, file, context);
    } catch (err) {
      aborted = true;
      throw err;
    }
  })));
}

/**
 * Phase 1: extract concepts for the directly-changed batch, then expand to
 * any unchanged sources whose concepts overlap with newly extracted slugs.
 * Both batches share one `pLimit(concurrency)` cap; the late-affected set is
 * computed only after the whole direct batch resolves, since
 * findLateAffectedSources reads every direct extraction.
 */
export async function runExtractionPhases(
  root: string,
  toCompile: SourceChange[],
  state: WikiState,
  allChanges: SourceChange[],
  concurrency: number,
): Promise<ExtractionResult[]> {
  const limit = pLimit(concurrency);
  const context = await createExtractionContext(root);
  const extractions: ExtractionResult[] = [];
  const files = toCompile.map((c) => c.file);
  for (let offset = 0; offset < files.length; offset += Math.max(1, concurrency)) {
    const wave = files.slice(offset, offset + Math.max(1, concurrency));
    const results = await extractSourcesLimited(root, wave, limit, context);
    extractions.push(...results);
    for (const result of results) await context.record(result.concepts);
  }

  const lateAffected = findLateAffectedSources(extractions, state, allChanges);
  for (const file of lateAffected) {
    output.status("~", output.info(`${file} [shares concept with new source]`));
  }
  const lateExtractions = await extractSourcesLimited(root, lateAffected, limit, context);
  for (const result of lateExtractions) {
    extractions.push(result);
    await context.record(result.concepts);
  }

  return extractions;
}

/**
 * Phase 1: Extract concepts from a source without generating pages.
 * Returns extraction data for the generation phase.
 */
async function extractForSource(
  root: string,
  sourceFile: string,
  context: Awaited<ReturnType<typeof createExtractionContext>>,
): Promise<ExtractionResult> {
  output.status("*", output.info(`Extracting: ${sourceFile}`));

  const sourcePath = path.join(root, SOURCES_DIR, sourceFile);
  const sourceContent = await readFile(sourcePath, "utf-8");
  const lines = sourceContent.split("\n").length;
  const chars = sourceContent.length;
  verbose(`source ${sourceFile}: ${lines} lines, ${chars} chars`);
  const candidates = await context.select(sourceContent);
  const candidateKeys = new Set(candidates.map((candidate) => candidate.slug));
  const concepts = await extractConcepts(sourceContent, renderCandidates(candidates), candidateKeys);

  if (concepts.length > 0) {
    const names = concepts.map((c) => c.concept).join(", ");
    output.status("*", output.dim(`  Found ${concepts.length} concepts: ${names}`));
  }
  return { sourceFile, sourcePath, sourceContent, concepts };
}

function renderCandidates(candidates: SelectedConceptCandidate[]): string {
  return candidates.map(renderCandidate).join("\n");
}

/** Render semantic hits with summaries; catalog fallback entries stay compact. */
function renderCandidate(candidate: SelectedConceptCandidate): string {
  const line = `- ${candidate.title} (slug: ${candidate.slug}; aliases: ${candidate.aliases.join(", ")})`;
  return candidate.source === "semantic" && candidate.summary
    ? `${line} — ${candidate.summary}`
    : line;
}

/**
 * Call Claude to extract concepts from a source document.
 * @param sourceContent - Full source document text.
 * @param existingCandidates - Bounded title/slug/alias catalog for deduplication.
 * @returns Parsed array of extracted concepts.
 */
async function extractConcepts(
  sourceContent: string,
  existingCandidates: string,
  candidateKeys: ReadonlySet<string>,
): Promise<ExtractedConcept[]> {
  const system = buildExtractionPrompt(sourceContent, existingCandidates);
  const rawOutput = await callClaude({
    system,
    messages: [{ role: "user", content: "Extract the key concepts from this source." }],
    tools: [CONCEPT_EXTRACTION_TOOL],
  });

  return parseConcepts(rawOutput, candidateKeys);
}
