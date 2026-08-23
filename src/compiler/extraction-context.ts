/**
 * Bounded deduplication context for concept extraction.
 *
 * The context is deliberately a deep module: callers only select candidates
 * and record provisional concepts. Embedding failures are contained here and
 * degrade to a compact frontmatter catalog, never to the full wiki index.
 */
import path from "path";
import { slugify } from "../utils/markdown.js";
import { scanWikiPages } from "./indexgen.js";
import {
  CONCEPTS_DIR,
  EXTRACTION_DEDUP_ENV,
  EXTRACTION_TOP_K_DEFAULT,
  EXTRACTION_TOP_K_ENV,
  EXTRACTION_TOP_K_MAX,
} from "../utils/constants.js";
import { getActiveEmbeddingProviderName, getEmbeddingProvider } from "../utils/embedding-provider.js";
import { embedTextBatch, resolveEmbedBatchSize } from "../utils/embeddings-batch.js";
import {
  findRelevantConceptPagesV3,
  loadEmbeddingsForSearch,
} from "../utils/embeddings-load.js";
import type { ExtractedConcept } from "../utils/types.js";

export interface ConceptCandidate {
  slug: string;
  title: string;
  summary: string;
  aliases: string[];
  score?: number;
}

/** Candidate provenance used to decide how much context reaches the prompt. */
export type CandidateSource = "catalog" | "semantic";

/** A selected candidate with its prompt-context provenance. */
export interface SelectedConceptCandidate extends ConceptCandidate {
  source: CandidateSource;
}

export interface ExtractionContextOptions {
  strategy?: "auto" | "semantic" | "catalog" | "none";
  topK?: number;
}

export interface ExtractionContext {
  select(source: string): Promise<SelectedConceptCandidate[]>;
  record(concepts: ExtractedConcept[]): Promise<void>;
}

interface Provisional extends ConceptCandidate {
  vector?: number[];
  pendingEmbedding?: boolean;
}

type ExtractionStrategy = NonNullable<ExtractionContextOptions["strategy"]>;

function strategy(options: ExtractionContextOptions): ExtractionStrategy {
  const value = options.strategy ?? process.env[EXTRACTION_DEDUP_ENV] ?? "auto";
  return value === "semantic" || value === "catalog" || value === "none" ? value : "auto";
}

function topK(options: ExtractionContextOptions): number {
  const raw = options.topK ?? Number(process.env[EXTRACTION_TOP_K_ENV] ?? EXTRACTION_TOP_K_DEFAULT);
  return Math.max(
    1,
    Math.min(EXTRACTION_TOP_K_MAX, Number.isFinite(raw) ? Math.floor(raw) : EXTRACTION_TOP_K_DEFAULT),
  );
}

async function loadCatalog(root: string): Promise<ConceptCandidate[]> {
  const pages = await scanWikiPages(path.join(root, CONCEPTS_DIR));
  return pages.flatMap(({ slug, meta }) => {
    if (typeof meta.title !== "string" || meta.orphaned === true) return [];
    const aliases = Array.isArray(meta.aliases)
      ? meta.aliases.filter((alias): alias is string => typeof alias === "string")
      : [];
    return [{
      slug,
      title: meta.title,
      summary: typeof meta.summary === "string" ? meta.summary : "",
      aliases,
    }];
  });
}

function exactMatches(source: string, catalog: Provisional[]): Provisional[] {
  const haystack = source.toLocaleLowerCase();
  return catalog.filter((candidate) => [candidate.slug, candidate.title, ...candidate.aliases]
    .some((term) => term.length > 0 && haystack.includes(term.toLocaleLowerCase())));
}

function chunks(source: string): string[] {
  const limit = 12_000;
  const out: string[] = [];
  for (let offset = 0; offset < source.length; offset += limit) out.push(source.slice(offset, offset + limit));
  return out.length ? out : [source];
}

/** Create a run-local extraction context with catalog fallback and semantic retrieval. */
export async function createExtractionContext(
  root: string,
  options: ExtractionContextOptions = {},
): Promise<ExtractionContext> {
  const mode = strategy(options);
  const k = topK(options);
  const catalog = await loadCatalog(root);
  const provisional: Provisional[] = [];

  async function select(source: string): Promise<SelectedConceptCandidate[]> {
    if (mode === "none") return [];
    const all: Provisional[] = [...catalog, ...uniqueProvisional(catalog, provisional)];
    const exact = exactMatches(source, all);
    if (mode === "catalog") return exact.map((candidate) => present(candidate, "catalog"));
    if (mode === "auto" && exact.length >= k) {
      return exact.map((candidate) => present(candidate, "catalog"));
    }

    const selected = new Map<string, SelectedConceptCandidate>();
    addSelected(selected, exact, "catalog");
    const semanticWorked = await addSemanticCandidates(root, source, k, all, selected);
    if (!semanticWorked) addCatalogFallback(selected, catalog);
    return [...selected.values()];
  }

  async function record(concepts: ExtractedConcept[]): Promise<void> {
    if (mode === "none") return;
    const fresh: Provisional[] = [];
    for (const concept of concepts) {
      const slug = slugify(concept.concept);
      if (!slug) continue;
      if (provisional.some((item) => item.slug === slug) || fresh.some((item) => item.slug === slug)) continue;
      fresh.push({ slug, title: concept.concept, summary: concept.summary, aliases: [], pendingEmbedding: true });
    }
    if (fresh.length === 0) return;
    // Deliberately no embedding here: vectors are computed lazily (and batched)
    // by the next select() that actually ranks provisional candidates, so a
    // compile without later sources issues no extra embedding requests.
    provisional.push(...fresh);
  }

  return { select, record };
}

/** Keep provisional concepts from replacing a live catalog page with the same slug. */
function uniqueProvisional(catalog: ConceptCandidate[], provisional: Provisional[]): Provisional[] {
  return provisional.filter((candidate) => !catalog.some((page) => page.slug === candidate.slug));
}

/** Add exact matches while retaining their compact catalog presentation. */
function addSelected(
  selected: Map<string, SelectedConceptCandidate>,
  candidates: Provisional[],
  source: CandidateSource,
): void {
  for (const candidate of candidates) selected.set(candidate.slug, present(candidate, source));
}

/** Try semantic retrieval; a failed attempt deliberately signals compact fallback. */
async function addSemanticCandidates(
  root: string,
  source: string,
  k: number,
  all: Provisional[],
  selected: Map<string, SelectedConceptCandidate>,
): Promise<boolean> {
  try {
    let worked = false;
    const semantic = new Map<string, SelectedConceptCandidate>();
    const outcome = await loadEmbeddingsForSearch(root);
    if (outcome.store) {
      const hits = await semanticHits(root, outcome.store, source, k);
      addSemanticHits(all, hits, semantic);
      worked = semantic.size > 0;
    }
    await embedPendingProvisionals(all);
    const provisional = all.filter(hasVector);
    if (provisional.length > 0) {
      const hits = await provisionalHits(source, provisional, k);
      addProvisionalHits(hits, semantic);
      worked = worked || semantic.size > 0;
    }
    mergeSemanticCandidates(selected, semantic, k);
    return worked;
  } catch {
    return false;
  }
}

/** Lazily embed provisionals that still lack vectors — one batched request, never per item. */
async function embedPendingProvisionals(all: Provisional[]): Promise<void> {
  const pending = all.filter((item) => !hasVector(item) && item.pendingEmbedding === true);
  if (pending.length === 0) return;
  try {
    const vectors = await embedTextBatch(
      getEmbeddingProvider(),
      pending.map((item) => `${item.title}\n${item.summary}`),
      resolveEmbedBatchSize(getActiveEmbeddingProviderName()),
      undefined,
      "document",
    );
    pending.forEach((item, index) => {
      item.vector = vectors[index];
    });
  } finally {
    // Whether embedding worked or failed, do not retry every select: exact-match still covers them.
    for (const item of pending) item.pendingEmbedding = false;
  }
}

function hasVector(item: Provisional): item is Provisional & { vector: number[] } {
  return Array.isArray(item.vector) && item.vector.length > 0;
}

function addSemanticHits(
  all: Provisional[],
  hits: Array<{ slug: string; score: number }>,
  selected: Map<string, SelectedConceptCandidate>,
): void {
  for (const hit of hits) {
    const candidate = all.find((item) => item.slug === hit.slug);
    if (candidate) selected.set(candidate.slug, present(candidate, "semantic", hit.score));
  }
}

async function provisionalHits(
  source: string,
  candidates: Array<Provisional & { vector: number[] }>,
  k: number,
): Promise<Array<{ candidate: Provisional; score: number }>> {
  const best = new Map<string, { candidate: Provisional; score: number }>();
  for (const chunk of chunks(source)) {
    const vector = await getEmbeddingProvider().embed(chunk, "query");
    const ranked = candidates
      .map((candidate) => ({ candidate, score: dotSimilarity(vector, candidate.vector) }))
      .sort((a, b) => b.score - a.score);
    for (const hit of ranked.slice(0, k)) {
      const previous = best.get(hit.candidate.slug);
      if (!previous || hit.score > previous.score) best.set(hit.candidate.slug, hit);
    }
  }
  return [...best.values()].sort((a, b) => b.score - a.score).slice(0, k);
}

function addProvisionalHits(
  hits: Array<{ candidate: Provisional; score: number }>,
  selected: Map<string, SelectedConceptCandidate>,
): void {
  for (const hit of hits) selected.set(hit.candidate.slug, present(hit.candidate, "semantic", hit.score));
}

/** Merge store and provisional hits under one semantic top-k cap. */
function mergeSemanticCandidates(
  selected: Map<string, SelectedConceptCandidate>,
  semantic: Map<string, SelectedConceptCandidate>,
  k: number,
): void {
  const ranked = [...semantic.values()]
    .sort((a, b) => (b.score ?? -1) - (a.score ?? -1))
    .slice(0, k);
  for (const candidate of ranked) selected.set(candidate.slug, candidate);
}

function addCatalogFallback(
  selected: Map<string, SelectedConceptCandidate>,
  catalog: ConceptCandidate[],
): void {
  for (const candidate of catalog) {
    if (!selected.has(candidate.slug)) selected.set(candidate.slug, present(candidate, "catalog"));
  }
}


/** Strip internal vectors and mark the source allowed to render a summary. */
function present(
  candidate: Provisional,
  source: CandidateSource,
  score?: number,
): SelectedConceptCandidate {
  return {
    slug: candidate.slug,
    title: candidate.title,
    summary: candidate.summary,
    aliases: candidate.aliases,
    ...(score === undefined ? {} : { score }),
    source,
  };
}

function dotSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length || a.length === 0) return -1;
  let dot = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    aa += a[i] ** 2;
    bb += b[i] ** 2;
  }
  return aa && bb ? dot / Math.sqrt(aa * bb) : -1;
}

async function semanticHits(
  root: string,
  store: Parameters<typeof findRelevantConceptPagesV3>[1],
  source: string,
  k: number,
): Promise<Array<{ slug: string; score: number }>> {
  const best = new Map<string, number>();
  for (const chunk of chunks(source)) {
    const result = await findRelevantConceptPagesV3(root, store, "search", chunk, k);
    for (const hit of result.hits) best.set(hit.slug, Math.max(best.get(hit.slug) ?? -1, hit.score));
  }
  return [...best.entries()]
    .map(([slug, score]) => ({ slug, score }))
    .sort((a, b) => b.score - a.score)
    .slice(0, k);
}
