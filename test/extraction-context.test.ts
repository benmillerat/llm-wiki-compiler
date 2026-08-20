/**
 * Regression coverage for bounded extraction deduplication.
 *
 * These tests exercise the public extraction-context and extraction-phase
 * seams: semantic retrieval is capped, fallback context is compact, parser
 * identity is validated against the selected candidates, and provisional
 * concepts survive from one extraction to the next.
 */

import { describe, it, expect, afterEach, beforeEach, vi } from "vitest";
import { mkdir, rm, writeFile } from "fs/promises";
import path from "path";
import { createExtractionContext } from "../src/compiler/extraction-context.js";
import { runExtractionPhases } from "../src/compiler/extraction-phase.js";
import { parseConcepts } from "../src/compiler/prompts.js";
import * as embeddingLoad from "../src/utils/embeddings-load.js";
import * as embeddingProvider from "../src/utils/embedding-provider.js";
import * as llm from "../src/utils/llm.js";
import type { EmbeddingStoreV3 } from "../src/utils/embeddings-store.js";
import type { LLMProvider } from "../src/utils/provider.js";
import type { WikiState } from "../src/utils/types.js";

const EMPTY_STATE: WikiState = { version: 1, indexHash: "", sources: {} };
const EMBEDDING_STORE = {
  version: 3,
  model: "test",
  dimensions: 2,
  entries: [],
  chunks: [],
} as EmbeddingStoreV3;

async function makeRoot(label: string): Promise<string> {
  const root = path.join("/tmp", `llmwiki-extraction-${label}-${Date.now()}-${Math.random()}`);
  await mkdir(path.join(root, "sources"), { recursive: true });
  await mkdir(path.join(root, "wiki", "concepts"), { recursive: true });
  return root;
}

async function writeConcept(
  root: string,
  slug: string,
  title: string,
  summary: string,
  aliases: string[] = [],
): Promise<void> {
  const aliasLines = aliases.map((alias) => `  - ${alias}`).join("\n");
  const aliasesBlock = aliases.length > 0 ? `aliases:\n${aliasLines}\n` : "";
  const frontmatter = `---\ntitle: ${title}\nsummary: ${summary}\n${aliasesBlock}---\n\nBody.\n`;
  await writeFile(path.join(root, "wiki", "concepts", `${slug}.md`), frontmatter, "utf8");
}

async function writeSource(root: string, content = "A source without an exact catalog term."): Promise<void> {
  await writeFile(path.join(root, "sources", "source.md"), content, "utf8");
}

async function runOneExtraction(root: string): Promise<string> {
  const prompts: string[] = [];
  vi.spyOn(llm, "callClaude").mockImplementation(async ({ system }) => {
    prompts.push(system);
    return JSON.stringify({ concepts: [] });
  });
  await runExtractionPhases(
    root,
    [{ file: "source.md", status: "new" }],
    EMPTY_STATE,
    [{ file: "source.md", status: "new" }],
    1,
  );
  return prompts[0] ?? "";
}

describe("bounded extraction context", () => {
  beforeEach(() => {
    delete process.env.LLMWIKI_EXTRACTION_DEDUP;
    delete process.env.LLMWIKI_EXTRACTION_TOP_K;
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("semantic selection returns top-k concept candidates plus exact alias matches", async () => {
    const root = await makeRoot("semantic");
    try {
      await writeConcept(root, "legacy-topic", "Legacy Topic", "legacy summary", ["old name"]);
      await writeConcept(root, "alpha", "Alpha", "alpha summary");
      await writeConcept(root, "beta", "Beta", "beta summary");
      await writeConcept(root, "ignored", "Ignored", "ignored summary");
      vi.spyOn(embeddingLoad, "loadEmbeddingsForSearch").mockResolvedValue({
        store: EMBEDDING_STORE,
        warnings: [],
        stalePageIds: [],
      });
      vi.spyOn(embeddingLoad, "findRelevantConceptPagesV3").mockResolvedValue({
        hits: [
          { pageId: "concepts/alpha", slug: "alpha", title: "Alpha", summary: "alpha summary", score: 0.9 },
          { pageId: "concepts/beta", slug: "beta", title: "Beta", summary: "beta summary", score: 0.8 },
        ],
        stalePageIds: [],
      });

      const context = await createExtractionContext(root, { strategy: "semantic", topK: 2 });
      const selected = await context.select("A document referring to the old name.");

      expect(selected.map((candidate) => candidate.slug)).toEqual(["legacy-topic", "alpha", "beta"]);
      expect(selected.find((candidate) => candidate.slug === "ignored")).toBeUndefined();
      expect(selected.find((candidate) => candidate.slug === "alpha")?.source).toBe("semantic");
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it("missing, stale, and failing embeddings use compact catalog context and still extract", async () => {
    const failures = ["missing", "stale", "failing"] as const;
    for (const failure of failures) {
      const root = await makeRoot(`fallback-${failure}`);
      try {
        const summary = `FULL-SUMMARY-${failure}-${"x".repeat(2_000)}`;
        await writeConcept(root, "known-topic", "Known Topic", summary, ["known alias"]);
        await writeSource(root);
        const loadSpy = vi.spyOn(embeddingLoad, "loadEmbeddingsForSearch");
        if (failure === "failing") loadSpy.mockRejectedValue(new Error("embedding provider failed"));
        else loadSpy.mockResolvedValue({ store: null, warnings: [], stalePageIds: [] });

        const prompt = await runOneExtraction(root);
        expect(prompt).toContain("Known Topic");
        expect(prompt).toContain("known-topic");
        expect(prompt).toContain("known alias");
        expect(prompt).not.toContain(summary);
      } finally {
        await rm(root, { recursive: true, force: true });
        vi.restoreAllMocks();
      }
    }
  });

  it("derives is_new from an existing_slug only when that slug is in the candidate set", () => {
    const output = parseConcepts(JSON.stringify({
      concepts: [
        { concept: "Known", summary: "known", is_new: true, existing_slug: "known" },
        { concept: "Unknown", summary: "unknown", is_new: false, existing_slug: "not-a-candidate" },
      ],
    }), new Set(["known"]));

    expect(output[0]).toMatchObject({ is_new: false, existing_slug: "known" });
    expect(output[1]).toMatchObject({ is_new: true, existing_slug: null });
  });

  it("makes provisional concepts available to a later select call", async () => {
    const root = await makeRoot("provisional");
    try {
      const provider: LLMProvider = {
        complete: async () => "",
        stream: async () => "",
        toolCall: async () => "",
        embed: async () => [1, 0],
      };
      vi.spyOn(embeddingProvider, "getEmbeddingProvider").mockReturnValue(provider);
      const context = await createExtractionContext(root, { strategy: "semantic", topK: 2 });
      await context.record([{
        concept: "Provisional Topic",
        summary: "recorded earlier",
        is_new: true,
      }]);

      const selected = await context.select("The later source discusses Provisional Topic.");
      expect(selected.map((candidate) => candidate.slug)).toContain("provisional-topic");
      expect(selected.find((candidate) => candidate.slug === "provisional-topic")?.title)
        .toBe("Provisional Topic");
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it("keeps fallback extraction prompts bounded and out of the full index", async () => {
    const root = await makeRoot("prompt-bound");
    try {
      await writeFile(
        path.join(root, "wiki", "index.md"),
        "# Full index\n\nFULL-INDEX-SENTINEL\n",
        "utf8",
      );
      for (let index = 0; index < 60; index += 1) {
        await writeConcept(
          root,
          `catalog-${index}`,
          `Catalog Topic ${index}`,
          `SUMMARY-${index}-${"y".repeat(4_000)}`,
          [`alias-${index}`],
        );
      }
      await writeSource(root);
      vi.spyOn(embeddingLoad, "loadEmbeddingsForSearch").mockResolvedValue({
        store: null,
        warnings: [{ code: "embedding-index-outdated", message: "missing" }],
        stalePageIds: [],
      });

      const prompt = await runOneExtraction(root);
      expect(prompt).toContain("Catalog Topic 0");
      expect(prompt).toContain("alias-0");
      expect(prompt).not.toContain("FULL-INDEX-SENTINEL");
      expect(prompt).not.toContain("SUMMARY-0-");
      expect(prompt.length).toBeLessThan(12_000);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });
});
