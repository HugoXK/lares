/**
 * dsh-plugin-lares — DeepSeek Harness bridge for Lares companion semantics.
 *
 * The bridge is deliberately thin: Lares owns ranking, persona compilation, and
 * the safety policy, and this plugin only adapts them to dsh's extension points.
 *
 *   ctx.tools          relic_search / relic_write / persona_render
 *   ctx.systemPrompt   stable persona prefix + budgeted relic block
 *   agent/pre-step     screens the turn through Lares' policy and refuses it
 *
 * Retrieval is never reimplemented here: every relic comes from
 * `POST /v1/retrieve`, and every write goes through the provenance-checked
 * `POST /v1/characters/{id}/memories`. See README.md for the wiring and
 * test/e2e.test.mjs for the executable contract.
 */

import { createHash } from "node:crypto";

export const name = "dsh-plugin-lares";

export const inject = ["llm", "systemPrompt", "tools", "sessions"];

/** Characters per token used by the service's ``CHARS_PER_TOKEN``. */
const CHARS_PER_TOKEN = 4;

/** dsh runs the persona prefix section at the order it reports for this name. */
const PERSONA_ORDER_SECTION = "DEPLOYMENT_PERSONA_PREFIX";

/** The correlation header the service binds to the request trace (#50). */
export const TRACE_HEADER = "X-Lares-Trace-Id";

export type LaresConfig = {
  baseUrl?: string;
  characterId?: string;
  apiKey?: string;
  topK?: number;
  promptBudgetTokens?: number;
  timeoutMs?: number;
};

export type LaresRelic = {
  memory_id: string;
  text: string;
  score?: number;
};

export type PromptResult = {
  text: string;
  hash: string;
  withinBudget: boolean;
  included: number;
};

type ToolExec =
  | {
      sessionId?: string;
      turn?: number;
      agent?: { sessionId?: string; id?: string };
    }
  | undefined;

type LaresErrorCode =
  | "auth_failed"
  | "forbidden"
  | "rate_limited"
  | "upstream_error"
  | "request_failed"
  | "unreachable"
  | "cancelled"
  | "missing_api_key"
  | "missing_config"
  | "invalid_arguments";

/**
 * A tool failure with a stable ``code``, HTTP ``status`` (0 when no request was
 * made), and the scoped key's prefix — never the key itself.
 */
export class LaresToolError extends Error {
  code: LaresErrorCode;
  status: number;
  keyPrefix: string;

  constructor(
    code: LaresErrorCode,
    message: string,
    options: { status?: number; keyPrefix?: string } = {},
  ) {
    super(message);
    this.name = "LaresToolError";
    this.code = code;
    this.status = options.status ?? 0;
    this.keyPrefix = options.keyPrefix ?? "none";
  }
}

/** The first eight characters of a scoped key, safe for logs and errors. */
export function keyPrefix(key: string): string {
  if (!key) return "none";
  return key.length > 8 ? `${key.slice(0, 8)}\u2026` : "\u2026";
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

/** Deterministic per-turn correlation id: 128 bits of a namespaced digest. */
export function traceIdFor(sessionId: string, turn: number): string {
  return sha256(`lares:dsh:v1:${sessionId}:${turn}`).slice(0, 32);
}

/** `ceil(code points / 4)`, the service's documented token estimate. */
export function estimateTokens(text: string): number {
  return Math.ceil(Array.from(text).length / CHARS_PER_TOKEN);
}

function normaliseRelicText(text: string): string {
  return String(text || "")
    .replace(/\s+/g, " ")
    .trim();
}

/**
 * Compose the stable persona prefix with a relic block under a token budget.
 *
 * Truncation happens on relic boundaries: a relic is either fully present as
 * one `- [relic:<id>] ...` line or absent. The persona itself is never dropped —
 * an empty identity is worse than a slightly over-budget prompt — so a persona
 * that alone exceeds the budget reports `withinBudget: false`.
 */
export function assemblePrompt(
  persona: string,
  relics: LaresRelic[],
  options: { budgetTokens?: number } = {},
): PromptResult {
  const budget = Math.max(0, Math.floor(options.budgetTokens ?? 0));
  const personaText = `## Persona\n${String(persona || "").trim()}`;
  let text = personaText;
  let block = "";
  let included = 0;
  for (const relic of relics || []) {
    const body = normaliseRelicText(relic.text);
    if (!body) continue;
    const line = `- [relic:${relic.memory_id}] ${body}`;
    const nextBlock = block ? `${block}\n${line}` : `## Relics\n${line}`;
    const candidate = `${personaText}\n\n${nextBlock}`;
    if (estimateTokens(candidate) > budget) continue;
    block = nextBlock;
    text = candidate;
    included += 1;
  }
  return {
    text,
    hash: sha256(text),
    withinBudget: estimateTokens(text) <= budget,
    included,
  };
}

function lastUserText(messages: unknown): string {
  if (!Array.isArray(messages)) return "";
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index] as {
      role?: string;
      content?: unknown;
    };
    if (!message || message.role !== "user") continue;
    if (typeof message.content === "string") return message.content;
    if (Array.isArray(message.content)) {
      return message.content
        .map((part) => {
          if (typeof part === "string") return part;
          const typed = part as { text?: string };
          return typed?.text || "";
        })
        .join("");
    }
  }
  return "";
}

function textArgument(args: any, key: string): string {
  const value = args?.[key];
  if (typeof value !== "string" || !value.trim()) {
    throw new LaresToolError("invalid_arguments", `${key} is required`);
  }
  return value.trim();
}

export function apply(ctx: any, config: LaresConfig = {}): void {
  const baseUrl = String(config.baseUrl || "http://127.0.0.1:8787").replace(
    /\/+$/,
    "",
  );
  const apiKey = String(config.apiKey || "");
  const characterId = String(config.characterId || "");
  const topK = Math.max(1, Math.min(50, Math.floor(config.topK ?? 6)));
  const promptBudgetTokens = Math.max(
    1,
    Math.floor(config.promptBudgetTokens ?? 400),
  );
  const timeoutMs = Math.max(100, Math.floor(config.timeoutMs ?? 10000));

  // One lifecycle per plugin instance: tools in one process (and one test
  // file) never share state or a disposed signal.
  const lifecycle = new AbortController();
  let sessionId = "unknown";
  let turn = 0;
  let persona: {
    systemPrompt: string;
    sections: Record<string, string>;
    issues: string[];
  } | null = null;
  let personaLoad: Promise<typeof persona | null> | null = null;
  let prompt: PromptResult = {
    text: "",
    hash: "",
    withinBudget: true,
    included: 0,
  };
  let lastRelics: LaresRelic[] = [];

  function resolveTraceId(exec: ToolExec): string {
    const resolvedSession =
      exec?.sessionId ??
      exec?.agent?.sessionId ??
      exec?.agent?.id ??
      sessionId;
    const resolvedTurn = Number.isInteger(exec?.turn)
      ? Number(exec?.turn)
      : turn;
    return traceIdFor(String(resolvedSession), resolvedTurn);
  }

  function fail(
    code: LaresErrorCode,
    message: string,
    status = 0,
  ): LaresToolError {
    return new LaresToolError(code, message, {
      status,
      keyPrefix: keyPrefix(apiKey),
    });
  }

  function statusError(status: number, payload: any): LaresToolError {
    const serverMessage = payload?.error?.message;
    const detail = serverMessage ? `: ${serverMessage}` : "";
    const prefix = keyPrefix(apiKey);
    if (status === 401) {
      return fail(
        "auth_failed",
        `Lares rejected the scoped key (prefix: ${prefix}). Check apiKey.`,
        401,
      );
    }
    if (status === 403) {
      return fail(
        "forbidden",
        `Lares denied this call for the scoped key (prefix: ${prefix})${detail}`,
        403,
      );
    }
    if (status === 429) {
      return fail(
        "rate_limited",
        `Lares rate-limited the scoped key (prefix: ${prefix}); retry later.`,
        429,
      );
    }
    if (status >= 500) {
      return fail(
        "upstream_error",
        `Lares failed with ${status}${detail} (key prefix: ${prefix}).`,
        status,
      );
    }
    return fail(
      "request_failed",
      `Lares rejected the request with ${status}${detail} (key prefix: ${prefix}).`,
      status,
    );
  }

  async function request(
    method: string,
    route: string,
    body: unknown,
    exec: ToolExec,
  ): Promise<any> {
    if (!apiKey) {
      throw fail(
        "missing_api_key",
        "Lares API key is not configured. Set apiKey to a scoped key.",
      );
    }
    if (!characterId) {
      throw fail(
        "missing_config",
        "Lares characterId is not configured; set the character this bridge speaks for.",
      );
    }
    const traceId = resolveTraceId(exec);
    const call = new AbortController();
    const onDispose = () => call.abort();
    lifecycle.signal.addEventListener("abort", onDispose, { once: true });
    const timer = setTimeout(() => call.abort(), timeoutMs);
    let response: Response;
    try {
      response = await fetch(`${baseUrl}${route}`, {
        method,
        signal: call.signal,
        headers: {
          Authorization: `Bearer ${apiKey}`,
          "Content-Type": "application/json",
          [TRACE_HEADER]: traceId,
        },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch (error) {
      if (lifecycle.signal.aborted) {
        throw fail(
          "cancelled",
          "The Lares bridge was disposed before the call finished.",
        );
      }
      const reason = error instanceof Error ? error.message : String(error);
      throw fail(
        "unreachable",
        `Lares is unreachable at ${baseUrl}: ${reason}`,
      );
    } finally {
      clearTimeout(timer);
      lifecycle.signal.removeEventListener("abort", onDispose);
    }
    const text = await response.text();
    let payload: any = null;
    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = null;
      }
    }
    if (!response.ok) throw statusError(response.status, payload);
    return payload;
  }

  async function ensurePersona(exec: ToolExec) {
    if (persona) return persona;
    if (!personaLoad) {
      personaLoad = request(
        "GET",
        `/v1/characters/${encodeURIComponent(characterId)}`,
        undefined,
        exec,
      )
        .then((payload) => {
          const compiled = payload?.persona ?? {};
          persona = {
            // ``rendered`` is the compiled card prompt (identity, personality,
            // voice, canon); ``system_prompt`` is only the raw voice field, so
            // it stays as the fallback for servers that predate the split.
            systemPrompt: String(
              compiled.rendered ||
                compiled.system_prompt ||
                `Name: ${payload?.name || "the character"}`,
            ),
            sections: compiled.sections ?? {},
            issues: Array.isArray(compiled.issues) ? compiled.issues : [],
          };
          rebuildPrompt([]);
          return persona;
        })
        .catch((error) => {
          personaLoad = null;
          throw error;
        });
    }
    return personaLoad;
  }

  function rebuildPrompt(relics: LaresRelic[], budgetTokens?: number): void {
    lastRelics = relics;
    if (!persona) return;
    prompt = assemblePrompt(persona.systemPrompt, relics, {
      budgetTokens: budgetTokens ?? promptBudgetTokens,
    });
  }

  async function retrieve(
    query: string,
    exec: ToolExec,
    options: { topK?: number; budgetTokens?: number } = {},
  ): Promise<{ citations: LaresRelic[]; payload: any }> {
    await ensurePersona(exec);
    const payload = await request(
      "POST",
      "/v1/retrieve",
      {
        character_id: characterId,
        query,
        top_k: Math.max(
          1,
          Math.min(50, Math.floor(options.topK ?? topK)),
        ),
        budget_tokens: Math.max(
          1,
          Math.min(4000, Math.floor(options.budgetTokens ?? 800)),
        ),
      },
      exec,
    );
    const citations: LaresRelic[] = Array.isArray(payload?.citations)
      ? payload.citations.map((citation: any) => ({
          memory_id: String(citation.memory_id),
          text: String(citation.text || ""),
          score: citation.score,
        }))
      : [];
    rebuildPrompt(citations);
    return { citations, payload };
  }

  ctx.systemPrompt.section({
    name: "lares.persona",
    order:
      (typeof ctx.systemPrompt.getSectionOrder === "function" &&
        ctx.systemPrompt.getSectionOrder(PERSONA_ORDER_SECTION)) ??
      0,
    text: () =>
      prompt.text ||
      `## Persona\n${persona?.systemPrompt || "(Lares persona is still loading)"}`,
  });

  ctx.effect(() => {
    // Abort in-flight calls and stop the background persona load when dsh
    // unloads the plugin.
    lifecycle.abort();
    return () => lifecycle.abort();
  }, "lares:bridge");

  ctx.tools.register({
    name: "relic_search",
    description:
      "Search Lares relics (memories) for a query. Returns scored citations with ids, text, and a per-turn trace id.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string", minLength: 1 },
        top_k: { type: "integer", minimum: 1, maximum: 50 },
        budget_tokens: { type: "integer", minimum: 1, maximum: 4000 },
      },
      required: ["query"],
      additionalProperties: false,
    },
    output: {
      schema: {
        type: "object",
        properties: {
          character_id: { type: "string" },
          query: { type: "string" },
          citations: { type: "array" },
          prompt_hash: { type: "string" },
          trace_id: { type: "string" },
        },
        required: ["citations", "trace_id"],
      },
      render(_args: any, value: any) {
        const lines = (value.citations || []).map(
          (citation: LaresRelic) =>
            `- [relic:${citation.memory_id}] ${normaliseRelicText(citation.text)}`,
        );
        return [
          {
            type: "text",
            text: lines.length
              ? `${lines.length} relic(s) for "${value.query}":\n${lines.join("\n")}`
              : `No relics matched "${value.query}".`,
          },
        ];
      },
    },
    async execute(args: any, exec: any) {
      const query = textArgument(args, "query");
      const { citations, payload } = await retrieve(query, exec, {
        topK: args?.top_k,
        budgetTokens: args?.budget_tokens,
      });
      return {
        character_id: payload.character_id,
        query,
        citations,
        prompt_hash: prompt.hash,
        trace_id: resolveTraceId(exec),
      };
    },
  });

  ctx.tools.register({
    name: "relic_write",
    description:
      "Write one Lares relic with its turn provenance. source_turn_id is required; a relic without a turn is rejected by the service.",
    parameters: {
      type: "object",
      properties: {
        kind: {
          type: "string",
          enum: ["fact", "event", "preference", "promise", "relationship"],
        },
        text: { type: "string", minLength: 1 },
        source_turn_id: { type: "integer", minimum: 1 },
        source_id: { type: "string" },
        importance: { type: "number", minimum: 0, maximum: 1 },
        confidence: { type: "number", minimum: 0, maximum: 1 },
      },
      required: ["kind", "text", "source_turn_id"],
      additionalProperties: false,
    },
    output: {
      schema: {
        type: "object",
        properties: {
          memory_id: { type: "string" },
          text: { type: "string" },
          source_turn: { type: "integer" },
          decision_id: { type: ["string", "null"] },
          trace_id: { type: "string" },
        },
        required: ["memory_id", "source_turn", "trace_id"],
      },
      render(_args: any, value: any) {
        return [
          {
            type: "text",
            text: `Wrote [relic:${value.memory_id}] (turn ${value.source_turn}); decision ${value.decision_id || "not recorded"}.`,
          },
        ];
      },
    },
    async execute(args: any, exec: any) {
      const body: Record<string, any> = {
        kind: textArgument(args, "kind"),
        text: textArgument(args, "text"),
        source_turn_id: args?.source_turn_id,
      };
      if (args?.source_id !== undefined) body.source_id = args.source_id;
      if (args?.importance !== undefined) body.importance = args.importance;
      if (args?.confidence !== undefined) body.confidence = args.confidence;
      const payload = await request(
        "POST",
        `/v1/characters/${encodeURIComponent(characterId)}/memories`,
        body,
        exec,
      );
      const memory = payload?.memory ?? {};
      return {
        memory_id: memory.id,
        text: memory.text,
        kind: memory.kind,
        source_turn: memory.source_turn,
        source_id: memory.source_id,
        decision_id: payload?.decision_id ?? null,
        trace_id: resolveTraceId(exec),
      };
    },
  });

  ctx.tools.register({
    name: "persona_render",
    description:
      "Render the character's Lares persona plus a budgeted relic block, returning the exact prompt text and its hash.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string" },
        budget_tokens: { type: "integer", minimum: 1, maximum: 4000 },
      },
      additionalProperties: false,
    },
    output: {
      schema: {
        type: "object",
        properties: {
          character_id: { type: "string" },
          persona: { type: "object" },
          relics: { type: "array" },
          prompt: { type: "string" },
          prompt_hash: { type: "string" },
          within_budget: { type: "boolean" },
          trace_id: { type: "string" },
        },
        required: ["prompt", "prompt_hash", "within_budget", "trace_id"],
      },
      render(_args: any, value: any) {
        return [
          {
            type: "text",
            text: `Prompt ${value.prompt_hash.slice(0, 12)}\u2026 (${estimateTokens(value.prompt)} tokens, budget ${value.within_budget ? "met" : "exceeded"}).\n\n${value.prompt}`,
          },
        ];
      },
    },
    async execute(args: any, exec: any) {
      await ensurePersona(exec);
      const query =
        typeof args?.query === "string" ? args.query.trim() : "";
      if (query) {
        await retrieve(query, exec, {
          budgetTokens: Math.min(
            Number(args?.budget_tokens ?? promptBudgetTokens),
            4000,
          ),
        });
      } else if (!prompt.text) {
        rebuildPrompt([]);
      }
      return {
        character_id: characterId,
        persona: {
          sections: persona?.sections ?? {},
          system_prompt: persona?.systemPrompt ?? "",
          issues: persona?.issues ?? [],
        },
        relics: lastRelics,
        prompt: prompt.text,
        prompt_hash: prompt.hash,
        within_budget: prompt.withinBudget,
        trace_id: resolveTraceId(exec),
      };
    },
  });

  ctx.on("agent/pre-step", async (payload: any, next: any) => {
    if (payload?.agent?.sessionId) {
      sessionId = String(payload.agent.sessionId);
    } else if (payload?.agent?.id) {
      sessionId = String(payload.agent.id);
    }
    if (Number.isInteger(payload?.turn)) turn = Number(payload.turn);
    const text = lastUserText(payload?.messages).trim();
    if (!text) return next(payload);
    const exec = { sessionId, turn };
    const verdict = await request("POST", "/v1/safety/screen", { text }, exec);
    // `support` is not a refusal: self-harm input must still get the resource
    // answer the chat path produces, so only `block` closes the turn.
    if (verdict?.action === "block") return { kind: "reject" };
    try {
      await retrieve(text, exec);
    } catch (error) {
      // The reply path screens the message again server-side; a failed prompt
      // refresh must not veto an otherwise allowed turn.
      ctx.logger?.warn?.(
        `[lares] relic refresh failed: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }
    return next(payload);
  });

  // Warm the stable prefix eagerly; an unavailable service must not break
  // plugin loading, so failures wait for the first tool call to report them.
  void ensurePersona(undefined).catch((error: any) => {
    ctx.logger?.info?.(
      `[lares] persona not loaded yet: ${error?.message || String(error)}`,
    );
  });
}
