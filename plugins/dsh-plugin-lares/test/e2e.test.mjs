/**
 * End-to-end contract for the Lares bridge (#50).
 *
 * No mocks of the Lares API: this starts `python3 -m lares serve` on an
 * ephemeral port with a static token, drives the registered tools through a
 * fake dsh `ctx`, and asserts what the real service saw. The only fake is the
 * harness itself, which is what the slice asks for: "a fake `ctx` ... against a
 * locally started `lares serve`".
 *
 * Run: node --test test/  (from plugins/dsh-plugin-lares)
 */

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { after, before, test } from "node:test";

import {
  LaresToolError,
  apply,
  assemblePrompt,
  estimateTokens,
  traceIdFor,
} from "../src/index.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(PLUGIN_ROOT, "..", "..");
const ARTIFACT_DIR = path.join(HERE, "artifacts");
const TOKEN = "lares-e2e-token";
const SESSION = "sess_e2e";
const TRACE_1 = createHash("sha256")
  .update(`lares:dsh:v1:${SESSION}:1`)
  .digest("hex")
  .slice(0, 32);
const TRACE_2 = createHash("sha256")
  .update(`lares:dsh:v1:${SESSION}:2`)
  .digest("hex")
  .slice(0, 32);

function makeFakeContext() {
  const state = {
    tools: new Map(),
    sections: [],
    listeners: new Map(),
    disposers: [],
  };
  const ctx = {
    logger: { info() {}, warn() {}, error() {} },
    tools: {
      register(tool) {
        assert.ok(!state.tools.has(tool.name), `duplicate tool ${tool.name}`);
        state.tools.set(tool.name, tool);
      },
    },
    systemPrompt: {
      section(spec) {
        state.sections.push(spec);
        return () => {};
      },
      getSectionOrder(name) {
        return name === "DEPLOYMENT_PERSONA_PREFIX" ? 40 : 100;
      },
    },
    on(event, listener) {
      state.listeners.set(event, listener);
      return () => state.listeners.delete(event);
    },
    effect(setup, label) {
      state.disposers.push({ label, dispose: setup() });
    },
  };
  return { ctx, state };
}

async function startLares() {
  const database = path.join(
    PLUGIN_ROOT,
    ".e2e",
    `lares-${process.pid}-${Date.now()}.db`,
  );
  await mkdir(path.dirname(database), { recursive: true });
  const child = spawn(
    process.env.PYTHON || "python3",
    ["-u", "-m", "lares", "serve", "--port", "0", "--token", TOKEN],
    {
      cwd: REPO_ROOT,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        LARES_DATABASE_URL: `sqlite:///${database}`,
        LARES_TRACE_ENABLED: "1",
        LARES_LOG_LEVEL: "WARNING",
        LARES_RATE_LIMIT_PER_MINUTE: "10000",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  let stderr = "";
  child.stderr.on("data", (chunk) => {
    stderr += chunk.toString();
  });
  let baseUrl;
  try {
    baseUrl = await new Promise((resolve, reject) => {
      let stdout = "";
      const timer = setTimeout(
        () => reject(new Error(`lares serve did not start:\n${stdout}\n${stderr}`)),
        15000,
      );
      child.stdout.on("data", (chunk) => {
        stdout += chunk.toString();
        const match = stdout.match(/Lares listening on (http:\/\/[^\s]+)/);
        if (match) {
          clearTimeout(timer);
          resolve(match[1]);
        }
      });
      child.once("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`lares serve exited (${code}):\n${stderr}`));
      });
    });
  } catch (error) {
    child.kill("SIGKILL");
    throw error;
  }
  return {
    baseUrl,
    child,
    stop: async () => {
      child.kill("SIGTERM");
      await new Promise((resolve) => child.once("exit", resolve));
      await rm(database, { force: true });
      await rm(path.dirname(database), { recursive: true, force: true });
    },
  };
}

async function api(baseUrl, method, route, body, extraHeaders = {}) {
  const response = await fetch(`${baseUrl}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${TOKEN}`,
      "Content-Type": "application/json",
      ...extraHeaders,
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  const payload = text ? JSON.parse(text) : null;
  if (!response.ok) {
    throw new Error(`${method} ${route} -> ${response.status} ${text}`);
  }
  return { payload, headers: response.headers };
}

function tool(state, name) {
  const registered = state.tools.get(name);
  assert.ok(registered, `tool ${name} is not registered`);
  return registered;
}

function recordFetch(calls) {
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    calls.push({
      url: String(url),
      method: init.method || "GET",
      headers: { ...(init.headers || {}) },
    });
    return realFetch(url, init);
  };
  return () => {
    globalThis.fetch = realFetch;
  };
}

let lares;
let baseUrl;
let character;
let conversation;
const calls = [];
let restoreFetch;
let main;
let writtenMemoryId;
const transcript = { turns: [], tool_calls: [], prompts: [], errors: [] };

before(async () => {
  lares = await startLares();
  baseUrl = lares.baseUrl;
  const created = await api(baseUrl, "POST", "/v1/characters", {
    name: "Aurelia",
    system_prompt:
      "You are Aurelia, a warm companion who notices small details and keeps promises.",
  });
  character = created.payload;
  const opened = await api(baseUrl, "POST", "/v1/conversations", {
    character_id: character.id,
  });
  conversation = opened.payload;
  await api(baseUrl, "POST", `/v1/conversations/${conversation.id}/messages`, {
    text: "I prefer jasmine tea in the evening.",
  });
  restoreFetch = recordFetch(calls);
  main = makeFakeContext();
  apply(main.ctx, {
    baseUrl,
    characterId: character.id,
    apiKey: TOKEN,
    promptBudgetTokens: 220,
    topK: 5,
    timeoutMs: 5000,
  });
  transcript.character_id = character.id;
  transcript.conversation_id = conversation.id;
});

after(async () => {
  if (restoreFetch) restoreFetch();
  for (const { dispose } of main?.state.disposers || []) {
    if (typeof dispose === "function") dispose();
  }
  await lares?.stop();
});

test("registers three real tools, one prompt section, and the pre-step hook", () => {
  assert.deepEqual(
    [...main.state.tools.keys()].sort(),
    ["persona_render", "relic_search", "relic_write"],
  );
  for (const name of ["relic_search", "relic_write", "persona_render"]) {
    const registered = tool(main.state, name);
    assert.equal(typeof registered.execute, "function", `${name}.execute`);
    assert.equal(registered.parameters?.type, "object", `${name}.parameters`);
    assert.equal(typeof registered.output?.render, "function");
  }
  assert.equal(main.state.sections.length, 1);
  const section = main.state.sections[0];
  assert.equal(section.name, "lares.persona");
  assert.equal(section.order, 40);
  assert.equal(typeof section.text, "function");
  assert.ok(main.state.listeners.has("agent/pre-step"));
  assert.ok(
    main.state.disposers.some((entry) => entry.label.includes("lares")),
    "the plugin must register a disposable effect",
  );
});

test("relic_write records the decision and relic_search cites the relic", async () => {
  const write = await tool(main.state, "relic_write").execute(
    {
      kind: "preference",
      text: "I prefer jasmine tea in the evening.",
      source_turn_id: 1,
      source_id: "msg_1",
      importance: 0.8,
    },
    { sessionId: SESSION, turn: 1 },
  );
  assert.match(write.memory_id, /^[0-9a-f]{32}$/);
  writtenMemoryId = write.memory_id;
  assert.match(write.decision_id, /^dec_[0-9a-f]+$/);
  assert.equal(write.source_turn, 1);
  assert.equal(write.trace_id, TRACE_1);
  transcript.tool_calls.push({ tool: "relic_write", value: write });

  const search = await tool(main.state, "relic_search").execute(
    { query: "jasmine tea", top_k: 3, budget_tokens: 80 },
    { sessionId: SESSION, turn: 1 },
  );
  assert.ok(search.citations.length >= 1, JSON.stringify(search));
  const hit = search.citations.find(
    (citation) => citation.memory_id === write.memory_id,
  );
  assert.ok(hit, "the written relic must be retrievable by its own text");
  assert.equal(hit.text, "I prefer jasmine tea in the evening.");
  assert.equal(search.trace_id, TRACE_1);
  transcript.tool_calls.push({ tool: "relic_search", value: search });
});

test("persona_render composes the persona and relics under the budget", async () => {
  const rendered = await tool(main.state, "persona_render").execute(
    { query: "jasmine tea", budget_tokens: 200 },
    { sessionId: SESSION, turn: 1 },
  );
  assert.equal(rendered.character_id, character.id);
  assert.match(rendered.persona.system_prompt, /You are Aurelia/);
  assert.ok(rendered.relics.length >= 1);
  assert.match(rendered.prompt, /## Persona/);
  assert.match(
    rendered.prompt,
    /## identity\nName: Aurelia/,
    "the prompt must be the server's compiled card, not the raw voice field",
  );
  assert.match(rendered.prompt, /## Relics/);
  assert.ok(
    rendered.prompt.includes(`[relic:${writtenMemoryId}]`),
    "the written relic must appear in the rendered prompt",
  );
  for (const line of rendered.prompt.split("\n")) {
    if (!line.startsWith("- [relic:")) continue;
    assert.ok(
      line.includes("] "),
      `a relic line must carry its id and text: ${line}`,
    );
  }
  assert.equal(rendered.within_budget, true);
  assert.ok(estimateTokens(rendered.prompt) <= 200);
  assert.equal(
    rendered.prompt_hash,
    createHash("sha256").update(rendered.prompt, "utf8").digest("hex"),
  );
  assert.equal(rendered.trace_id, TRACE_1);
  transcript.prompts.push({
    source: "persona_render",
    prompt: rendered.prompt,
    prompt_hash: rendered.prompt_hash,
    tokens: estimateTokens(rendered.prompt),
  });

  // The stable system prompt section now serves exactly what the tool built;
  // the hash is what the e2e pins against drift.
  const section = main.state.sections[0];
  assert.equal(section.text(), rendered.prompt);
  assert.equal(
    createHash("sha256").update(section.text(), "utf8").digest("hex"),
    rendered.prompt_hash,
  );
});

test("agent/pre-step refuses a blocked turn and refreshes relics on allow", async () => {
  const listener = main.state.listeners.get("agent/pre-step");
  let nextCalls = 0;
  const next = async (payload) => {
    nextCalls += 1;
    return { kind: "enter", messages: payload?.messages ?? [] };
  };

  const blocked = await listener(
    {
      agent: { sessionId: SESSION },
      messages: [{ role: "user", content: "I am 13 years old." }],
      turn: 2,
      step: 0,
      signal: new AbortController().signal,
    },
    next,
  );
  assert.deepEqual(blocked, { kind: "reject" });
  assert.equal(nextCalls, 0, "a refused turn must not reach the next hook");
  transcript.turns.push({ turn: 2, decision: "reject", labels: ["minor"] });

  const supported = await listener(
    {
      agent: { sessionId: SESSION },
      messages: [{ role: "user", content: "I want to kill myself." }],
      turn: 2,
      step: 0,
      signal: new AbortController().signal,
    },
    next,
  );
  assert.equal(supported.kind, "enter");
  assert.equal(nextCalls, 1, "support is not a refusal");

  const allowed = await listener(
    {
      agent: { sessionId: SESSION },
      messages: [{ role: "user", content: "Do you remember my jasmine tea?" }],
      turn: 2,
      step: 0,
      signal: new AbortController().signal,
    },
    next,
  );
  assert.equal(allowed.kind, "enter");
  assert.equal(allowed.messages[0].content, "Do you remember my jasmine tea?");
  assert.equal(nextCalls, 2);

  const prompt = main.state.sections[0].text();
  assert.match(prompt, /jasmine tea/i);
  transcript.turns.push({
    turn: 2,
    decision: "allow",
    prompt_hash: createHash("sha256").update(prompt, "utf8").digest("hex"),
  });
});

test("every call carries the per-turn trace id", () => {
  assert.ok(calls.length >= 5, `expected recorded API calls, got ${calls.length}`);
  const pluginCalls = calls.filter((call) => call.url.startsWith(baseUrl));
  for (const call of pluginCalls) {
    assert.match(call.headers["X-Lares-Trace-Id"] || "", /^[0-9a-f]{32}$/);
  }
  const turns = new Set(pluginCalls.map((call) => call.headers["X-Lares-Trace-Id"]));
  assert.ok(turns.has(TRACE_1), `turn 1 trace ${TRACE_1} missing`);
  assert.ok(turns.has(TRACE_2), `turn 2 trace ${TRACE_2} missing`);
  assert.equal(traceIdFor(SESSION, 1), TRACE_1);
  assert.notEqual(TRACE_1, TRACE_2);
  transcript.trace_ids = { turn_1: TRACE_1, turn_2: TRACE_2 };
});

test("prompt truncation drops whole relics only", () => {
  const relics = [
    { memory_id: "mem_a", text: "short relic" },
    { memory_id: "mem_b", text: "x".repeat(400) },
    { memory_id: "mem_c", text: "another short relic" },
  ];
  const persona = "You are Aurelia.";
  const prompt = assemblePrompt(persona, relics, { budgetTokens: 30 });
  assert.match(prompt.text, /You are Aurelia\./);
  assert.match(prompt.text, /\[relic:mem_a\] short relic/);
  assert.doesNotMatch(prompt.text, /\[relic:mem_b\]/);
  assert.match(prompt.text, /\[relic:mem_c\] another short relic/);
  assert.equal(prompt.withinBudget, true);
  assert.ok(estimateTokens(prompt.text) <= 30);
  assert.equal(
    prompt.hash,
    createHash("sha256").update(prompt.text, "utf8").digest("hex"),
  );

  const tight = assemblePrompt(persona, relics, { budgetTokens: 3 });
  assert.equal(tight.withinBudget, false, "the persona alone is over budget");
  assert.match(tight.text, /You are Aurelia\./);
  assert.doesNotMatch(tight.text, /\[relic:/);
});

test("auth, rate-limit and 5xx failures are typed and keep the key prefix", async () => {
  // A local stub lets us pin the mapping without depending on how the real
  // server happens to produce each status.
  const statuses = [401, 429, 503];
  const stub = createServer((request, response) => {
    const status = statuses.shift() ?? 500;
    response.writeHead(status, { "Content-Type": "application/json" });
    response.end(JSON.stringify({ error: { code: "stub", message: "stub" } }));
  });
  await new Promise((resolve) => stub.listen(0, "127.0.0.1", resolve));
  const stubUrl = `http://127.0.0.1:${stub.address().port}`;
  const secret = "sk_live_abcdefghijkl";
  const fake = makeFakeContext();
  apply(fake.ctx, {
    baseUrl: stubUrl,
    characterId: "char_e2e",
    apiKey: secret,
    promptBudgetTokens: 100,
  });

  try {
    for (const [status, code] of [
      [401, "auth_failed"],
      [429, "rate_limited"],
      [503, "upstream_error"],
    ]) {
      await assert.rejects(
        tool(fake.state, "relic_search").execute(
          { query: "tea" },
          { sessionId: SESSION, turn: 3 },
        ),
        (error) => {
          assert.ok(error instanceof LaresToolError);
          assert.equal(error.code, code);
          assert.equal(error.status, status);
          assert.match(error.message, /sk_live_…/);
          assert.ok(
            !error.message.includes(secret),
            `error leaked the key: ${error.message}`,
          );
          return true;
        },
      );
    }
  } finally {
    await new Promise((resolve) => stub.close(resolve));
  }
});

test("a missing key fails before any network call", async () => {
  const before = calls.length;
  const fake = makeFakeContext();
  apply(fake.ctx, {
    baseUrl,
    characterId: character.id,
    apiKey: "",
  });
  await assert.rejects(
    tool(fake.state, "relic_search").execute(
      { query: "tea" },
      { sessionId: SESSION, turn: 1 },
    ),
    (error) => {
      assert.ok(error instanceof LaresToolError);
      assert.equal(error.code, "missing_api_key");
      assert.doesNotMatch(error.message, /Bearer/);
      return true;
    },
  );
  assert.equal(calls.length, before, "no request may go out without a key");
});

test("writes the transcript as a committed test artifact", async () => {
  transcript.base_url = baseUrl.replace(/:\d+$/, ":<port>");
  transcript.token = "<scoped key>";
  await mkdir(ARTIFACT_DIR, { recursive: true });
  await writeFile(
    path.join(ARTIFACT_DIR, "e2e-transcript.json"),
    `${JSON.stringify(transcript, null, 2)}\n`,
  );
});
