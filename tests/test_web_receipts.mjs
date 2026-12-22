/*
  The console is served as plain ES modules with no build step, so this is the
  one place its receipt hydration runs for real instead of being grepped.
  Run: node --test tests/test_web_receipts.mjs   (also `make web-test`, and CI's
  `make ci`).

  #630: a hydrated receipt and a live turn both lived in state.turns and could
  not be told apart, so a conversation re-entered after a memory was forgotten
  kept rendering the forgotten body. The record now carries its provenance:
  "live" always wins, "receipt" is refreshed on every load.
*/
import test from "node:test";
import assert from "node:assert/strict";

/* ------------------------------------------------ the smallest console DOM */

class FakeNode {
  constructor(tag = "div") {
    this.tagName = String(tag).toUpperCase();
    this.nodeType = 1;
    this.children = [];
    this.attributes = new Map();
    this.dataset = {};
    this.style = {};
    this.className = "";
    this.textContent = "";
    this.value = "";
    this.hidden = false;
    this.disabled = false;
    this.checked = false;
    this.readOnly = false;
    this.scrollHeight = 0;
    this.scrollTop = 0;
    this.clientHeight = 0;
    this.isConnected = true;
    this.handlers = new Map();
    this.classList = {
      add: () => {},
      remove: () => {},
      toggle: () => {},
      contains: () => false,
    };
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
    if (name === "class") this.className = String(value);
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  removeAttribute(name) {
    this.attributes.delete(name);
  }

  append(...nodes) {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes) {
    this.children = nodes;
  }

  addEventListener(type, handler) {
    const list = this.handlers.get(type) || [];
    list.push(handler);
    this.handlers.set(type, list);
  }

  querySelector() {
    return new FakeNode();
  }

  querySelectorAll() {
    return [];
  }

  scrollIntoView() {}

  focus() {}

  remove() {}

  get firstElementChild() {
    return this.children.find((child) => child.nodeType === 1) || null;
  }
}

function fakeStore() {
  const values = new Map();
  return {
    getItem: (key) => (values.has(key) ? values.get(key) : null),
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: (key) => values.delete(key),
  };
}

/* The home/lifecycle tests below inspect the same elements the console renders
   into, so a selector resolves to one stable stub node for the whole run. */
const nodesBySelector = new Map();
function fakeNodeFor(selector) {
  if (!nodesBySelector.has(selector)) nodesBySelector.set(selector, new FakeNode("div"));
  return nodesBySelector.get(selector);
}

globalThis.document = {
  documentElement: new FakeNode("html"),
  body: new FakeNode("body"),
  hidden: false,
  title: "",
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({ nodeType: 3, textContent: String(text) }),
  querySelector: (selector) => fakeNodeFor(selector),
  querySelectorAll: () => [],
  getElementById: (id) => fakeNodeFor("#" + id),
  addEventListener: () => {},
};
globalThis.window = {
  innerHeight: 900,
  scrollY: 0,
  addEventListener: () => {},
  scrollTo: () => {},
};
globalThis.location = { hash: "", pathname: "/" };
globalThis.history = { replaceState: () => {} };
globalThis.localStorage = fakeStore();
globalThis.sessionStorage = fakeStore();
globalThis.fetch = () =>
  Promise.reject(new Error("offline fixture: the console must load without a service"));
try {
  globalThis.navigator = { language: "en" };
} catch {
  Object.defineProperty(globalThis, "navigator", { value: { language: "en" }, configurable: true });
}

/* Load the console the way the browser does. boot() finds no service and
   settles into its empty shelf, which is exactly what the stub is for. */
const {
  applyReceipt, citationIsActionable, formatTrace, groundingBlock,
  receiptActionOutcome, receiptActionUrl, receiptRecord, resolveRelicTarget, tracePath,
  __testState: state,
  __testSelectCharacter: selectCharacter,
  __testReturnHome: returnHome,
  __testLoadMemories: loadMemories,
  __testDeleteMemory: deleteMemory,
  __testUndoMemory: undoMemory,
  __testForgetCitation: forgetCitation,
  __testHydrateReceipts: hydrateReceipts,
  __testRefreshReceipts: refreshReceipts,
  __testRememberTurn: rememberTurn,
  __testRefreshConversation: refreshConversation,
  __testSelectConversation: selectConversation,
  __testSubmitCitationCorrection: submitCitationCorrection,
} = await import("../lares/web/app.js");

/* ------------------------------------------------------ home refresh fixture */

function jsonResponse(status, payload) {
  return {
    status,
    ok: status >= 200 && status < 300,
    async text() {
      return payload === null || payload === undefined ? "" : JSON.stringify(payload);
    },
    async json() {
      return payload;
    },
  };
}

function mockApi(handler) {
  globalThis.fetch = async (path, options = {}) => {
    const result = await handler(String(path), options);
    return jsonResponse(result?.status ?? 200, result?.body ?? null);
  };
}

function resetConsole(character = null) {
  Object.assign(state, {
    selection: 0,
    characters: [],
    characterId: character?.id ?? null,
    character,
    conversations: [],
    conversationId: null,
    conversation: null,
    branch: "main",
    messages: [],
    memories: [],
    relationship: null,
    memoryGeneration: 0,
    receiptGeneration: 0,
    conversationGeneration: 0,
    sendSeq: 0,
    streamBusy: false,
    turns: new Map(),
    relicBusy: false,
    receiptBusy: false,
  });
  for (const selector of ["#room-history", "#return-summary", "#relic-count", "#memory-search"]) {
    const node = fakeNodeFor(selector);
    node.textContent = "";
    node.value = "";
  }
  fakeNodeFor("#returning").hidden = false;
}

function activeMemory(id, text = "Tea by the hearth") {
  return {
    id, text, status: "active", kind: "preference", importance: 0.5,
    source_turn: 1, meta: {},
  };
}

function tombstonedMemory(id) {
  return {
    id, text: "", status: "tombstoned", kind: "preference", importance: 0.5,
    source_turn: 1, meta: { undo_token: "undo-" + id, deleted_at: "2026-01-01T00:00:00Z" },
  };
}

/* ------------------------------------------------------------------ tests */

test("a live turn keeps its record when the stored receipt is hydrated", () => {
  const turns = new Map();
  const key = "conv_1:3";
  const live = {
    source: "live",
    used: 2,
    written: 1,
    critic: { score: 0.82 },
    citations: [{ memory_id: "mem_live", text: "Miso by the hearth", erased: false }],
    grounding: { status: "grounded", claims: 2, supported: 2 },
  };
  turns.set(key, live);

  const changed = applyReceipt(turns, key, {
    candidates: [{ memory_id: "mem_stale", text: "a replaced relic" }],
  });

  assert.equal(changed, false);
  assert.equal(turns.get(key), live, "the live record is the same object");
  assert.equal(turns.get(key).source, "live");
  assert.deepEqual(turns.get(key).citations.map((item) => item.text), ["Miso by the hearth"]);
  assert.equal(turns.get(key).grounding.status, "grounded");
});

test("a receipt record is refreshed on the next load of its conversation", () => {
  const turns = new Map();
  const key = "conv_1:4";

  applyReceipt(turns, key, {
    candidates: [
      { memory_id: "mem_1", text: "the lighthouse keeper" },
      { memory_id: "mem_2", text: "Miso" },
    ],
  });
  assert.equal(turns.get(key).source, "receipt");
  assert.equal(turns.get(key).used, 2);

  // The keeper forgot one of the two; the stored receipt now resolves that
  // candidate to the erased marker. The old body must not survive the reload.
  applyReceipt(turns, key, {
    candidates: [
      { memory_id: "mem_1", text: "", erased: true },
      { memory_id: "mem_2", text: "Miso" },
    ],
  });

  const record = turns.get(key);
  assert.equal(record.source, "receipt");
  assert.equal(record.used, 2);
  assert.equal(record.citations[0].erased, true);
  assert.equal(record.citations[1].text, "Miso");
});

test("a receipt with nothing left to show drops the stale record", () => {
  const turns = new Map();
  const key = "conv_1:5";
  applyReceipt(turns, key, { candidates: [{ memory_id: "mem_1", text: "here for now" }] });

  const changed = applyReceipt(turns, key, { candidates: [] });

  assert.equal(changed, true);
  assert.equal(turns.has(key), false, "no record is better than a forgotten body");
});

test("an erased candidate renders as the non-actionable chip", () => {
  const record = receiptRecord({
    candidates: [{ memory_id: "mem_gone", text: "", erased: true }],
  });
  const [chip, ...rest] = groundingBlock(record).children;

  assert.equal(rest.length, 0);
  assert.equal(chip.tagName, "SPAN");
  assert.match(chip.className, /citation/);
  assert.match(chip.className, /erased/);
  assert.equal(chip.handlers.has("click"), false, "the erased chip opens nothing");
  assert.equal(citationIsActionable({ memory_id: "mem_gone", text: "", erased: true }), false);
});

test("a live candidate stays a button that opens its relic", () => {
  /* #626 P18b-3: the chip no longer stands alone -- it carries the two actions
     that correct it -- so the row is [chip, edit, forget] and the chip itself
     is still the thing that opens the relic. */
  const record = receiptRecord({
    candidates: [{ memory_id: "mem_live", text: "Miso by the hearth", score: 0.64 }],
  });
  const [row, ...rest] = groundingBlock(record).children;

  assert.equal(rest.length, 0);
  assert.equal(row.tagName, "SPAN");
  assert.match(row.className, /citation-row/);
  const [button, edit, forget] = row.children;
  assert.equal(button.tagName, "BUTTON");
  assert.match(button.className, /citation/);
  assert.equal(citationIsActionable({ memory_id: "mem_live", text: "Miso by the hearth" }), true);
  assert.equal(typeof button.handlers.get("click")?.[0], "function");
  /* ``el`` appends text nodes rather than setting textContent, so a label is
     the button's single text child. This stub has no dictionary loaded, which
     is why it reads the key -- the strings themselves are asserted below. */
  assert.equal(edit.children.map((child) => child.textContent).join(""), "citation.edit");
  assert.equal(forget.children.map((child) => child.textContent).join(""), "citation.forget");
  assert.equal(typeof forget.handlers.get("click")?.[0], "function");
});

test("the edit control opens an editor instead of opening the relic", () => {
  /* #626 review F1: the second control shipped as a copy of the chip's own
     handler, so a button labelled "edit" only navigated. The click path is
     asserted here, because the label without the act is exactly what was
     wrong. */
  const record = receiptRecord({
    candidates: [{ memory_id: "mem_live", text: "Miso by the hearth" }],
  });
  const [row] = groundingBlock(record).children;
  const [chip, edit] = row.children;
  assert.notEqual(
    edit.handlers.get("click")[0],
    chip.handlers.get("click")[0],
    "edit must not be the chip's handler under a second label",
  );

  edit.handlers.get("click")[0]();
  const editor = row.children[3];
  assert.match(editor.className, /citation-edit/);
  const [input, save] = editor.children;
  assert.equal(input.tagName, "INPUT");
  assert.equal(input.value, "Miso by the hearth", "the editor starts from the cited text");
  assert.equal(save.children.map((child) => child.textContent).join(""), "citation.save");
  assert.equal(typeof save.handlers.get("click")?.[0], "function");

  const opened = row.children.length;
  edit.handlers.get("click")[0]();
  assert.equal(row.children.length, opened, "a second click does not stack a second editor");
});

test("the receipt actions write to the relic the chip names", () => {
  assert.equal(receiptActionUrl("mem_live"), "/v1/memories/mem_live");
  assert.equal(receiptActionUrl("mem/with space"), "/v1/memories/mem%2Fwith%20space");
});

test("a missing memory id cannot become a collection write", () => {
  /* #626 F2: `String(memoryId || "")` turned a lost id into `/v1/memories/`,
     the collection URL, so a PATCH or DELETE would aim at the collection
     instead of one relic. The helper now refuses instead of encoding it. */
  for (const missing of ["", "   ", null, undefined]) {
    assert.throws(() => receiptActionUrl(missing), /memory id/, String(missing));
  }
});

test("a write never lets the chip claim an outcome the service did not give", () => {
  /* The dishonest version of this slice paints the chip erased the moment the
     click returns. ``refetch`` is the only success outcome, because a 2xx says
     the relic is gone *or* replaced and only the next receipt knows which. */
  assert.equal(receiptActionOutcome(204), "refetch");
  assert.equal(receiptActionOutcome(200), "refetch");
  assert.equal(receiptActionOutcome(404), "terminal");
  assert.equal(receiptActionOutcome(409), "terminal");
  assert.equal(receiptActionOutcome(500), "error");
  assert.equal(receiptActionOutcome(undefined), "error");
});

test("a corrected relic keeps a link to its successor instead of reading as erased", () => {
  /* #626 P18b-3: ``correct_memory`` supersedes the cited row rather than
     deleting it, so the chip has to say "corrected" and open the body that
     replaced it. Mislabelling a correction as an erasure is the same lie as
     resurrecting a forgotten body, only in the other direction. */
  const record = receiptRecord({
    candidates: [{ memory_id: "mem_old", text: null, corrected_to: "mem_new" }],
  });
  const [citation] = record.citations;
  assert.equal(citation.corrected_to, "mem_new");
  assert.equal(citation.erased, false);
  // No body came back, so the chip is not a citation of its own text...
  assert.equal(citationIsActionable(citation), false);
  // ...but it still knows where the correction went.
  assert.equal(record.citations[0].corrected_to, "mem_new");
});

test("the trace panel renders the digest and spans, never the prompt preview", () => {
  /* #626 P18b-4: the route returns prompt_preview. A panel that prints the
     whole payload would put prompt text on screen under the label "provenance",
     which is the one thing a trace is supposed to avoid. */
  const text = formatTrace({
    status: "ok",
    trace_id: "t1",
    prompt_hash: "abc123",
    prompt_preview: "I prefer jasmine tea",
    spans: [{ name: "memory.retrieve", status: "ok", duration_ms: 1.25 }],
  });
  assert.match(text, /prompt: abc123/);
  assert.match(text, /memory\.retrieve/);
  assert.match(text, /1\.3ms|1\.2ms/);
  assert.ok(!text.includes("jasmine tea"));
});

test("a turn id keeps its colon encoded in the trace path", () => {
  assert.equal(tracePath("conv_1:2"), "/v1/turns/conv_1%3A2/trace");
});

test("a receipt record carries the trace id it was handed", () => {
  const record = receiptRecord({
    turn_id: "conv_1:2", trace_id: "t1",
    candidates: [{ memory_id: "mem_1", text: "x" }],
  });
  assert.equal(record.trace_id, "t1");
  assert.equal(record.turn_id, "conv_1:2");
});

test("a room with no conversation shows its memory count even when relationship arrives first", async () => {
  /* #889: the two loads run in parallel; the relationship used to render the
     hearth before the memories landed and nothing re-rendered it afterwards. */
  resetConsole();
  let releaseMemories;
  const memories = new Promise((resolve) => { releaseMemories = resolve; });
  mockApi(async (path) => {
    if (path === "/v1/characters/lar_1") {
      return { status: 200, body: { id: "lar_1", name: "Miso", greeting: "Tea is ready." } };
    }
    if (path.startsWith("/v1/conversations?")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path.startsWith("/v1/relationships/")) {
      return { status: 200, body: { affinity: 0.5, interactions: 1 } };
    }
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return memories;
    }
    throw new Error(`unexpected request ${path}`);
  });

  const opening = selectCharacter("lar_1", { silent: true });
  for (let i = 0; i < 100 && !state.relationship; i += 1) await Promise.resolve();
  assert.ok(state.relationship, "relationship should settle first");
  assert.equal(fakeNodeFor("#room-history").textContent, "");

  releaseMemories({ status: 200, body: { items: [activeMemory("mem_1")], next_cursor: null } });
  await opening;
  assert.equal(fakeNodeFor("#room-history").textContent, "home.one");

  returnHome();
  assert.equal(fakeNodeFor("#return-summary").textContent, "home.one");
});

test("deleting and undoing a memory refreshes the hearth and home summary", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  state.characterId = "lar_1";
  let current = [activeMemory("mem_a"), activeMemory("mem_b")];
  mockApi(async (path, options) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: current, next_cursor: null } };
    }
    if (path === "/v1/memories/mem_a" && options.method === "DELETE") {
      current = [tombstonedMemory("mem_a"), activeMemory("mem_b")];
      return { status: 204, body: null };
    }
    if (path === "/v1/memories/undo" && options.method === "POST") {
      current = [activeMemory("mem_a"), activeMemory("mem_b")];
      return { status: 200, body: {} };
    }
    throw new Error(`unexpected request ${options.method || "GET"} ${path}`);
  });

  await loadMemories("main");
  assert.equal(fakeNodeFor("#room-history").textContent, "home.count");
  assert.equal(fakeNodeFor("#return-summary").textContent, "home.count");

  await deleteMemory(current[0], null);
  assert.equal(fakeNodeFor("#room-history").textContent, "home.one");
  assert.equal(fakeNodeFor("#return-summary").textContent, "home.one");

  await undoMemory(tombstonedMemory("mem_a"));
  assert.equal(fakeNodeFor("#room-history").textContent, "home.count");
  assert.equal(fakeNodeFor("#return-summary").textContent, "home.count");
});

test("forgetting a cited memory reloads the memories behind the home count", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  let current = [activeMemory("mem_1"), activeMemory("mem_2")];
  mockApi(async (path, options) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: current, next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages?")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path === "/v1/memories/mem_1" && options.method === "DELETE") {
      current = [tombstonedMemory("mem_1"), activeMemory("mem_2")];
      return { status: 204, body: null };
    }
    throw new Error(`unexpected request ${options.method || "GET"} ${path}`);
  });

  await loadMemories("main");
  assert.equal(fakeNodeFor("#room-history").textContent, "home.count");

  await forgetCitation({ memory_id: "mem_1" }, null, null);
  assert.equal(state.memories.find((item) => item.id === "mem_1")?.status, "tombstoned");
  assert.equal(fakeNodeFor("#room-history").textContent, "home.one");
  assert.equal(fakeNodeFor("#return-summary").textContent, "home.one");
});

test("a delayed memory refresh cannot overwrite a newer refresh", async () => {
  /* Two refreshes in the same branch/selection used to race: the delayed
     first response resolved last and replaced the newer memories. */
  resetConsole({ id: "lar_1", name: "Miso" });
  state.characterId = "lar_1";
  let calls = 0;
  let releaseFirst;
  const first = new Promise((resolve) => { releaseFirst = resolve; });
  mockApi(async (path) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      calls += 1;
      if (calls === 1) return first;
      return { status: 200, body: { items: [activeMemory("mem_new", "Rose tea")], next_cursor: null } };
    }
    throw new Error(`unexpected request ${path}`);
  });

  const older = loadMemories("main");
  const newer = loadMemories("main");
  await newer;
  assert.deepEqual(state.memories.map((memory) => memory.id), ["mem_new"]);

  releaseFirst({
    status: 200,
    body: { items: [activeMemory("mem_stale", "Mint tea")], next_cursor: null },
  });
  await older;
  assert.deepEqual(
    state.memories.map((memory) => memory.id),
    ["mem_new"],
    "the delayed first response must be ignored",
  );
});

test("a delayed refreshConversation cannot overwrite newer memories", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  let memoryCalls = 0;
  let releaseFirst;
  const first = new Promise((resolve) => { releaseFirst = resolve; });
  mockApi(async (path) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      memoryCalls += 1;
      if (memoryCalls === 1) return first;
      return {
        status: 200,
        body: {
          items: [
            { id: "mem_1", status: "superseded", meta: { superseded_by: "mem_2" } },
            activeMemory("mem_2", "Rose tea"),
          ],
          next_cursor: null,
        },
      };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path === "/v1/conversations/conv_1") {
      return { status: 200, body: { id: "conv_1", branch_id: "main" } };
    }
    if (path.startsWith("/v1/relationships/lar_1")) {
      return { status: 200, body: { affinity: 0.5, interactions: 1 } };
    }
    throw new Error(`unexpected request ${path}`);
  });

  const refreshing = refreshConversation();
  for (let i = 0; i < 100 && memoryCalls === 0; i += 1) await Promise.resolve();
  await loadMemories("main");
  assert.deepEqual(
    state.memories.map((memory) => [memory.id, memory.status]),
    [["mem_1", "superseded"], ["mem_2", "active"]],
  );

  releaseFirst({
    status: 200,
    body: { items: [activeMemory("mem_1", "Mint tea")], next_cursor: null },
  });
  await refreshing;
  assert.deepEqual(
    state.memories.map((memory) => [memory.id, memory.status]),
    [["mem_1", "superseded"], ["mem_2", "active"]],
    "the delayed conversation refresh must not restore the pre-correction relic",
  );
});

test("a stream turn keeps an in-flight citation correction read-back", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  const key = "conv_1:1";
  state.turns.set(key, {
    source: "live",
    used: 1,
    written: 0,
    critic: null,
    citations: [{ memory_id: "mem_1", text: "Mint tea", erased: false }],
    grounding: { status: "grounded", claims: 1, supported: 1 },
  });
  const corrected = [
    { id: "mem_1", status: "superseded", meta: { superseded_by: "mem_2" } },
    activeMemory("mem_2", "Rose tea"),
  ];
  const freshMessages = [
    {
      role: "assistant", id: "msg_1", turn: 1, text: "Tea?", created_at: "2026-01-01T00:00:00Z",
      receipt: { candidates: [{ memory_id: "mem_1", text: null, corrected_to: "mem_2" }] },
    },
    {
      role: "assistant", id: "msg_2", turn: 2, text: "More tea?", created_at: "2026-01-01T00:01:00Z",
      receipt: { candidates: [{ memory_id: "mem_2", text: "Rose tea" }] },
    },
  ];
  let messagesCalls = 0;
  let releaseFirst;
  const first = new Promise((resolve) => { releaseFirst = resolve; });
  mockApi(async (path, options) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: corrected, next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages")) {
      messagesCalls += 1;
      if (messagesCalls === 1) return first;
      return { status: 200, body: { items: freshMessages, next_cursor: null } };
    }
    if (path === "/v1/conversations/conv_1") {
      return { status: 200, body: { id: "conv_1", branch_id: "main" } };
    }
    if (path.startsWith("/v1/relationships/lar_1")) {
      return { status: 200, body: { affinity: 0.5, interactions: 1 } };
    }
    if (path === "/v1/memories/mem_1" && options.method === "PATCH") {
      return { status: 200, body: {} };
    }
    throw new Error(`unexpected request ${options.method || "GET"} ${path}`);
  });

  const pending = submitCitationCorrection(
    { memory_id: "mem_1" },
    { value: "Rose tea", focus: () => {} },
    { disabled: false, isConnected: true },
  );
  for (let i = 0; i < 100 && messagesCalls === 0; i += 1) await Promise.resolve();
  assert.equal(messagesCalls, 1, "the correction receipt read-back should be in flight");

  rememberTurn("conv_1", {
    turn: 2,
    memories_used: ["mem_2"],
    citations: [{ memory_id: "mem_2", text: "Rose tea", erased: false }],
    grounding: { status: "grounded", claims: 1, supported: 1 },
  });
  await refreshConversation();

  assert.equal(state.turns.get(key).citations[0].corrected_to, "mem_2");
  assert.equal(state.turns.get("conv_1:2").source, "live");
  assert.equal(state.messages.length, 2);
  assert.equal(state.messages[0].receipt.candidates[0].corrected_to, "mem_2");

  releaseFirst({
    status: 200,
    body: {
      items: [{
        role: "assistant", id: "msg_1", turn: 1, text: "Tea?", created_at: "2026-01-01T00:00:00Z",
        receipt: { candidates: [{ memory_id: "mem_1", text: "Mint tea" }] },
      }],
      next_cursor: null,
    },
  });
  await pending;
  assert.equal(
    state.turns.get(key).citations[0].corrected_to,
    "mem_2",
    "the older in-flight read-back must not revert the fresh receipt",
  );
  assert.equal(state.messages.length, 2, "the stream turn stays in the transcript");
});

test("a delayed selectConversation memory list cannot replace another branch", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  let memoryCalls = 0;
  let releaseFirst;
  const first = new Promise((resolve) => { releaseFirst = resolve; });
  mockApi(async (path) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      memoryCalls += 1;
      if (memoryCalls === 1) return first;
      return { status: 200, body: { items: [activeMemory("mem_alt", "Oolong tea")], next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path.startsWith("/v1/relationships/lar_1")) {
      return { status: 200, body: { affinity: 0.5, interactions: 1 } };
    }
    throw new Error(`unexpected request ${path}`);
  });

  const selecting = selectConversation("conv_1", { silent: true });
  for (let i = 0; i < 100 && memoryCalls === 0; i += 1) await Promise.resolve();
  state.branch = "alt";
  await loadMemories("alt");
  assert.deepEqual(state.memories.map((memory) => memory.id), ["mem_alt"]);

  releaseFirst({
    status: 200,
    body: { items: [activeMemory("mem_old", "Mint tea")], next_cursor: null },
  });
  await selecting;
  assert.deepEqual(
    state.memories.map((memory) => memory.id),
    ["mem_alt"],
    "the main-branch response must not replace the selected branch",
  );
});

test("a delayed receipt refresh cannot revert a live citation", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  const key = "conv_1:1";
  state.turns.set(key, {
    source: "live",
    used: 1,
    written: 0,
    critic: null,
    citations: [{ memory_id: "mem_old", text: "Mint tea", erased: false }],
    grounding: { status: "grounded", claims: 1, supported: 1 },
  });
  let messageCalls = 0;
  let releaseFirst;
  const first = new Promise((resolve) => { releaseFirst = resolve; });
  mockApi(async (path) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: [activeMemory("mem_new", "Rose tea")], next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages?")) {
      messageCalls += 1;
      if (messageCalls === 1) return first;
      return {
        status: 200,
        body: {
          items: [{
            role: "assistant", turn: 1,
            receipt: {
              candidates: [{
                memory_id: "mem_old", text: null, erased: false, corrected_to: "mem_new",
              }],
            },
          }],
          next_cursor: null,
        },
      };
    }
    throw new Error(`unexpected request ${path}`);
  });

  const older = refreshReceipts();
  const newer = refreshReceipts();
  await newer;
  assert.equal(state.turns.get(key).citations[0].corrected_to, "mem_new");

  releaseFirst({
    status: 200,
    body: {
      items: [{
        role: "assistant", turn: 1,
        receipt: { candidates: [{ memory_id: "mem_old", text: "Mint tea" }] },
      }],
      next_cursor: null,
    },
  });
  await older;
  const citation = state.turns.get(key).citations[0];
  assert.equal(citation.corrected_to, "mem_new", "the stale receipt must be ignored");
  assert.equal(state.turns.get(key).source, "live");
  assert.equal(state.turns.get(key).grounding.status, "grounded");
});

test("forgetCitation keeps receiptBusy until the read-back resolves", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  let releaseMessages;
  const delayed = new Promise((resolve) => { releaseMessages = resolve; });
  let messagesCalls = 0;
  mockApi(async (path, options) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages?")) {
      messagesCalls += 1;
      if (messagesCalls === 1) return delayed;
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path === "/v1/memories/mem_1" && options.method === "DELETE") {
      return { status: 204, body: null };
    }
    throw new Error(`unexpected request ${options.method || "GET"} ${path}`);
  });

  const pending = forgetCitation({ memory_id: "mem_1" }, null, null);
  for (let i = 0; i < 100 && messagesCalls === 0; i += 1) await Promise.resolve();
  assert.equal(messagesCalls, 1, "the receipt read-back should be in flight");
  assert.equal(state.receiptBusy, true, "busy must stay held through the read-back");

  releaseMessages({ status: 200, body: { items: [], next_cursor: null } });
  await pending;
  assert.equal(state.receiptBusy, false);
});

test("submitCitationCorrection keeps receiptBusy until the read-back resolves", async () => {
  resetConsole({ id: "lar_1", name: "Miso" });
  Object.assign(state, {
    characterId: "lar_1",
    branch: "main",
    conversationId: "conv_1",
    conversation: { id: "conv_1", branch_id: "main" },
    conversations: [{ id: "conv_1", branch_id: "main" }],
  });
  let releaseMessages;
  const delayed = new Promise((resolve) => { releaseMessages = resolve; });
  let messagesCalls = 0;
  mockApi(async (path, options) => {
    if (path.startsWith("/v1/characters/lar_1/memories?")) {
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path.startsWith("/v1/conversations/conv_1/messages?")) {
      messagesCalls += 1;
      if (messagesCalls === 1) return delayed;
      return { status: 200, body: { items: [], next_cursor: null } };
    }
    if (path === "/v1/memories/mem_1" && options.method === "PATCH") {
      return { status: 200, body: {} };
    }
    throw new Error(`unexpected request ${options.method || "GET"} ${path}`);
  });
  const input = { value: "Rose tea", focus: () => {} };
  const save = { disabled: false, isConnected: true };
  const pending = submitCitationCorrection({ memory_id: "mem_1" }, input, save);
  for (let i = 0; i < 100 && messagesCalls === 0; i += 1) await Promise.resolve();
  assert.equal(messagesCalls, 1, "the receipt read-back should be in flight");
  assert.equal(state.receiptBusy, true, "busy must stay held through the read-back");
  assert.equal(save.disabled, true);

  releaseMessages({ status: 200, body: { items: [], next_cursor: null } });
  await pending;
  assert.equal(state.receiptBusy, false);
});

test("hydrateReceipts keeps a live turn and follows its corrected successor", () => {
  resetConsole();
  const key = "conv_1:1";
  state.turns.set(key, {
    source: "live",
    used: 1,
    written: 0,
    critic: { score: 0.9 },
    citations: [{ memory_id: "mem_old", text: "Mint tea", erased: false }],
    grounding: { status: "grounded", claims: 1, supported: 1 },
  });
  hydrateReceipts("conv_1", [{
    role: "assistant", turn: 1,
    receipt: {
      candidates: [{ memory_id: "mem_old", text: null, erased: false, corrected_to: "mem_new" }],
    },
  }]);
  let record = state.turns.get(key);
  assert.equal(record.source, "live");
  assert.equal(record.grounding.status, "grounded");
  assert.equal(record.citations[0].memory_id, "mem_old");
  assert.equal(record.citations[0].text, null);
  assert.equal(record.citations[0].erased, false);
  assert.equal(record.citations[0].corrected_to, "mem_new");

  hydrateReceipts("conv_1", [{
    role: "assistant", turn: 1,
    receipt: {
      candidates: [{ memory_id: "mem_old", text: null, erased: true, corrected_to: null }],
    },
  }]);
  record = state.turns.get(key);
  assert.equal(record.source, "live");
  assert.equal(record.citations[0].erased, true);
  assert.equal(record.citations[0].corrected_to, null);
});

test("a corrected citation follows the superseded chain to the visible relic", () => {
  const memories = [
    { id: "mem_1", status: "superseded", meta: { superseded_by: "mem_2" } },
    { id: "mem_2", status: "superseded", meta: { superseded_by: "mem_3" } },
    { id: "mem_3", status: "active", text: "Rose tea", meta: {} },
    { id: "mem_4", status: "tombstoned", text: "", meta: {} },
    { id: "mem_5", status: "superseded", meta: { superseded_by: "mem_4" } },
  ];
  assert.equal(resolveRelicTarget(memories, "mem_1"), "mem_3");
  assert.equal(resolveRelicTarget(memories, "mem_2"), "mem_3");
  assert.equal(resolveRelicTarget(memories, "mem_3"), "mem_3");
  assert.equal(resolveRelicTarget(memories, "mem_5"), "mem_4");
  assert.equal(resolveRelicTarget(memories, "mem_unknown"), "mem_unknown");
  assert.equal(resolveRelicTarget([
    { id: "mem_a", status: "superseded", meta: { superseded_by: "mem_b" } },
    { id: "mem_b", status: "superseded", meta: { superseded_by: "mem_a" } },
  ], "mem_a"), null, "a supersession cycle must not loop forever");
});

test("the two receipt actions exist in both languages", async () => {
  /* The chip actions are the only way to correct a relic from the receipt, and
     a missing translation would ship as a raw key on a Chinese page. */
  await import("../lares/web/locale.js");
  const dict = globalThis.LaresI18nData?.DICT || {};
  for (const key of ["citation.edit", "citation.forget", "citation.save", "citation.busy", "citation.terminal", "citation.forget.confirm", "note.citation_forgotten"]) {
    const entry = dict[key];
    assert.ok(Array.isArray(entry), `${key} is missing from the dictionary`);
    assert.equal(entry.length, 2, `${key} must carry English and Chinese`);
    for (const value of entry) assert.match(String(value || "").trim(), /\S/, `${key} has an empty side`);
  }
});
