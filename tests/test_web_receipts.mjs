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

globalThis.document = {
  documentElement: new FakeNode("html"),
  title: "",
  createElement: (tag) => new FakeNode(tag),
  createTextNode: (text) => ({ nodeType: 3, textContent: String(text) }),
  querySelector: () => new FakeNode(),
  querySelectorAll: () => [],
  getElementById: () => new FakeNode(),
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
const { applyReceipt, citationIsActionable, formatTrace, groundingBlock, receiptActionOutcome, receiptActionUrl, receiptRecord, tracePath } = await import(
  "../lares/web/app.js"
);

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
