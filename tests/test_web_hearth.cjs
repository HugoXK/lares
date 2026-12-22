// Run with node --test tests/test_web_hearth.cjs and Playwright Chromium.
// All traffic stays in the fixture, including the static assets.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

test("hearth tracks delayed memories, inspector undo and citation changes", async (t) => {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL });
  t.after(() => browser.close());
  const page = await browser.newPage({ locale: "en-US" });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const lar = { id: "lar_1", name: "Fern", created_at: 1700000000, canon_count: 0 };
  const conversation = { id: "conv_1", branch_id: "main", turn: 1, created_at: lar.created_at };
  let started = false;
  let nextMemory = 2;
  let lastDeleted = null;
  const memories = new Map([[
    "mem_1",
    {
      id: "mem_1", kind: "preference", source_turn: 1, importance: 0.8,
      status: "active", text: "Mint tea", meta: {},
    },
  ]]);
  const writes = [];
  const assetRoot = path.resolve(__dirname, "../lares/web");
  // The service supersedes the cited row and returns a successor's id in
  // ``corrected_to``; the receipt never edits the old id's body in place.
  const receiptFor = () => {
    const cited = memories.get("mem_1");
    const superseded = cited.status === "superseded";
    return {
      candidates: [{
        memory_id: "mem_1",
        text: cited.status === "active" ? cited.text : null,
        erased: !superseded && cited.text === null,
        corrected_to: superseded ? cited.meta.superseded_by : null,
      }],
    };
  };

  await page.route("**/*", async route => {
    const request = route.request();
    const url = new URL(request.url());
    const key = url.pathname;
    if (key === "/" || key.startsWith("/assets/")) {
      return route.fulfill({ path: path.join(assetRoot, key === "/" ? "index.html" : path.basename(key)) });
    }
    const json = data => route.fulfill({ json: data });
    const list = items => json({ items });
    if (key === "/auth/me") return json({ github: false });
    if (key === "/v1/characters") return list([lar]);
    if (key === "/v1/characters/lar_1") return json(lar);
    if (key === "/v1/conversations") return list(started ? [conversation] : []);
    if (key === "/v1/relationships/lar_1") return json({ affinity: 0.42 });
    if (key === "/v1/characters/lar_1/memories") {
      // Force relationship rendering first without depending on a timer.
      if (!started && writes.length === 0) {
        await page.waitForFunction(() => document.querySelector("#affinity-line").textContent.includes("42%"));
      }
      return list([...memories.values()]);
    }
    if (key === "/v1/conversations/conv_1/messages") {
      return list([{
        role: "assistant", id: "msg_1", text: "Tea?", turn: 1, created_at: lar.created_at,
        receipt: receiptFor(),
      }]);
    }
    if (key === "/v1/memories/undo" && request.method() === "POST") {
      writes.push("POST");
      if (lastDeleted) {
        const memory = memories.get(lastDeleted.id);
        memory.status = "active";
        memory.text = lastDeleted.text;
        memory.meta = {};
        lastDeleted = null;
      }
      return json({});
    }
    if (key.startsWith("/v1/memories/")) {
      const id = decodeURIComponent(key.slice("/v1/memories/".length));
      const memory = memories.get(id);
      if (!memory) return route.fulfill({ status: 404, json: { error: { code: "not_found" } } });
      if (request.method() === "DELETE") {
        writes.push("DELETE");
        lastDeleted = { id, text: memory.text };
        memory.status = "tombstoned";
        memory.text = null;
        memory.meta = { undo_token: "fixture-" + id };
        return json({});
      }
      if (request.method() === "PATCH") {
        writes.push("PATCH");
        if (memory.status !== "active") {
          return route.fulfill({ status: 409, json: { error: { code: "conflict" } } });
        }
        const successor = {
          id: `mem_${nextMemory++}`,
          kind: memory.kind,
          source_turn: memory.source_turn,
          importance: memory.importance,
          status: "active",
          text: request.postDataJSON().text,
          meta: { corrected_from: memory.id },
        };
        memory.status = "superseded";
        memory.meta = { ...memory.meta, superseded_by: successor.id };
        memories.set(successor.id, successor);
        return json({ memory: successor, superseded: memory });
      }
    }
    errors.push(key);
    return route.abort();
  });

  await page.goto("https://lares.test/");
  await page.waitForSelector("#resume");
  assert.match(await page.textContent("#return-summary"), /1 shared memory/);
  await page.click("#resume");
  const checkForgotten = async () => {
    await page.waitForSelector(".relic-undo button");
    assert.doesNotMatch(await page.textContent("#room-history"), /shared memor/);
    assert.equal(await page.locator(".relic-text").count(), 0);
  };
  await page.click(".relic-actions .danger");
  await page.click(".relic-confirm .danger");
  await checkForgotten();
  await page.click(".relic-undo button");
  await page.waitForSelector(".relic-text");
  assert.match(await page.textContent("#room-history"), /1 shared memory/);

  started = true;
  await page.reload();
  await page.click(".citation-action.danger");
  await page.click(".citation-confirm .danger");
  await checkForgotten();
  await page.waitForSelector(".citation.erased");
  await page.click(".relic-undo button");
  await page.waitForSelector('.citation:has-text("Mint tea")');
  assert.match(await page.textContent("#room-history"), /1 shared memory/);

  await page.click(".citation-action:not(.danger)");
  await page.fill(".citation-edit input", "Rose tea");
  await page.press(".citation-edit input", "Enter");
  await page.waitForSelector('.relic[data-memory-id="mem_2"] .relic-text:text-is("Rose tea")');
  await page.waitForSelector(".citation.corrected");
  assert.equal(await page.locator('.relic[data-memory-id="mem_1"]').count(), 0,
    "the superseded row is hidden");
  assert.equal(await page.locator('.citation:has-text("Rose tea")').count(), 0,
    "the old citation points at its successor instead of a same-id body edit");
  assert.match(await page.textContent("#room-history"), /1 shared memory/);
  await page.click(".citation.corrected");
  await page.waitForFunction(() => document.activeElement?.dataset?.memoryId === "mem_2");

  // A second correction leaves the first citation pointing at its immediate
  // successor; focusRelic has to follow the superseded chain to mem_3.
  await page.click('.relic[data-memory-id="mem_2"] .relic-actions button:text-is("correct")');
  await page.fill('.relic[data-memory-id="mem_2"] .relic-edit input', "Oolong tea");
  await page.press('.relic[data-memory-id="mem_2"] .relic-edit input', "Enter");
  await page.waitForSelector('.relic[data-memory-id="mem_3"] .relic-text:text-is("Oolong tea")');
  await page.click(".citation.corrected");
  await page.waitForFunction(() => document.activeElement?.dataset?.memoryId === "mem_3");

  assert.deepEqual(writes, ["DELETE", "POST", "DELETE", "POST", "PATCH", "PATCH"]);
  assert.deepEqual(errors, []);
});
