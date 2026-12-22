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
  let deleted = false;
  let text = "Mint tea";
  const writes = [];
  const assetRoot = path.resolve(__dirname, "../lares/web");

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
      return list([{
        id: "mem_1", kind: "preference", source_turn: 1, importance: 0.8,
        status: deleted ? "tombstoned" : "active",
        text: deleted ? null : text, meta: deleted ? { undo_token: "fixture" } : {},
      }]);
    }
    if (key === "/v1/conversations/conv_1/messages") {
      return list([{
        role: "assistant", id: "msg_1", text: "Tea?", turn: 1, created_at: lar.created_at,
        receipt: { candidates: [{ memory_id: "mem_1", text: deleted ? null : text, erased: deleted }] },
      }]);
    }
    if (key === "/v1/memories/mem_1" || key === "/v1/memories/undo") {
      writes.push(request.method());
      deleted = request.method() === "DELETE";
      if (request.method() === "PATCH") text = request.postDataJSON().text;
      return json({});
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
  await page.click(".citation-action:not(.danger)");
  await page.fill(".citation-edit input", "Rose tea");
  await page.press(".citation-edit input", "Enter");
  await page.waitForSelector('.relic-text:text-is("Rose tea")');
  await page.waitForSelector('.citation:has-text("Rose tea")');
  await page.click(".citation-action.danger");
  await page.click(".citation-confirm .danger");
  await checkForgotten();
  await page.waitForSelector(".citation.erased");
  assert.deepEqual(writes, ["DELETE", "POST", "PATCH", "DELETE"]);
  assert.deepEqual(errors, []);
});
