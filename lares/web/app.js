import { applyChrome, formatDate, formatStamp, getLocale, plural, setLocale, t } from "./i18n.js";

const $ = (selector, root = document) => root.querySelector(selector);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "value") node.value = value;
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2), value);
    } else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

const clear = (node) => {
  node.replaceChildren();
  return node;
};

/* ------------------------------------------------------------------ store */

const STORE = { token: "lares.token" };

const state = {
  selection: 0,
  characters: [],
  characterId: null,
  character: null,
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
  streamAbort: null,
  streamBusy: false,
  turns: new Map(),
  relicBusy: false,
  receiptBusy: false,
};

let identity = null;
const subject = () => identity?.subject || "keeper";

function authenticateRequest(headers) {
  if (identity) headers["X-Lares-Session"] = identity.csrf;
  else {
    const token = getToken();
    if (token) headers.authorization = `Bearer ${token}`;
  }
}

function getToken() {
  return sessionStorage.getItem(STORE.token) || localStorage.getItem(STORE.token) || "";
}

function putToken(token, remember) {
  sessionStorage.setItem(STORE.token, token);
  if (remember) localStorage.setItem(STORE.token, token);
  else localStorage.removeItem(STORE.token);
}

/* ------------------------------------------------------------------ net */

class ApiError extends Error {
  constructor(message, status, payload) {
    super(message);
    this.status = status;
    this.payload = payload;
  }
}

async function api(path, options = {}) {
  const headers = { accept: "application/json" };
  authenticateRequest(headers);
  if (options.body !== undefined) headers["content-type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    cache: "no-store",
  });
  if (response.status === 401) {
    if (identity) resetWorkspace();
    else if (!access.open) accessToggle.click();
    throw new ApiError(t("err.token"), 401);
  }
  const text = await response.text();
  let payload = null;
  try {
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = text;
  }
  if (!response.ok) {
    const error = payload && typeof payload === "object" ? payload.error : null;
    throw new ApiError(
      (error && (error.message || error.code)) || t("err.request", { status: response.status }),
      response.status,
      payload,
    );
  }
  return payload;
}

const PAGE_LIMIT = 100;
const MAX_PAGES = 50;

async function apiAll(path) {
  // ``paginate`` walks the list forwards, so a caller that stops at the first
  // page sees the oldest rows and never the newest. Follow the cursor instead:
  // the ribbon and the transcript must never silently lose their tail.
  const items = [];
  const seen = new Set();
  let cursor = null;
  for (let page = 0; ; page += 1) {
    if (page >= MAX_PAGES) {
      throw new ApiError(
        `Could not page further: ${path} did not end within ${MAX_PAGES} pages.`,
        502,
      );
    }
    const params = [`limit=${PAGE_LIMIT}`];
    if (cursor) params.push(`cursor=${encodeURIComponent(cursor)}`);
    const separator = path.includes("?") ? "&" : "?";
    const payload = await api(`${path}${separator}${params.join("&")}`);
    items.push(...(payload.items || []));
    const next = payload.next_cursor;
    if (!next) return items;
    if (seen.has(next)) {
      // A stuck cursor would append the same page forever; stop and say so
      // rather than returning a truncated history as if it were complete.
      throw new ApiError(
        `Could not page further: the server repeated the cursor for ${path}.`,
        502,
      );
    }
    seen.add(next);
    cursor = next;
  }
}

/* ---------------------------------------------------------------- format */

const date = (value) => formatDate(value);
const stamp = (value) => formatStamp(value);

function pct(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${Math.round(value * 100)}%` : "—";
}

function shortId(id) {
  return String(id || "").replace(/^lar_|^conv_|^mem_|^msg_/, "").slice(0, 6);
}

/* Service values are stable tokens, not copy. The families list every token
   the service can send, so the dictionary test can prove each one has copy in
   both locales; an unknown token still stays visible instead of hiding the
   record. A screening verdict (block/support/yes) is one of these families. */
const LABEL_TOKENS = {
  status: ["active", "superseded", "tombstoned", "quarantined"],
  memory: ["fact", "event", "preference", "promise", "relationship"],
  screen: ["block", "support", "yes"],
  "hearth.kind": ["check_in", "milestone", "anniversary"],
};

function tokenLabel(family, token, fallback = "") {
  const key = `${family}.${token || fallback}`;
  const text = t(key);
  return text === key ? String(token || "") : text;
}

function statusLabel(status) {
  return tokenLabel("status", status, "active");
}

function kindLabel(kind) {
  return tokenLabel("memory", kind);
}

function screenLabel(action) {
  return tokenLabel("screen", action, "yes");
}

function errorText(payload) {
  const code = payload && typeof payload.code === "string" ? payload.code : "";
  const key = `error.${code}`;
  const text = code ? t(key) : "";
  return text && text !== key ? text : t("error.upstream");
}

const statusNode = $("#lar-note");
const roomNote = $("#room-note");
const hearthNote = $("#hearth-note");

function say(node, text, { error = false } = {}) {
  clear(node);
  node.dataset.error = error ? "true" : "false";
  if (text) node.textContent = text;
  if (node === roomNote) $("#panel-status").textContent = text || "";
}

/* ---------------------------------------------------------------- locale */

for (const button of document.querySelectorAll("[data-locale]")) {
  button.addEventListener("click", () => {
    if (button.dataset.locale === getLocale()) return;
    setLocale(button.dataset.locale);
    repaint();
  });
}

/* Everything the page derives from the language — dates, counts, the labels
   inside a rendered list — is rebuilt in place; the choice itself is stored by
   the i18n module. */
function repaint() {
  renderAccount();
  renderShelf();
  if (state.character && !$("#room-active").hidden) renderCharacter();
  renderConversationSelect();
  renderBranchSelect();
  renderMessages();
  renderMemories();
  renderHearth();
  applyTheme(currentTheme());
  say(statusNode, "");
  say(roomNote, t("note.listening"));
  say(hearthNote, "");
}

/* ------------------------------------------------------------------ theme */

const THEME_KEY = "lares.theme";
const themeToggle = $("#theme-toggle");

function currentTheme() {
  return document.documentElement.dataset.theme === "dark" ? "dark" : "light";
}

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  const dark = theme === "dark";
  themeToggle.setAttribute("aria-pressed", String(dark));
  const word = t(dark ? "theme.hearth" : "theme.day");
  $("#theme-word").textContent = word;
  themeToggle.setAttribute("aria-label", t("theme.named", { name: word }));
  $("#theme-glyph").textContent = dark ? "☾" : "☀";
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = dark ? "#14100c" : "#faf7ef";
}

themeToggle.addEventListener("click", () => {
  const next = currentTheme() === "dark" ? "light" : "dark";
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch {
    // The page keeps the choice in memory.
  }
  applyTheme(next);
});

applyTheme(currentTheme());

/* ---------------------------------------------------------- transparency */

/* #628: the disclosure is shown before the first companion reply and the
   acknowledgement is remembered in this browser. It is chrome, not a secret:
   the server still enforces the age gate regardless of this local flag. */
const noticeKey = () => identity ? `lares.aiNotice.${identity.tenant}` : "lares.aiNotice";

const aiNotice = $("#ai-notice");
const aiNoticeAck = $("#ai-notice-ack");

function aiNoticeAcknowledged() {
  try {
    return localStorage.getItem(noticeKey()) === "1";
  } catch {
    return false;
  }
}

function syncAiNotice() {
  if (aiNotice) aiNotice.hidden = aiNoticeAcknowledged();
}

if (aiNoticeAck) {
  aiNoticeAck.addEventListener("click", () => {
    try {
      localStorage.setItem(noticeKey(), "1");
    } catch {
      // The notice still closes for this page.
    }
    if (aiNotice) aiNotice.hidden = true;
  });
}

syncAiNotice();

/* ---------------------------------------------------------------- access */

const access = $("#access");
const accessToggle = $("#access-toggle");

function bindDialog(dialog, toggle, field) {
  toggle.addEventListener("click", () => {
    dialog.showModal();
    toggle.setAttribute("aria-expanded", "true");
    field.focus();
  });
  $(`#${dialog.id} .close`).addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => toggle.setAttribute("aria-expanded", "false"));
}

bindDialog(access, accessToggle, $("#token"));

$("#token-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const token = $("#token").value.trim();
  if (!token) return;
  putToken(token, $("#token-remember").checked);
  $("#token").value = "";
  access.close();
  resetWorkspace();
});

$("#token-clear").addEventListener("click", () => {
  sessionStorage.removeItem(STORE.token);
  localStorage.removeItem(STORE.token);
  resetWorkspace();
});

/* ------------------------------------------------------------------ new */

function canonLines(text) {
  return text.split("\n").map((line) => line.trim()).filter(Boolean);
}

function hasStructuredCanon() {
  const rules = state.character && state.character.persona ? state.character.persona.canon_rules : null;
  return !!rules && typeof rules === "object" && Object.keys(rules).length > 0;
}

function ruleIdForLine(line) {
  const index = line.indexOf(":");
  const kind = index < 0 ? "" : line.slice(0, index).trim();
  if (!["must_mention", "must_not_contain", "custom"].includes(kind)) return "";
  return `${kind}:${line.slice(index + 1).trim()}`;
}

function clearConflict(node) {
  clear(node);
  node.hidden = true;
}

function showCanonConflict(node, textarea, note, error) {
  const info = error && error.payload && error.payload.error;
  if (!error || error.status !== 422 || !info || info.code !== "canon_conflict") {
    clearConflict(node);
    return false;
  }
  clear(node);
  node.hidden = false;
  node.append(
    el("p", { class: "conflicts-title", dataset: { i18n: "canon.conflict.title" }, text: t("canon.conflict.title") }),
    el("p", { class: "conflicts-detail", dataset: { i18n: "canon.conflict.detail" }, text: t("canon.conflict.detail") }),
  );
  for (const rule of Array.isArray(info.rule_ids) ? info.rule_ids : []) {
    const remove = el("button", {
      type: "button", class: "quiet", dataset: { i18n: "canon.conflict.remove" },
      text: t("canon.conflict.remove"),
      onclick: () => {
        const lines = canonLines(textarea.value).filter((line) => ruleIdForLine(line) !== rule);
        textarea.value = lines.join("\n");
        clearConflict(node);
        say(note, t("canon.conflict.removed", { rule }));
        textarea.focus();
      },
    });
    node.append(el("div", { class: "conflict-row" }, el("code", { text: rule }), remove));
  }
  return true;
}

const larConflicts = $("#lar-conflicts"), larCanon = $("#lar-canon-input");
const editCanon = $("#edit-canon-input"), editConflicts = $("#edit-conflicts"), editNote = $("#edit-note");
const editThreshold = $("#edit-threshold-input");

function driftState(drift) {
  return t(drift && drift.alarm ? "drift.alarm" : "drift.clear");
}

function renderDriftStatus() {
  const drift = (state.character && state.character.drift) || {};
  const ewma = Number.isFinite(Number(drift.ewma)) ? Number(drift.ewma).toFixed(2) : "0.00";
  $("#edit-drift").textContent = t("drift.status", {
    ewma, samples: drift.samples ?? 0, baseline: drift.baseline_count ?? 0, state: driftState(drift),
  });
}

function loadCanonEditor() {
  const canon = state.character && state.character.persona ? state.character.persona.canon : [];
  const drift = (state.character && state.character.drift) || {};
  const structured = hasStructuredCanon();
  editCanon.value = structured ? "" : (canon || []).join("\n");
  editCanon.readOnly = structured;
  $("#save-canon").disabled = structured;
  say(editNote, structured ? t("edit.structured") : "");
  editThreshold.value = String(drift.threshold ?? 2);
  renderDriftStatus();
  clearConflict(editConflicts);
}

$("#edit-lar-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.characterId) return;
  if (hasStructuredCanon()) {
    say(editNote, t("edit.structured"));
    return;
  }
  const threshold = Number(editThreshold.value);
  if (!Number.isFinite(threshold) || threshold < 0.1 || threshold > 20) {
    say(editNote, t("drift.invalid"), { error: true });
    editThreshold.focus();
    return;
  }
  const button = $("#save-canon");
  button.disabled = true;
  say(editNote, t("edit.saving"));
  try {
    const characterId = state.characterId;
    const updated = await api(`/v1/characters/${encodeURIComponent(state.characterId)}`, {
      method: "PATCH", body: { canon: canonLines(editCanon.value), drift_threshold: threshold },
    });
    await loadCharacters();
    if (state.characterId !== characterId) return;
    state.character = updated;
    renderCharacter();
    loadCanonEditor();
    say(editNote, t("edit.saved")); say(roomNote, t("edit.saved"));
  } catch (error) {
    if (!showCanonConflict(editConflicts, editCanon, editNote, error)) say(editNote, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

const newLar = $("#new-lar");
const inviteToggle = $("#new-lar-toggle");
bindDialog(newLar, inviteToggle, $("#lar-name-input"));
$("#invite").addEventListener("click", () => {
  for (const input of newLar.querySelectorAll("[data-example]")) {
    if (input.value === input.dataset.example) input.value = "";
  }
  inviteToggle.click();
});

for (const button of document.querySelectorAll("[data-profile]")) {
  button.addEventListener("click", () => {
    const key = button.dataset.profile;
    const fields = { name: "name", description: "role", greeting: "greeting", personality: "personality", canon: "canon" };
    for (const [field, suffix] of Object.entries(fields)) {
      const input = $(`#lar-${field}-input`);
      // Preserve custom edits when previewing a different character.
      if (!input.value || input.value === input.dataset.example) {
        input.value = input.dataset.example = t(`${key}.${suffix}`);
      }
    }
    inviteToggle.click();
  });
}

$("#lar-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const name = $("#lar-name-input").value.trim();
  if (!name) {
    say(statusNode, t("note.name.required"), { error: true });
    $("#lar-name-input").focus();
    return;
  }
  const canon = canonLines(larCanon.value);
  const body = { name };
  const map = [
    ["lar-description-input", "description"],
    ["lar-personality-input", "personality"],
    ["lar-greeting-input", "greeting"],
    ["lar-system-input", "system_prompt"],
  ];
  for (const [id, key] of map) {
    const value = $(`#${id}`).value.trim();
    if (value) body[key] = value;
  }
  if (canon.length) body.canon = canon;

  const button = $("#create-lar");
  button.disabled = true;
  say(statusNode, t("note.lar.setting"));
  try {
    clearConflict(larConflicts);
    const created = await api("/v1/characters", { method: "POST", body });
    $("#lar-form").reset();
    newLar.close();
    $("#new-lar-toggle").setAttribute("aria-expanded", "false");
    await loadCharacters();
    await selectCharacter(created.id, { silent: true });
    say(roomNote, t("note.lar.opened", { name: created.name }));
    say(statusNode, "");
  } catch (error) {
    if (!showCanonConflict(larConflicts, larCanon, statusNode, error)) say(statusNode, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

/* --------------------------------------------------------------- shelf */

async function loadCharacters() {
  $("#welcome-error").textContent = "";
  try {
    state.characters = await apiAll("/v1/characters");
    renderShelf();
  } catch (error) {
    $("#welcome-error").textContent = error.message;
    say(roomNote, error.message, { error: true });
  }
}

function renderShelf() {
  const list = clear($("#lar-list"));
  $("#lar-count").textContent = state.characters.length;
  $("#shelf-empty").hidden = state.characters.length > 0;
  for (const character of state.characters) {
    const active = character.id === state.characterId;
    const issues = (character.spec_issues || []).length;
    list.append(
      el("li", {},
        el("button", {
          type: "button",
          class: "niche",
          "aria-current": active ? "true" : "false",
          onclick: () => selectCharacter(character.id),
        },
          el("span", { class: "niche-name", text: character.name }),
          el("span", { class: "niche-greeting", text: character.greeting || t("shelf.no.greeting") }),
          el("span", { class: "niche-foot" },
            el("span", { text: plural(character.canon_count, "canon") }),
            issues
              ? el("span", { class: "spec-warn", text: plural(issues, "spec.issue") })
              : el("span", { text: t("shelf.kept") }),
          ),
        ),
      ),
    );
  }
}

/* ------------------------------------------------------------- character */

function setHash(params) {
  const query = new URLSearchParams();
  if (state.characterId) query.set("lar", state.characterId);
  if (state.conversationId) query.set("conv", state.conversationId);
  if (state.branch && state.branch !== "main") query.set("branch", state.branch);
  if (state.characterId) {
    try { sessionStorage.setItem(lastRoomKey(), query.toString()); } catch { /* optional */ }
  }
  history.replaceState(null, "", query.size ? `#${query}` : location.pathname);
}

function readHash() {
  const params = new URLSearchParams(location.hash.replace(/^#/, ""));
  return {
    lar: params.get("lar"),
    conv: params.get("conv"),
    branch: params.get("branch"),
  };
}

async function selectCharacter(id, { silent = false, conversationHint = null } = {}) {
  abortStream();
  const selection = ++state.selection;
  if (!silent) say(roomNote, t("note.room.opening"));
  try {
    const [character, conversations] = await Promise.all([
      api(`/v1/characters/${encodeURIComponent(id)}`),
      apiAll(`/v1/conversations?character_id=${encodeURIComponent(id)}`),
    ]);
    if (selection !== state.selection) return;
    $("#memory-search").value = "";
    $("#message-text").value = "";
    state.conversation = null;
    state.messages = [];
    state.relationship = null;
    renderMessages();
    replaceMemories([]);
    state.characterId = id;
    state.character = character;
    loadCanonEditor();
    state.conversations = conversations;
    renderConversationSelect();
    renderShelf();
    renderCharacter();

    if (state.conversations.length === 0) {
      state.conversationId = null;
      state.conversation = null;
      state.messages = [];
      state.branch = "main";
      setComposerEnabled(false);
      renderMessages();
      await Promise.all([loadMemories("main"), loadRelationship()]);
      renderBranchSelect();
      setHash();
      if (!silent) say(roomNote, t("note.room.ready"));
      return;
    }

    const hash = readHash();
    const available = new Set(state.conversations.map((item) => item.id));
    const wanted = [conversationHint, hash.conv, state.conversationId]
      .find((id) => id && available.has(id));
    await selectConversation(wanted || state.conversations[0].id, { silent: true });
    setHash();
  } catch (error) {
    $("#welcome-error").textContent = error.message;
    say(roomNote, error.message, { error: true });
  }
}

function lastRoomKey() {
  return "lares.last." + (identity?.tenant || "local");
}

function returnHome() {
  $("#room-active").hidden = true;
  $("#room-empty").hidden = false;
  $("#returning").hidden = false;
  $("#residents").hidden = false;
  $("#starters").hidden = true;
  history.replaceState(null, "", "/");
  renderHome();
}

function renderHome() {
  if (!state.character || $("#returning").hidden) return;
  const name = state.character.name;
  $("#return-name").textContent = t("home.name", { name });
  $("#resume").textContent = t(state.conversationId ? "home.resume" : "home.open", { name });
  $("#return-summary").textContent = $("#room-history").textContent || t("home.meet");
  const list = clear($("#residents-list"));
  for (const lar of state.characters) {
    list.append(el("button", { type: "button", onclick: () => selectCharacter(lar.id) },
      el("span", { class: "lar-seal", text: Array.from(lar.name)[0] }),
      el("strong", { text: lar.name })));
  }
  list.append(el("button", { type: "button", class: "add-lar", text: "+ " + t("nav.new"),
    onclick: () => inviteToggle.click() }));
}

$("#resume").addEventListener("click", () => {
  renderCharacter();
  setHash();
  scrollToLatest();
  $("#message-text").focus();
});

function renderCharacter() {
  const character = state.character;
  $("#room-empty").hidden = true;
  $("#room-active").hidden = false;
  $("#returning").hidden = true;
  $("#lar-code").textContent = t("lar.code", { id: shortId(character.id) });
  $("#lar-name-display").textContent = character.name;
  $("#lar-monogram").textContent = Array.from(character.name)[0] || "·";
  $("#lar-greeting-display").textContent = character.greeting || "";
  $("#message-text").placeholder = t("composer.say", { name: character.name });

  const persona = clear($("#persona"));
  const info = character.persona || {};
  for (const [label, value] of [
    [t("new.greeting"), info.greeting],
    [t("new.description"), info.description],
    [t("new.personality"), info.personality],
    [t("profile.canon"), (info.canon || []).join("\n")],
  ]) {
    if (value) persona.append(el("h3", { text: label }), el("p", { text: value }));
  }
  const meta = clear($("#room-meta"));
  const issues = (character.spec_issues || []).length;
  const drift = character.drift || {};
  const ewma = Number.isFinite(Number(drift.ewma)) ? Number(drift.ewma).toFixed(2) : "0.00";
  for (const [label, value] of [
    [t("meta.canon"), String(character.canon_count)],
    [t("meta.spec"), issues ? plural(issues, "spec.issue") : t("meta.clean")],
    [t("meta.drift"), `${ewma}/${drift.threshold ?? 2} · ${driftState(drift)}`],
    [t("meta.opened"), date(character.created_at)],
    [t("meta.id"), character.id],
  ]) {
    meta.append(el("span", { class: "chip" }, `${label} `, el("strong", { text: value })));
  }
  renderDriftStatus();
}

/* ----------------------------------------------------------- conversation */

async function selectConversation(id, { silent = false } = {}) {
  const conversation = state.conversations.find((item) => item.id === id);
  if (!conversation) return;
  abortStream();
  const selection = ++state.selection;
  if (state.conversationId !== id) {
    $("#message-text").value = "";
    state.messages = [];
    renderMessages();
    replaceMemories([]);
  }
  state.conversationId = id;
  state.conversation = conversation;
  state.branch = conversation.branch_id || "main";
  const branch = state.branch;
  const memoryGeneration = ++state.memoryGeneration;
  setComposerEnabled(true);
  renderConversationSelect();
  renderBranchSelect();
  if (!silent) say(roomNote, t("note.room.reading"));
  try {
    const [messages, memories, relationship] = await Promise.all([
      apiAll(`/v1/conversations/${encodeURIComponent(id)}/messages?receipts=1`),
      apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(branch)}&status=all`),
      api(`/v1/relationships/${encodeURIComponent(state.characterId)}?user_id=${encodeURIComponent(subject())}`),
    ]);
    if (selection !== state.selection) return;
    state.messages = messages;
    state.relationship = relationship;
    hydrateReceipts(id, messages);
    renderMessages({ stick: true });
    if (branch === state.branch && memoryGeneration === state.memoryGeneration) {
      replaceMemories(memories);
    }
    say(roomNote, "");
    setHash();
  } catch (error) {
    say(roomNote, error.message, { error: true });
  }
}

function hydrateReceipts(conversationId, messages) {
  // A reload keeps the "why" behind every assistant turn: the receipt is the
  // same retrieval evidence the live reply carried, with body text resolved
  // from the live relic at read time.
  state.receiptGeneration += 1;
  for (const message of messages) {
    if (!message.receipt || message.role !== "assistant") continue;
    const key = `${conversationId}:${message.turn}`;
    const live = state.turns.get(key);
    if (live?.source === "live") {
      // Keep the live evidence, but respect erasure and correction of its sources.
      const resolved = receiptRecord(message.receipt)?.citations || [];
      live.citations = live.citations.map(citation =>
        resolved.find(item => item.memory_id === citation.memory_id &&
          (item.erased || item.corrected_to || citation.erased || citation.corrected_to)) || citation);
    } else {
      applyReceipt(state.turns, key, message.receipt);
    }
  }
}

/* A receipt is evidence the service kept, not evidence this page witnessed, so
   the record carries where it came from. A "live" record already holds stronger
   evidence (grounding, critic) for that turn and always wins. A "receipt" record
   is refreshed on every load of its conversation: a memory forgotten in between
   turns the stored body into the erased marker, and the record has to follow the
   new receipt instead of keeping the old body because it arrived first (#630). */
export function applyReceipt(turns, key, receipt) {
  const existing = turns.get(key);
  if (existing && existing.source === "live") return false;
  const record = receiptRecord(receipt);
  if (!record) {
    // The turn still has a receipt but nothing left to show: every candidate
    // was removed. Drop the stale receipt rather than render it again.
    if (!existing) return false;
    turns.delete(key);
    return true;
  }
  turns.set(key, record);
  return true;
}

export function receiptRecord(receipt) {
  if (!receipt) return null;
  const candidates = receipt.candidates || [];
  if (!candidates.length) return null;
  return {
    source: "receipt",
    used: candidates.length,
    written: 0,
    critic: null,
    citations: candidates.map((candidate) => ({
      memory_id: candidate.memory_id,
      text: candidate.text,
      score: candidate.score,
      reason: candidate.reason,
      matched_terms: candidate.matched_terms,
      erased: candidate.erased || (!candidate.text && !candidate.corrected_to),
      corrected_to: candidate.corrected_to || null,
    })),
    trace_id: receipt.trace_id || null,
    turn_id: receipt.turn_id || null,
    grounding: null,
  };
}

/* The one place that decides whether a citation is a link to its relic or the
   non-actionable chip: a relic that was erased, or came back without a body,
   cannot be opened. */
export function citationIsActionable(citation) {
  return Boolean(citation) && !citation.erased && Boolean(citation.text);
}

function renderConversationSelect() {
  const select = clear($("#conversation-select"));
  for (const conversation of state.conversations) {
    select.append(el("option", {
      value: conversation.id,
      text: `${stamp(conversation.created_at)} · ${conversation.branch_id === "main" ? t("branch.main") : t("branch.other", { id: shortId(conversation.branch_id) })} · ${t("turn", { n: conversation.turn })}`,
      selected: conversation.id === state.conversationId,
    }));
  }
  const start = $("#start-conversation");
  start.disabled = false;
  start.textContent = state.conversations.length ? t("room.another") : t("room.open");
}

function renderBranchSelect() {
  const branches = new Set(["main", ...state.conversations.map((item) => item.branch_id)]);
  for (const select of [$("#branch-select"), $("#relic-branch")]) {
    clear(select);
    for (const branch of branches) {
      select.append(el("option", {
        value: branch,
        text: branch === "main" ? t("branch.main") : t("branch.other", { id: shortId(branch) }),
        selected: branch === state.branch,
      }));
    }
  }
  $("#branching").hidden = !state.conversationId;
  if (state.conversation) {
    const input = $("#rollback-turn");
    input.max = String(state.conversation.turn);
    if (Number(input.value) > state.conversation.turn) input.value = String(state.conversation.turn);
  }
}

$("#conversation-select").addEventListener("change", (event) => {
  selectConversation(event.target.value);
});
$("#branch-select").addEventListener("change", async (event) => {
  state.branch = event.target.value;
  const match = state.conversations.find((item) => item.branch_id === state.branch);
  if (match) await selectConversation(match.id, { silent: true });
  else {
    setHash();
    await loadMemories(state.branch);
  }
});
$("#relic-branch").addEventListener("change", async (event) => {
  state.branch = event.target.value;
  renderBranchSelect();
  await loadMemories(state.branch);
  setHash();
});

// Counts describe the entire selected branch, regardless of the search filter.
function replaceMemories(memories) {
  state.memoryGeneration += 1;
  state.memories = memories;
  renderMemories();
  renderHearth();
}

async function loadMemories(branch) {
  const selection = state.selection;
  const generation = ++state.memoryGeneration;
  try {
    const items = await apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(branch)}&status=all`);
    if (selection !== state.selection || branch !== state.branch) return;
    if (generation !== state.memoryGeneration) return;
    replaceMemories(items);
  } catch (error) {
    if (selection !== state.selection || branch !== state.branch) return;
    if (generation !== state.memoryGeneration) return;
    say(roomNote, error.message, { error: true });
  }
}

async function loadRelationship() {
  try {
    const selection = state.selection;
    const relationship = await api(`/v1/relationships/${encodeURIComponent(state.characterId)}?user_id=${encodeURIComponent(subject())}`);
    if (selection !== state.selection) return;
    state.relationship = relationship;
  } catch {
    state.relationship = null;
  }
  renderHearth();
}

$("#start-conversation").addEventListener("click", async () => {
  if (!state.characterId) return;
  const selection = state.selection;
  const button = $("#start-conversation");
  button.disabled = true;
  say(roomNote, t("note.room.starting"));
  try {
    const conversation = await api("/v1/conversations", {
      method: "POST",
      body: { character_id: state.characterId, user_id: subject() },
    });
    if (selection !== state.selection) return;
    state.conversations.unshift(conversation);
    renderConversationSelect();
    await selectConversation(conversation.id, { silent: true });
    say(roomNote, t("note.room.open"));
    $("#message-text").focus();
  } catch (error) {
    say(roomNote, error.message, { error: true });
    button.disabled = false;
  }
});

/* --------------------------------------------------------------- messages */

function setComposerEnabled(enabled) {
  $("#message-text").disabled = !enabled;
  $("#send").disabled = !enabled;
  if (!enabled) {
    $("#message-text").placeholder = t("composer.disabled");
  } else if (state.character) {
    $("#message-text").placeholder = t("composer.say", { name: state.character.name });
  }
}

function nearBottom() {
  const list = $("#messages");
  return list.scrollHeight - list.scrollTop - list.clientHeight < 180;
}

function scrollToLatest() {
  const list = $("#messages");
  list.scrollTop = list.scrollHeight;
}

function abortStream() {
  // A turn belongs to the room that started it: bump the sequence so a late
  // frame cannot write into the room the user moved to.
  state.sendSeq += 1;
  if (state.streamAbort) state.streamAbort.abort();
  state.streamAbort = null;
  state.streamBusy = false;
  $("#messages").setAttribute("aria-live", "polite");
}

function rememberTurn(conversationId, payload) {
  if (!payload || typeof payload.turn !== "number") return;
  // A live turn owns stronger evidence than a receipt, and hydrateReceipts
  // still merges later corrections/erasures into it. Do not advance
  // receiptGeneration here: that would drop a correction/forget read-back
  // that postdates the write and is already in flight.
  state.turns.set(`${conversationId}:${payload.turn}`, {
    source: "live",
    used: (payload.memories_used || []).length,
    written: (payload.memory_written || []).length,
    critic: payload.critic || null,
    citations: payload.citations || [],
    grounding: payload.grounding || null,
  });
}

function summarizeTurn(payload) {
  const used = (payload.memories_used || []).length;
  const written = (payload.memory_written || []).length;
  const parts = [payload.engine || "reply", t("note.used", { relics: plural(used, "relic") })];
  if (written) parts.push(t("note.written", { n: written }));
  if (payload.critic && typeof payload.critic.score === "number") parts.push(t("note.critic", { score: payload.critic.score }));
  return parts.join(" · ");
}

export function groundingBlock(record) {
  const grounding = record.grounding || null;
  const box = el("div", { class: "grounding" });
  if (grounding) {
    const claims = Number(grounding.claims) || 0;
    const supported = Number(grounding.supported) || 0;
    const labels = {
      grounded: t("grounding.grounded", { supported, claims }),
      partial: t("grounding.partial", { supported, claims }),
      unsupported: t("grounding.unsupported", { claims: plural(claims, "claim") }),
      no_claims: t("grounding.none"),
    };
    box.append(el("span", {
      class: grounding.status === "unsupported" ? "grounding-status warn" : "grounding-status",
      text: labels[grounding.status] || t("grounding.unknown"),
    }));
  }
  for (const citation of record.citations || []) {
    /* A corrected relic keeps a successor, so the chip is a link to the body
       that replaced it rather than a tombstone: the reader asked what happened
       to the thing they were shown, and "deleted" would be a lie (#626 P18b-3). */
    if (citation.corrected_to) {
      box.append(el("button", {
        type: "button", class: "citation corrected",
        title: t("citation.corrected"),
        onclick: () => focusRelic(citation.corrected_to),
      }, t("citation.corrected")));
      continue;
    }
    if (!citationIsActionable(citation)) {
      box.append(el("span", {
        class: "citation erased",
        title: t("citation.erased"),
        text: t("citation.erased"),
      }));
      continue;
    }
    const terms = Array.isArray(citation.matched_terms)
      ? citation.matched_terms.filter((term) => typeof term === "string" && term)
      : [];
    const why = [
      citation.reason,
      terms.length ? t("citation.matched", { terms: terms.join(", ") }) : "",
      typeof citation.score === "number" ? t("citation.score", { score: citation.score.toFixed(2) }) : "",
    ]
      .filter(Boolean)
      .join(" · ");
    const chip = el("button", {
      type: "button", class: "citation", title: why,
      "aria-label": t("citation.relic", { text: citation.text }),
      onclick: () => focusRelic(citation.memory_id),
    }, `“${citation.text}”`);
    /* The receipt is where a reader notices a relic is wrong or unwanted, so
       both corrections start here. Edit opens an inline editor that PATCHes
       the relic the chip names; forget asks once more and then DELETEs it,
       because the relic panel already treats forgetting as two clicks and the
       receipt must not be the cheaper way to destroy something (#626 F4).
       Neither trusts its own success: the chip is only redrawn from the
       receipt the service returns afterwards (#626 P18b-3). */
    const row = el("span", { class: "citation-row" },
      chip,
      el("button", {
        type: "button", class: "citation-action",
        title: t("citation.edit"),
        "aria-label": t("citation.edit"),
        onclick: () => correctCitation(citation, row),
      }, t("citation.edit")),
      el("button", {
        type: "button", class: "citation-action danger",
        title: t("citation.forget"),
        "aria-label": t("citation.forget"),
        onclick: (event) => requestCitationForget(citation, row, event.currentTarget),
      }, t("citation.forget")),
    );
    box.append(row);
  }
  if (record.trace_id) box.append(tracePanel(record));
  return box;
}

/* One write path for a cited relic, so the chip cannot invent its own. A
   missing id is refused here rather than encoded into the collection URL: a
   caller that lost the id must not be able to turn a PATCH or a DELETE into a
   write against /v1/memories/ (#626 F2). */
export function receiptActionUrl(memoryId) {
  const id = memoryId === null || memoryId === undefined ? "" : String(memoryId).trim();
  if (!id) throw new Error("a receipt action needs a memory id");
  return `/v1/memories/${encodeURIComponent(id)}`;
}

/* A write against a cited relic has three honest outcomes and one dishonest
   one. 404/409 mean the relic the reader is looking at is already gone or
   already replaced -- the chip must go terminal instead of staying clickable,
   because the next click would act on a body the server no longer has. A 2xx
   is *not* an answer yet: only a refetched receipt can say whether the relic
   was erased or corrected, so success means "refetch", never "erased". */
export function receiptActionOutcome(status) {
  if (status === 404 || status === 409) return "terminal";
  if (typeof status === "number" && status >= 200 && status < 300) return "refetch";
  return "error";
}

/* Correcting a cited relic is the half the receipt was missing: the chip's
   own click opens the relic, and an "edit" button that only did that shipped
   the label without the act (#626 review F1). The editor is the relic panel's
   own shape -- a prefilled text field and one save -- writing through the same
   PATCH endpoint, so this row cannot invent a second correction path. */
const RECEIPT_EDITING = "data-receipt-editing";

async function submitCitationCorrection(citation, input, save) {
  const text = input.value.trim();
  if (!text) {
    input.focus();
    return;
  }
  if (state.receiptBusy) return;
  state.receiptBusy = true;
  save.disabled = true;
  try {
    let refetch = true;
    try {
      await api(receiptActionUrl(citation.memory_id), {
        method: "PATCH",
        body: { text },
      });
      say(roomNote, t("note.corrected"));
    } catch (error) {
      const outcome = receiptActionOutcome(error && error.status);
      if (outcome === "terminal") {
        /* The relic was already gone or already replaced. Staying silent left
           the button disabled with no words, which reads as a broken control;
           the chip is refetched, so say what the refetch will show (#626 F4). */
        say(roomNote, t("citation.terminal"));
      } else {
        say(roomNote, error.message, { error: true });
        if (save.isConnected) save.disabled = false;
        refetch = false;
      }
    }
    /* Keep the write serialized through the read-back: releasing the busy
       flag before the receipt returns lets a second edit race the first. */
    if (refetch) await refreshReceipts();
  } finally {
    state.receiptBusy = false;
  }
}

function correctCitation(citation, row) {
  const memoryId = citation && citation.memory_id;
  if (!memoryId || !row) return;
  if (state.receiptBusy) {
    /* A silent return looked like a dead button while the previous write was
       still refetching; the receipt explains why nothing happened (#626 F3). */
    say(roomNote, t("citation.busy"));
    return;
  }
  if (row.getAttribute(RECEIPT_EDITING) === "1") return;
  row.setAttribute(RECEIPT_EDITING, "1");
  const input = el("input", {
    type: "text",
    value: citation.text || "",
    "aria-label": t("citation.edit"),
  });
  const save = el("button", {
    type: "button", class: "citation-action",
    onclick: () => submitCitationCorrection(citation, input, save),
  }, t("citation.save"));
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") save.click();
    if (event.key === "Escape") {
      row.removeAttribute(RECEIPT_EDITING);
      if (editor.remove) editor.remove();
    }
  });
  const editor = el("span", { class: "citation-edit" }, input, save);
  row.append(editor);
  input.focus();
}

/* One confirm shape for the two places a relic can be forgotten from: the relic
   panel already asked twice, and the receipt must not be the cheaper door. The
   caller supplies where the row goes, so each surface keeps its own placement
   and focus target. */
function confirmRow({ label, className, onConfirm, onCancel }) {
  const row = el("div", { class: className, role: "group", "aria-label": label },
    el("span", { text: label }));
  const forget = el("button", {
    type: "button", class: "danger", text: t("relic.forget"),
    onclick: () => onConfirm(forget),
  });
  const keep = el("button", {
    type: "button", text: t("relic.keep"),
    onclick: () => {
      row.remove();
      if (onCancel) onCancel();
    },
  });
  row.append(forget, keep);
  forget.focus();
  return row;
}

function requestCitationForget(citation, row, trigger) {
  const memoryId = citation && citation.memory_id;
  if (!memoryId || !row) return;
  if (state.receiptBusy) {
    say(roomNote, t("citation.busy"));
    return;
  }
  if (row.querySelector(".citation-confirm")) return;
  const confirm = confirmRow({
    label: t("citation.forget.confirm"),
    className: "citation-confirm",
    onConfirm: (button) => forgetCitation(citation, button, confirm),
    onCancel: () => {
      if (trigger && trigger.isConnected) trigger.focus();
    },
  });
  row.append(confirm);
}

async function forgetCitation(citation, button, confirm) {
  const memoryId = citation && citation.memory_id;
  if (!memoryId || state.receiptBusy) return;
  if (confirm && confirm.isConnected) confirm.remove();
  state.receiptBusy = true;
  if (button) button.disabled = true;
  say(roomNote, t("note.forgetting"));
  try {
    try {
      await api(receiptActionUrl(memoryId), { method: "DELETE" });
      /* The relic panel announces a successful forget; the receipt used to
         succeed silently, which left the reader unsure whether the click landed
         (#626 F4). */
      say(roomNote, t("note.citation_forgotten"));
    } catch (error) {
      const outcome = receiptActionOutcome(error && error.status);
      if (outcome === "terminal") {
        say(roomNote, t("citation.terminal"));
      } else {
        say(roomNote, error.message, { error: true });
        if (button && button.isConnected) button.disabled = false;
      }
    }
    /* Hold the busy flag through the read-back so a second write cannot
       interleave with this one and finish out of order. */
    await refreshReceipts();
  } finally {
    state.receiptBusy = false;
  }
}

// Receipts resolve citation text, while the branch endpoint owns the inspector
// and hearth. Neither read should cancel an in-flight reply.
async function refreshReceipts() {
  await Promise.all([loadMemories(state.branch), refreshMessageReceipts()]);
}

async function refreshMessageReceipts() {
  if (!state.conversationId) return;
  const selection = state.selection;
  const conversationId = state.conversationId;
  const generation = ++state.receiptGeneration;
  let messages;
  try {
    messages = await apiAll(
      `/v1/conversations/${encodeURIComponent(conversationId)}/messages?receipts=1`,
    );
  } catch (error) {
    if (selection !== state.selection || state.conversationId !== conversationId) return;
    if (generation !== state.receiptGeneration) return;
    say(roomNote, error.message, { error: true });
    return;
  }
  if (selection !== state.selection || state.conversationId !== conversationId) return;
  if (generation !== state.receiptGeneration) return;
  hydrateReceipts(conversationId, messages);
  if (state.streamBusy) return;
  state.conversationGeneration += 1;
  state.messages = messages;
  renderMessages({ stick: true });
}

export function tracePath(turnId) {
  // The service unquotes the composite ``<conversation_id>:<turn>``, so the
  // colon has to survive as %3A rather than being read as part of the path.
  return `/v1/turns/${encodeURIComponent(String(turnId || ""))}/trace`;
}

export function formatTrace(trace) {
  if (!trace || typeof trace !== "object") return "";
  const spans = Array.isArray(trace.spans) ? trace.spans : [];
  const lines = [
    `status: ${trace.status || "ok"}`,
    `trace: ${trace.trace_id || "-"}`,
    `prompt: ${trace.prompt_hash || "-"}`,
  ];
  for (const span of spans) {
    if (!span || typeof span !== "object") continue;
    const ms = typeof span.duration_ms === "number" ? span.duration_ms.toFixed(1) : "?";
    lines.push(`${span.name || "span"} · ${span.status || "ok"} · ${ms}ms`);
  }
  if (!spans.length) lines.push("(no spans recorded)");
  return lines.join("\n");
}

/* The trace is the only place that says *how* a reply was assembled, and the
   receipt already carries its id -- the console used to drop it. The panel
   deliberately renders status, the prompt digest and the span names only:
   ``prompt_preview`` is a redacted preview, but a preview is still prompt text,
   and a provenance panel is exactly where that turns into a leak (#626 P18b-4). */
function tracePanel(record) {
  const body = el("pre", { class: "trace-body", hidden: true });
  const note = el("span", { class: "trace-note" });
  const details = el("details", { class: "trace" },
    el("summary", { text: t("trace.open") }), note, body);
  details.addEventListener("toggle", async () => {
    if (!details.open || details.dataset.loaded) return;
    details.dataset.loaded = "1";
    try {
      const trace = await api(tracePath(record.turn_id));
      body.textContent = formatTrace(trace);
      body.hidden = false;
    } catch (error) {
      details.dataset.loaded = "";
      note.textContent = error && error.status === 404
        ? t("trace.expired")
        : (error && error.message) || t("trace.failed");
    }
  });
  return details;
}

/* A citation names its immediate successor via ``corrected_to``. If that
   successor was corrected again, the predecessor chain still points at the
   now-hidden superseded row (``renderMemories`` filters those out), so follow
   the chain to the row the reader can actually open. */
export function resolveRelicTarget(memories, memoryId) {
  const byId = new Map((memories || []).map((memory) => [memory.id, memory]));
  const seen = new Set();
  let current = memoryId;
  while (current && byId.has(current)) {
    const memory = byId.get(current);
    if (memory.status !== "superseded") return current;
    if (seen.has(current)) return null;
    seen.add(current);
    current = memory.meta && memory.meta.superseded_by;
  }
  return current || null;
}

function focusRelic(memoryId, { openPanel = true } = {}) {
  if ($("#memory-search").value) {
    $("#memory-search").value = "";
    renderMemories();
  }
  const targetId = resolveRelicTarget(state.memories, memoryId);
  const row = targetId ? $(`#relic-list [data-memory-id="${cssEscape(targetId)}"]`) : null;
  if (!row) {
    say(roomNote, t("note.relic.missing"));
    return;
  }
  if (openPanel) showPanel("memories");
  row.classList.add("flash");
  row.scrollIntoView({ block: "center" });
  row.focus();
  setTimeout(() => row.classList.remove("flash"), 1200);
}

function cssEscape(value) {
  if (window.CSS && typeof window.CSS.escape === "function") return window.CSS.escape(String(value));
  return String(value).replace(/["\\]/g, "\\$&");
}

function appendPendingTurn(role, text) {
  $("#messages-empty").hidden = true;
  const node = el("li", { class: "turn turn-pending", dataset: { role } },
    el("span", { class: "turn-mark", text: role === "user" ? t("role.you") : state.character?.name || t("role.lar") }),
    el("div", {}, el("p", { class: "turn-text", text: text || "…" })));
  $("#messages").append(node);
  return node;
}

function renderMessages({ stick = false } = {}) {
  const keep = stick || nearBottom();
  const list = clear($("#messages"));
  $("#messages-empty").hidden = state.messages.length > 0;
  $("#messages-empty").textContent = t(state.conversationId ? "messages.empty" : "room.nochat");
  const last = state.messages[state.messages.length - 1];
  const latestAssistant = last && last.role === "assistant" ? last.id : null;
  for (const message of state.messages) {
    const role = message.role === "user" ? "user" : "assistant";
    const record = role === "assistant"
      ? state.turns.get(`${state.conversationId}:${message.turn}`)
      : null;
    const meta = el("div", { class: "turn-meta" });
    if (message.engine) meta.append(el("span", { text: message.engine }));
    if (message.meta && message.meta.copied_from) meta.append(el("span", { text: t("meta.copied") }));
    if (message.meta && message.meta.screened) meta.append(el("span", { text: t("meta.screened", { action: screenLabel(message.meta.screen_action) }) }));
    if (message.meta && message.meta.partial) meta.append(el("span", { class: "partial", text: t("meta.partial") }));
    if (record) {
      if (record.used) meta.append(el("span", { class: "used", text: t("note.used", { relics: plural(record.used, "relic") }) }));
      if (record.written) meta.append(el("span", { class: "written", text: t("note.written", { n: record.written }) }));
      if (record.critic && typeof record.critic.score === "number") {
        const bar = el("span", { class: "critic-bar" }, el("span", {}));
        bar.firstElementChild.style.width = `${Math.max(0, Math.min(100, Number(record.critic.score) || 0))}%`;
        meta.append(el("span", { class: "critic" }, el("span", { text: t("note.critic", { score: record.critic.score }) }), bar));
      }
    }
    meta.append(el("span", { text: t("turn", { n: message.turn }) }));
    meta.append(el("time", { datetime: message.created_at, text: stamp(message.created_at) }));
    const body = el("div", {},
      el("p", { class: "turn-text", text: message.text }),
      message.meta?.partial || message.meta?.screened
        ? meta
        : el("details", { class: "turn-details" }, el("summary", { text: t("turn.details") }), meta),
    );
    if (record) {
      const receipt = groundingBlock(record);
      const details = $(".turn-details", body);
      if (details && !record.citations?.length && !["unsupported", "partial"].includes(record.grounding?.status)) {
        details.append(receipt);
      } else body.append(receipt);
    }
    if (message.id === latestAssistant) {
      body.append(el("div", { class: "turn-actions" },
        el("button", {
          type: "button", class: "turn-action",
          text: state.streamBusy ? t("turn.regenerating") : t("turn.regenerate"),
          disabled: state.streamBusy,
          onclick: () => regenerateLatest(),
        })));
    }
    list.append(
      el("li", { class: "turn", dataset: { role } },
        el("span", { class: "turn-mark", text: role === "user" ? t("role.you") : state.character?.name || t("role.lar") }),
        body,
      ),
    );
  }
  if (keep) scrollToLatest();
}

function parseFrame(frame) {
  let event = "message";
  const data = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  if (!data.length) return null;
  try { return { event, data: JSON.parse(data.join("\n")) }; } catch { return null; }
}

async function readEventStream(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      for (let cut = buffer.indexOf("\n\n"); cut >= 0; cut = buffer.indexOf("\n\n")) {
        const frame = parseFrame(buffer.slice(0, cut));
        buffer = buffer.slice(cut + 2);
        if (frame) onEvent(frame.event, frame.data);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

async function sendTurn(conversationId, text) {
  abortStream();
  const seq = ++state.sendSeq;
  const controller = new AbortController();
  state.streamAbort = controller;
  state.streamBusy = true;
  $("#send").disabled = true;
  $("#messages").setAttribute("aria-live", "off");

  appendPendingTurn("user", text);
  const pending = appendPendingTurn("assistant", "…");
  scrollToLatest();
  say(roomNote, t("note.replying"));

  let donePayload = null;
  try {
    let streamed = false;
    let sawChunk = false;
    let sawError = false;
    let streamError = null;
    if (typeof fetch === "function" && typeof ReadableStream === "function") {
      try {
        const headers = { accept: "text/event-stream", "content-type": "application/json" };
        authenticateRequest(headers);
        const response = await fetch(
          `/v1/conversations/${encodeURIComponent(conversationId)}/messages?stream=1`,
          {
            method: "POST",
            headers,
            body: JSON.stringify({ text }),
            cache: "no-store",
            signal: controller.signal,
          },
        );
        if (response.status === 401) {
          if (identity) resetWorkspace();
          else if (!access.open) accessToggle.click();
          throw new ApiError("The gateway needs a bearer token.", 401);
        }
        if (!response.ok) {
          const raw = await response.text();
          let payload = null;
          try {
            payload = raw ? JSON.parse(raw) : null;
          } catch {
            payload = null;
          }
          const error = payload && payload.error;
          const message = response.status === 502
            ? errorText(error)
            : (error && (error.message || error.code)) || `Request failed (${response.status})`;
          throw new ApiError(message, response.status, payload);
        }
        if (!response.body || typeof response.body.getReader !== "function") {
          throw new ApiError("Streaming is unavailable in this browser.", 502);
        }
        await readEventStream(response.body, (event, data) => {
          if (event === "chunk") {
            sawChunk = true;
            const node = pending.querySelector(".turn-text");
            if (node.textContent === "…") node.textContent = "";
            node.textContent += data.text || "";
            if (nearBottom()) scrollToLatest();
          } else if (event === "done") {
            donePayload = data;
            rememberTurn(conversationId, data);
          } else if (event === "error") {
            sawError = true;
            streamError = data || {};
          }
        });
        if (streamError) throw new ApiError(errorText(streamError), 502, streamError);
        if (!donePayload) throw new ApiError(t("error.stream_incomplete"), 502);
        streamed = true;
      } catch (error) {
        if (error.name === "AbortError" || error.status === 401) throw error;
        // Once a chunk arrived the turn is partly on screen, so retrying would
        // duplicate it. A server-sent ``error`` is a verdict, not a transport
        // failure. Otherwise nothing was shown yet: fall back to the blocking
        // route so the turn still completes.
        if (sawChunk || sawError) throw error;
      }
    }
    if (!streamed) {
      donePayload = await api(
        `/v1/conversations/${encodeURIComponent(conversationId)}/messages`,
        { method: "POST", body: { text } },
      );
      if (!donePayload) throw new ApiError("The reply did not return a turn.", 502);
      rememberTurn(conversationId, donePayload);
    }
    if (conversationId === state.conversationId) {
      $("#messages").querySelectorAll(".turn-pending").forEach((node) => node.remove());
      await refreshConversation({ stick: true });
      const saved = (donePayload.memory_written || []).length;
      say(roomNote, saved ? t("note.saved", { n: saved }) : t("note.done"));
    }
  } catch (error) {
    if (error.name === "AbortError") return;
    if (conversationId === state.conversationId) {
      $("#messages").querySelectorAll(".turn-pending").forEach((node) => node.remove());
      try {
        await refreshConversation();
      } catch {
        // The error below is the one worth showing.
      }
      const persisted = state.messages.some((message) => message.role === "user" && message.text === text);
      if (!persisted) $("#message-text").value = text;
      say(roomNote, error.message, { error: true });
    }
  } finally {
    if (state.streamAbort === controller) state.streamAbort = null;
    if (seq === state.sendSeq) {
      state.streamBusy = false;
      $("#messages").setAttribute("aria-live", "polite");
      if (state.conversationId) {
        setComposerEnabled(true);
        renderMessages();
        $("#message-text").focus();
      }
    }
  }
}

async function regenerateLatest() {
  if (state.streamBusy || !state.conversationId) return;
  const conversationId = state.conversationId;
  const seq = ++state.sendSeq;
  state.streamBusy = true;
  renderMessages();
  say(roomNote, t("note.regenerating"));
  try {
    const result = await api(`/v1/conversations/${encodeURIComponent(conversationId)}/regenerate`, {
      method: "POST",
      body: {},
    });
    rememberTurn(conversationId, result);
    if (conversationId === state.conversationId) {
      await refreshConversation({ stick: true });
      say(roomNote, t("note.regenerated", { summary: summarizeTurn(result) }));
    }
  } catch (error) {
    say(roomNote, error.message, { error: true });
  } finally {
    if (seq === state.sendSeq) {
      state.streamBusy = false;
      if (conversationId === state.conversationId) {
        renderMessages();
        $("#message-text").focus();
      }
    }
  }
}

$("#composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("#message-text").value.trim();
  if (!text || !state.conversationId || state.streamBusy) return;
  $("#message-text").value = "";
  await sendTurn(state.conversationId, text);
});

$("#message-text").addEventListener("keydown", (event) => {
  if (!event.isComposing && (event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});

async function refreshConversation({ stick = false } = {}) {
  const selection = state.selection;
  const conversationId = state.conversationId;
  const branch = state.branch;
  if (!conversationId) return;
  const memoryGeneration = ++state.memoryGeneration;
  const receiptGeneration = ++state.receiptGeneration;
  const conversationGeneration = ++state.conversationGeneration;
  const [messages, memories, conversation] = await Promise.all([
    apiAll(`/v1/conversations/${encodeURIComponent(conversationId)}/messages?receipts=1`),
    apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(branch)}&status=all`),
    api(`/v1/conversations/${encodeURIComponent(conversationId)}`),
  ]);
  if (selection !== state.selection || conversationId !== state.conversationId) return;
  if (conversationGeneration === state.conversationGeneration) {
    const receiptsCurrent = receiptGeneration === state.receiptGeneration;
    state.messages = messages;
    state.conversation = conversation;
    const index = state.conversations.findIndex((item) => item.id === conversation.id);
    if (index >= 0) state.conversations[index] = conversation;
    if (receiptsCurrent) hydrateReceipts(conversationId, messages);
    renderMessages({ stick });
  }
  if (branch === state.branch && memoryGeneration === state.memoryGeneration) {
    replaceMemories(memories);
  }
  renderConversationSelect();
  renderBranchSelect();
  await loadRelationship();
}

/* --------------------------------------------------------------- relics */

function visibleRelicText(memory) {
  // "Forget" is a promise to the reader, not a badge on the row: a tombstone
  // keeps its metadata and undo affordance, never the body it was asked to
  // forget.
  if (!memory || memory.status === "tombstoned") return null;
  return memory.text;
}

function renderMemories() {
  const list = clear($("#relic-list"));
  const search = $("#memory-search").value.trim().toLowerCase();
  const visible = state.memories.filter((memory) => memory.status !== "superseded"
    && (!search || (visibleRelicText(memory) || "").toLowerCase().includes(search)));
  $("#relic-empty").textContent = t(search ? "memory.none" : "relic.empty");
  $("#relic-count").textContent = visible.length;
  $("#relic-empty").hidden = visible.length > 0;
  for (const memory of visible) {
    const meta = memory.meta || {};
    const pinned = Boolean(meta.pinned);
    const tombstoned = memory.status === "tombstoned";
    const body = visibleRelicText(memory);
    const actions = el("div", { class: "relic-actions" });
    if (body && state.conversation && state.conversation.branch_id === state.branch) {
      actions.append(el("button", {
        type: "button", class: "revisit", text: t("memory.revisit"),
        onclick: () => {
          const input = $("#message-text");
          if (input.disabled || state.streamBusy || state.conversation?.branch_id !== state.branch) return;
          if ($("#inspector").classList.contains("expanded")) closePanel();
          const end = input.value.length;
          input.setRangeText((end ? "\n" : "") + t("memory.prompt", { body }), end, end, "end");
          input.focus();
        },
      }));
    }
    if (!tombstoned) {
      actions.append(
        el("button", {
          type: "button",
          text: pinned ? t("relic.unpin") : t("relic.pin"),
          onclick: () => pinMemory(memory, !pinned),
        }),
        el("button", {
          type: "button",
          text: t("relic.correct"),
          onclick: () => openEdit(memory, item),
        }),
        el("button", {
          type: "button",
          class: "danger",
          text: t("relic.tombstone"),
          onclick: () => requestForget(memory, item),
        }),
      );
    }
    const item = el("li", {
      class: tombstoned ? "relic relic-tombstone" : "relic",
      dataset: { pinned: String(pinned), memoryId: memory.id, status: memory.status },
      tabindex: "-1",
    },
      el("div", { class: "relic-top" },
        el("span", { class: "relic-kind", text: kindLabel(memory.kind) }),
        el("span", { text: t("relic.importance", { pct: pct(memory.importance) }) }),
      ),
      body === null ? null : el("p", { class: "relic-text", text: body }),
      el("div", { class: "relic-top" },
        el("span", { text: statusLabel(memory.status) }),
        el("span", { text: t("turn", { n: memory.source_turn }) }),
      ),
    );
    if (tombstoned) {
      item.append(tombstoneLine(memory));
    }
    item.append(actions);
    list.append(item);
  }
}

function tombstoneLine(memory) {
  const meta = memory.meta || {};
  const when = meta.deleted_at ? date(meta.deleted_at) : "";
  const line = el("p", { class: "relic-tombstone-line", text: [t("memory.forgotten", { when }), meta.tombstone_reason].filter(Boolean).join(" · ") });
  const token = meta.undo_token;
  const expires = Number(meta.undo_expires_at);
  const open = Boolean(token) && (!Number.isFinite(expires) || expires > Date.now() / 1000);
  const holder = el("span", { class: "relic-undo" });
  if (open) {
    holder.append(
      el("button", {
        type: "button",
        text: t("memory.undo"),
        "aria-label": t("memory.undo"),
        onclick: () => undoMemory(memory),
      }),
    );
  } else if (token) {
    holder.append(el("span", { text: t("memory.expired") }));
  }
  line.append(" ", holder);
  return line;
}

function requestForget(memory, item) {
  if (state.relicBusy || item.querySelector(".relic-confirm")) return;
  const existing = $("#relic-list .relic-confirm");
  if (existing) existing.remove();
  const trigger = item.querySelector(".relic-actions .danger");
  const confirm = confirmRow({
    label: t("relic.forget.confirm"),
    className: "relic-confirm",
    onConfirm: (button) => deleteMemory(memory, button),
    onCancel: () => {
      if (trigger) trigger.focus();
    },
  });
  item.append(confirm);
}

async function deleteMemory(memory, button) {
  if (state.relicBusy) return;
  state.relicBusy = true;
  if (button) button.disabled = true;
  say(roomNote, t("note.forgetting"));
  try {
    await api(`/v1/memories/${encodeURIComponent(memory.id)}`, { method: "DELETE" });
    await refreshReceipts();
    say(roomNote, t("note.forgotten"));
    focusRelic(memory.id, { openPanel: false });
  } catch (error) {
    say(roomNote, error.message, { error: true });
    if (button && button.isConnected) button.disabled = false;
  } finally {
    state.relicBusy = false;
  }
}

async function undoMemory(memory) {
  if (state.relicBusy) return;
  const token = memory.meta && memory.meta.undo_token;
  if (!token) return;
  state.relicBusy = true;
  say(roomNote, t("note.restoring"));
  try {
    await api("/v1/memories/undo", { method: "POST", body: { undo_token: token } });
    await refreshReceipts();
    say(roomNote, t("note.restored"));
    focusRelic(memory.id, { openPanel: false });
  } catch (error) {
    say(roomNote, error.message, { error: true });
  } finally {
    state.relicBusy = false;
  }
}

function openEdit(memory, item) {
  if (item.querySelector(".relic-edit")) return;
  const input = el("input", { type: "text", value: memory.text, "aria-label": t("relic.edit.label") });
  const save = el("button", {
    type: "button",
    text: t("relic.save"),
    onclick: async () => {
      const text = input.value.trim();
      if (!text) return input.focus();
      save.disabled = true;
      try {
        await api(`/v1/memories/${encodeURIComponent(memory.id)}`, {
          method: "PATCH",
          body: { text },
        });
        say(roomNote, t("note.corrected"));
        await refreshReceipts();
      } catch (error) {
        say(roomNote, error.message, { error: true });
        save.disabled = false;
      }
    },
  });
  item.append(el("div", { class: "relic-edit" }, input, save));
  input.focus();
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") save.click();
  });
}

async function pinMemory(memory, pinned) {
  say(roomNote, pinned ? t("note.pinning") : t("note.unpinning"));
  try {
    await api(`/v1/memories/${encodeURIComponent(memory.id)}/${pinned ? "pin" : "unpin"}`, { method: "POST", body: {} });
    await loadMemories(state.branch);
    say(roomNote, pinned ? t("note.pinned") : t("note.unpinned"));
  } catch (error) {
    say(roomNote, error.message, { error: true });
  }
}

/* --------------------------------------------------------------- hearth */

function renderHearth() {
  const relationship = state.relationship;
  const dateValue = relationship?.last_interaction_at || state.messages.at(-1)?.created_at;
  const count = state.memories.filter(item => item.status === "active").length;
  $("#room-history").textContent = [
    dateValue && t("home.summary", { date: stamp(dateValue) }),
    count === 1 ? t("home.one") : count ? t("home.count", { n: count }) : "",
  ].filter(Boolean).join("   ·   ");
  renderHome();
  const affinity = relationship ? Number(relationship.affinity) || 0 : 0;
  $("#affinity-fill").style.width = `${Math.round(affinity * 100)}%`;
  $("#affinity-meter").setAttribute("aria-label", t("hearth.meter", { pct: pct(affinity) }));
  if (!relationship) {
    $("#affinity-line").textContent = t("hearth.none");
    return;
  }
  const interactions = relationship.interactions || 0;
  const last = relationship.last_interaction_at
    ? t("hearth.last", { date: date(relationship.last_interaction_at) })
    : "";
  $("#affinity-line").textContent = t("hearth.line", {
    level: relationship.level ?? 0,
    affinity: pct(affinity),
    interactions: plural(interactions, "interaction"),
    last,
  });
}

$("#consider").addEventListener("click", async () => {
  if (!state.characterId) return;
  const kind = $("#candidate-kind").value;
  const now = Date.now() / 1000;
  const button = $("#consider");
  button.disabled = true;
  say(hearthNote, t("note.weighing"));
  try {
    const result = await api("/v1/proactive/decide", {
      method: "POST",
      body: {
        character_id: state.characterId,
        user_id: subject(),
        candidates: [
          {
            kind,
            relationship_gain: kind === "anniversary" ? 0.6 : 0.4,
            event_value: kind === "milestone" ? 0.7 : 0.3,
            interruption_cost: 0.2,
            cost: 0.1,
            scheduled_at: now,
          },
        ],
        state: {
          opt_in: true,
          quiet: [22, 8],
          max_per_day: 2,
          sent_today: 0,
          min_gap: 3600,
          tz_offset_hours: -new Date().getTimezoneOffset() / 60,
          threshold: 0,
        },
      },
    });
    const selected = (result.selected || []).length > 0;
    const utilities = result.utilities || [];
    say(
      hearthNote,
      t(selected ? "hearth.sent" : "hearth.unsent", {
        kind: tokenLabel("hearth.kind", kind),
        utility: (utilities[0]?.utility ?? 0).toFixed(2),
      }),
    );
  } catch (error) {
    say(hearthNote, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

/* --------------------------------------------------------------- branch */

$("#fork").addEventListener("click", async () => {
  if (!state.conversationId) return;
  const button = $("#fork");
  button.disabled = true;
  say(roomNote, t("note.forking"));
  try {
    const child = await api(`/v1/conversations/${encodeURIComponent(state.conversationId)}/branch`, {
      method: "POST",
      body: {},
    });
    state.conversations.unshift(child);
    renderConversationSelect();
    await selectConversation(child.id, { silent: true });
    say(roomNote, t("note.forked"));
    setHash();
  } catch (error) {
    say(roomNote, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

$("#rollback").addEventListener("click", async () => {
  if (!state.conversationId) return;
  const toTurn = Number.parseInt($("#rollback-turn").value, 10);
  if (!Number.isFinite(toTurn) || toTurn < 0) {
    $("#rollback-turn").focus();
    return;
  }
  const button = $("#rollback");
  button.disabled = true;
  say(roomNote, t("note.rolling", { n: toTurn }));
  try {
    const result = await api(`/v1/conversations/${encodeURIComponent(state.conversationId)}/rollback`, {
      method: "POST",
      body: { to_turn: toTurn },
    });
    const tombstoned = (result.rolled_back || []).length;
    await refreshConversation();
    say(roomNote, t("note.rolled", { n: toTurn, relics: plural(tombstoned, "relic") }));
  } catch (error) {
    say(roomNote, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

/* ----------------------------------------------------------------- boot */


async function boot() {
  await loadCharacters();
  if (state.characters.length === 0) {
    $("#room-active").hidden = true;
    $("#room-empty").hidden = false;
    return;
  }
  const hash = readHash();
  let saved;
  try { saved = new URLSearchParams(sessionStorage.getItem(lastRoomKey()) || ""); } catch { /* optional */ }
  const wanted = hash.lar || saved?.get("lar");
  const character = state.characters.find(item => item.id === wanted) || state.characters[0];
  await selectCharacter(character.id, {
    conversationHint: hash.lar ? hash.conv : saved?.get("conv"),
  });
  if (!hash.lar && state.character && !location.search) returnHome();
}

window.addEventListener("hashchange", () => {
  const hash = readHash();
  if (hash.lar && state.characters.some(item => item.id === hash.lar) && hash.lar !== state.characterId) {
    selectCharacter(hash.lar, { silent: true, conversationHint: hash.conv });
  } else if (hash.conv && hash.conv !== state.conversationId) {
    selectConversation(hash.conv, { silent: true });
  }
});


/* Workspace lifecycle: never switch credentials under a mounted room. */
const account = $("#account");
bindDialog(account, $("#account-toggle"), $("#account .close"));

function renderAccount() {
  const title = identity ? `@${identity.login}` : t("space.local");
  $("#account-label").textContent = title;
  $("#account-title").textContent = title;
  $("#space-description").textContent = identity
    ? t("space.personal", { tenant: identity.tenant }) : t("space.localinfo");
  $("#sign-out").hidden = !identity;
  accessToggle.hidden = Boolean(identity);
}

function resetWorkspace() {
  abortStream();
  document.body.replaceChildren();
  location.replace("/");
}

function showPanel(id) {
  for (const button of document.querySelectorAll("[data-panel]")) {
    const active = button.dataset.panel === id;
    button.setAttribute("aria-pressed", String(active));
    $("#" + button.dataset.panel).hidden = !active;
  }
  $("#panel-status").textContent = "";
  if (window.matchMedia?.("(max-width: 1120px)").matches) {
    $("#inspector").classList.add("expanded");
    for (const section of [$(".masthead"), $(".shelf"), $(".room")]) section.inert = true;
    $(".back").focus();
  }
}

for (const button of document.querySelectorAll("[data-panel]")) {
  button.addEventListener("click", () => showPanel(button.dataset.panel));
}
function closePanel() {
  $("#inspector").classList.remove("expanded");
  for (const section of [$(".masthead"), $(".shelf"), $(".room")]) section.inert = false;
  $(".mobile-nav [aria-pressed=true]")?.focus();
}
window.matchMedia?.("(max-width: 1120px)").addEventListener("change", closePanel);
$(".back").addEventListener("click", closePanel);
$("#inspector").addEventListener("keydown", event => {
  if (event.key === "Escape" && event.target.tagName !== "INPUT") closePanel();
});
$("#memory-search").addEventListener("input", renderMemories);

const channel = window.BroadcastChannel ? new BroadcastChannel("lares.login") : null;
if (channel) channel.onmessage = () => resetWorkspace();

$("#sign-out").addEventListener("click", async () => {
  try {
    const response = await fetch("/auth/logout", {
      method: "POST", headers: { "X-Lares-Session": identity.csrf },
    });
    if (!response.ok && response.status !== 401) throw new Error();
    channel?.postMessage("signed-out");
    resetWorkspace();
  } catch {
    $("#account-error").textContent = t("space.logoutfailed");
  }
});

async function readSession() {
  const response = await fetch("/auth/me", { cache: "no-store" });
  if (!response.ok) throw new Error();
  return response.json();
}

async function enter() {
  let auth;
  try {
    auth = await readSession();
  } catch {
    $("body").dataset.mode = "signin";
    $("#signin").hidden = false;
    $("#github-login").hidden = true;
    $("#retry").hidden = false;
    $("#login-error").textContent = t("login.error");
    return;
  }
  identity = auth.session || null;
  if (auth.github && !identity) {
    $("body").dataset.mode = "signin";
    $("#signin").hidden = false;
    if (location.search === "?login=failed") $("#login-error").textContent = t("login.failed");
    return;
  }
  if (identity) {
    const end = auth.remaining * 1000;
    if (end > 0) setTimeout(resetWorkspace, end);
  }
  renderAccount();
  syncAiNotice();
  await boot();
  $("body").dataset.mode = identity ? "personal" : "local";
  scrollToLatest();
}

$("#retry").addEventListener("click", resetWorkspace);
window.addEventListener("pageshow", event => {
  if (event.persisted) resetWorkspace();
});
document.addEventListener("visibilitychange", async () => {
  if (document.hidden || !identity) return;
  try {
    const current = await readSession();
    if (identity.csrf !== current.session?.csrf) resetWorkspace();
  } catch {
    resetWorkspace();
  }
});
/* Test seam: the console fixture needs the module's real state and handlers to
   exercise the home summary refresh paths (#889 review). */
export {
  state as __testState,
  selectCharacter as __testSelectCharacter,
  returnHome as __testReturnHome,
  loadMemories as __testLoadMemories,
  deleteMemory as __testDeleteMemory,
  undoMemory as __testUndoMemory,
  forgetCitation as __testForgetCitation,
  hydrateReceipts as __testHydrateReceipts,
  refreshReceipts as __testRefreshReceipts,
  rememberTurn as __testRememberTurn,
  refreshConversation as __testRefreshConversation,
  selectConversation as __testSelectConversation,
  submitCitationCorrection as __testSubmitCitationCorrection,
};
enter();
