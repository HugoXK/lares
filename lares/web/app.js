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
  sendSeq: 0,
  streamAbort: null,
  streamBusy: false,
  turns: new Map(),
};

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
  const token = getToken();
  if (token) headers.authorization = `Bearer ${token}`;
  if (options.body !== undefined) headers["content-type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
    cache: "no-store",
  });
  if (response.status === 401) {
    setAccessOpen(true);
    throw new ApiError("The gateway needs a bearer token.", 401);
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
      (error && (error.message || error.code)) || `Request failed (${response.status})`,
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

const dateFmt = new Intl.DateTimeFormat(undefined, { dateStyle: "medium" });
const stampFmt = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function toDate(value) {
  // The service serializes created_at as epoch seconds, not milliseconds.
  if (typeof value === "number" && Number.isFinite(value) && value < 1e12) {
    return new Date(value * 1000);
  }
  return new Date(value);
}

function date(value) {
  const parsed = toDate(value);
  return Number.isNaN(parsed.getTime()) ? "—" : dateFmt.format(parsed);
}

function stamp(value) {
  const parsed = toDate(value);
  return Number.isNaN(parsed.getTime()) ? "—" : stampFmt.format(parsed);
}

function pct(value) {
  return typeof value === "number" && Number.isFinite(value) ? `${Math.round(value * 100)}%` : "—";
}

function shortId(id) {
  return String(id || "").replace(/^lar_|^conv_|^mem_|^msg_/, "").slice(0, 6);
}

function plural(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

const statusNode = $("#lar-note");
const roomNote = $("#room-note");
const hearthNote = $("#hearth-note");

function say(node, text, { error = false } = {}) {
  clear(node);
  node.dataset.error = error ? "true" : "false";
  if (text) node.textContent = text;
}

/* ---------------------------------------------------------------- access */

const access = $("#access");
const accessToggle = $("#access-toggle");

function setAccessOpen(open) {
  access.hidden = !open;
  accessToggle.setAttribute("aria-expanded", String(open));
  if (open) setTimeout(() => $("#token").focus(), 30);
}

accessToggle.addEventListener("click", () => setAccessOpen(access.hidden));

$("#token-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const token = $("#token").value.trim();
  if (!token) return;
  putToken(token, $("#token-remember").checked);
  $("#token").value = "";
  setAccessOpen(false);
  say(roomNote, "Token stored for this tab.");
  reload();
});

$("#token-clear").addEventListener("click", () => {
  sessionStorage.removeItem(STORE.token);
  localStorage.removeItem(STORE.token);
  say(roomNote, "Token cleared from this browser.");
});

/* ------------------------------------------------------------------ new */

const newLar = $("#new-lar");
$("#new-lar-toggle").addEventListener("click", () => {
  const open = newLar.hidden;
  newLar.hidden = !open;
  $("#new-lar-toggle").setAttribute("aria-expanded", String(open));
  if (open) setTimeout(() => $("#lar-name-input").focus(), 30);
});

$("#lar-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const name = $("#lar-name-input").value.trim();
  if (!name) {
    say(statusNode, "A Lar needs a name.", { error: true });
    $("#lar-name-input").focus();
    return;
  }
  const canon = $("#lar-canon-input").value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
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
  say(statusNode, "Setting the Lar…");
  try {
    const created = await api("/v1/characters", { method: "POST", body });
    say(statusNode, `${created.name} opened a niche.`);
    $("#lar-form").reset();
    newLar.hidden = true;
    $("#new-lar-toggle").setAttribute("aria-expanded", "false");
    await loadCharacters();
    await selectCharacter(created.id);
  } catch (error) {
    say(statusNode, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

/* --------------------------------------------------------------- shelf */

async function loadCharacters() {
  try {
    const payload = await api("/v1/characters?limit=100");
    state.characters = payload.items || [];
    renderShelf();
  } catch (error) {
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
          "aria-label": `${character.name}, ${plural(character.canon_count, "canon entry", "canon entries")}${issues ? `, ${plural(issues, "issue", "issues")}` : ""}`,
          onclick: () => selectCharacter(character.id),
        },
          el("span", { class: "niche-name", text: character.name }),
          el("span", { class: "niche-greeting", text: character.greeting || "No greeting recorded." }),
          el("span", { class: "niche-foot" },
            el("span", { text: `${plural(character.canon_count, "canon", "canon")}` }),
            issues
              ? el("span", { class: "spec-warn", text: `${issues} issue${issues === 1 ? "" : "s"}` })
              : el("span", { text: "kept" }),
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
  if (!silent) say(roomNote, "Opening the room…");
  try {
    const [character, conversations] = await Promise.all([
      api(`/v1/characters/${encodeURIComponent(id)}`),
      api(`/v1/conversations?character_id=${encodeURIComponent(id)}&limit=100`),
    ]);
    state.characterId = id;
    state.character = character;
    state.conversations = conversations.items || [];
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
      return;
    }

    const hash = readHash();
    const available = new Set(state.conversations.map((item) => item.id));
    const wanted = [conversationHint, hash.conv, state.conversationId]
      .find((id) => id && available.has(id));
    await selectConversation(wanted || state.conversations[0].id, { silent: true });
    setHash();
  } catch (error) {
    if (!silent) say(roomNote, error.message, { error: true });
  }
}

function renderCharacter() {
  const character = state.character;
  $("#room-empty").hidden = true;
  $("#room-active").hidden = false;
  $("#lar-code").textContent = `lar ${shortId(character.id)}`;
  $("#lar-name-display").textContent = character.name;
  $("#lar-greeting-display").textContent = character.greeting || "";
  $("#message-text").placeholder = `Say something to ${character.name}…`;

  const meta = clear($("#room-meta"));
  for (const [label, value] of [
    ["canon", String(character.canon_count)],
    ["spec", (character.spec_issues || []).length ? `${character.spec_issues.length} issues` : "clean"],
    ["opened", date(character.created_at)],
    ["id", character.id],
  ]) {
    meta.append(el("span", {}, `${label} `, el("strong", { text: value })));
  }
}

/* ----------------------------------------------------------- conversation */

async function selectConversation(id, { silent = false } = {}) {
  const conversation = state.conversations.find((item) => item.id === id);
  if (!conversation) return;
  abortStream();
  state.conversationId = id;
  state.conversation = conversation;
  state.branch = conversation.branch_id || "main";
  setComposerEnabled(true);
  renderConversationSelect();
  renderBranchSelect();
  if (!silent) say(roomNote, "Reading the conversation…");
  try {
    const [messages, memories, relationship] = await Promise.all([
      apiAll(`/v1/conversations/${encodeURIComponent(id)}/messages`),
      apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(state.branch)}`),
      api(`/v1/relationships/${encodeURIComponent(state.characterId)}?user_id=keeper`),
    ]);
    state.messages = messages;
    state.memories = memories;
    state.relationship = relationship;
    renderMessages({ stick: true });
    renderMemories();
    renderHearth();
    setHash();
  } catch (error) {
    if (!silent) say(roomNote, error.message, { error: true });
  }
}

function renderConversationSelect() {
  const select = clear($("#conversation-select"));
  for (const conversation of state.conversations) {
    select.append(el("option", {
      value: conversation.id,
      text: `${shortId(conversation.id)} · ${conversation.branch_id === "main" ? "main" : "branch"} · turn ${conversation.turn}`,
      selected: conversation.id === state.conversationId,
    }));
  }
  $("#start-conversation").disabled = false;
}

function renderBranchSelect() {
  const branches = new Set(["main", ...state.conversations.map((item) => item.branch_id)]);
  for (const select of [$("#branch-select"), $("#relic-branch")]) {
    clear(select);
    for (const branch of branches) {
      select.append(el("option", {
        value: branch,
        text: branch === "main" ? "main" : `branch ${shortId(branch)}`,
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

async function loadMemories(branch) {
  try {
    const items = await apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(branch)}`);
    state.memories = items;
    renderMemories();
  } catch (error) {
    say(roomNote, error.message, { error: true });
  }
}

async function loadRelationship() {
  try {
    state.relationship = await api(`/v1/relationships/${encodeURIComponent(state.characterId)}?user_id=keeper`);
  } catch {
    state.relationship = null;
  }
  renderHearth();
}

$("#start-conversation").addEventListener("click", async () => {
  if (!state.characterId) return;
  const button = $("#start-conversation");
  button.disabled = true;
  say(roomNote, "Opening a conversation…");
  try {
    const conversation = await api("/v1/conversations", {
      method: "POST",
      body: { character_id: state.characterId, user_id: "keeper" },
    });
    state.conversations.unshift(conversation);
    renderConversationSelect();
    await selectConversation(conversation.id, { silent: true });
    say(roomNote, "Room open. Say something.");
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
    $("#message-text").placeholder = "Open a conversation first.";
  } else if (state.character) {
    $("#message-text").placeholder = `Say something to ${state.character.name}…`;
  }
}

function nearBottom() {
  return window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 180;
}

function scrollToLatest() {
  window.scrollTo({ top: document.documentElement.scrollHeight });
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
  state.turns.set(`${conversationId}:${payload.turn}`, {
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
  const parts = [payload.engine || "reply", `${plural(used, "relic", "relics")} used`];
  if (written) parts.push(`${written} written`);
  if (payload.critic && typeof payload.critic.score === "number") parts.push(`critic ${payload.critic.score}`);
  return parts.join(" · ");
}

function groundingBlock(record) {
  const grounding = record.grounding || {};
  const claims = Number(grounding.claims) || 0;
  const supported = Number(grounding.supported) || 0;
  const labels = {
    grounded: `grounded · ${supported}/${claims} claim${claims === 1 ? "" : "s"} cited`,
    partial: `partly grounded · ${supported}/${claims} cited`,
    unsupported: `${plural(claims, "claim", "claims")} uncited`,
    no_claims: "no factual claims",
  };
  const box = el("div", { class: "grounding" },
    el("span", {
      class: grounding.status === "unsupported" ? "grounding-status warn" : "grounding-status",
      text: labels[grounding.status] || "grounding unavailable",
    }),
  );
  for (const citation of record.citations || []) {
    const terms = Array.isArray(citation.matched_terms)
      ? citation.matched_terms.filter((term) => typeof term === "string" && term)
      : [];
    const why = [
      citation.reason,
      terms.length ? `matched terms: ${terms.join(", ")}` : "",
      typeof citation.score === "number" ? `score ${citation.score.toFixed(2)}` : "",
    ]
      .filter(Boolean)
      .join(" · ");
    box.append(el("button", {
      type: "button", class: "citation", title: why,
      "aria-label": `Relic cited: ${citation.text}`,
      onclick: () => focusRelic(citation.memory_id),
    }, `“${citation.text}”`));
  }
  return box;
}

function focusRelic(memoryId) {
  const row = $(`#relic-list [data-memory-id="${cssEscape(memoryId)}"]`);
  if (!row) {
    say(roomNote, "That relic is not on this branch.");
    return;
  }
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
    el("span", { class: "turn-mark", text: role === "user" ? "you" : "lar" }),
    el("div", {}, el("p", { class: "turn-text", text: text || "…" })));
  $("#messages").append(node);
  return node;
}

function renderMessages({ stick = false } = {}) {
  const list = clear($("#messages"));
  const keep = stick || nearBottom();
  $("#messages-empty").hidden = state.messages.length > 0;
  const last = state.messages[state.messages.length - 1];
  const latestAssistant = last && last.role === "assistant" ? last.id : null;
  for (const message of state.messages) {
    const role = message.role === "user" ? "user" : "assistant";
    const record = role === "assistant"
      ? state.turns.get(`${state.conversationId}:${message.turn}`)
      : null;
    const meta = el("div", { class: "turn-meta" });
    if (message.engine) meta.append(el("span", { text: message.engine }));
    if (message.meta && message.meta.copied_from) meta.append(el("span", { text: "carried from a fork" }));
    if (message.meta && message.meta.screened) meta.append(el("span", { text: `screened: ${message.meta.screen_action || "yes"}` }));
    if (record) {
      if (record.used) meta.append(el("span", { class: "used", text: `${plural(record.used, "relic", "relics")} used` }));
      if (record.written) meta.append(el("span", { class: "written", text: `${record.written} written` }));
      if (record.critic && typeof record.critic.score === "number") {
        const bar = el("span", { class: "critic-bar" }, el("span", {}));
        bar.firstElementChild.style.width = `${Math.max(0, Math.min(100, Number(record.critic.score) || 0))}%`;
        meta.append(el("span", { class: "critic" }, el("span", { text: `critic ${record.critic.score}` }), bar));
      }
    }
    meta.append(el("span", { text: `turn ${message.turn}` }));
    meta.append(el("time", { datetime: message.created_at, text: stamp(message.created_at) }));
    const body = el("div", {},
      el("p", { class: "turn-text", text: message.text }),
      meta,
    );
    if (record) body.append(groundingBlock(record));
    if (message.id === latestAssistant) {
      body.append(el("div", { class: "turn-actions" },
        el("button", {
          type: "button", class: "turn-action",
          text: state.streamBusy ? "regenerating…" : "regenerate",
          disabled: state.streamBusy,
          onclick: () => regenerateLatest(),
        })));
    }
    list.append(
      el("li", { class: "turn", dataset: { role } },
        el("span", { class: "turn-mark", text: role === "user" ? "you" : "lar" }),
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
  say(roomNote, "The Lar is replying…");

  let donePayload = null;
  try {
    let streamed = false;
    let sawChunk = false;
    let sawError = false;
    if (typeof fetch === "function" && typeof ReadableStream === "function") {
      try {
        const headers = { accept: "text/event-stream", "content-type": "application/json" };
        const token = getToken();
        if (token) headers.authorization = `Bearer ${token}`;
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
          setAccessOpen(true);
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
          throw new ApiError(
            (error && (error.message || error.code)) || `Request failed (${response.status})`,
            response.status,
            payload,
          );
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
            throw new ApiError(data.message || "The reply stream failed.", 502, data);
          }
        });
        if (!donePayload) throw new ApiError("The reply stream ended early.", 502);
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
      say(roomNote, summarizeTurn(donePayload));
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
  say(roomNote, "Asking for another reply…");
  try {
    const result = await api(`/v1/conversations/${encodeURIComponent(conversationId)}/regenerate`, {
      method: "POST",
      body: {},
    });
    rememberTurn(conversationId, result);
    if (conversationId === state.conversationId) {
      await refreshConversation({ stick: true });
      say(roomNote, `Regenerated · ${summarizeTurn(result)}`);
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
  if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});

async function refreshConversation({ stick = false } = {}) {
  if (!state.conversationId) return;
  const [messages, memories, conversation] = await Promise.all([
    apiAll(`/v1/conversations/${encodeURIComponent(state.conversationId)}/messages`),
    apiAll(`/v1/characters/${encodeURIComponent(state.characterId)}/memories?branch=${encodeURIComponent(state.branch)}`),
    api(`/v1/conversations/${encodeURIComponent(state.conversationId)}`),
  ]);
  state.messages = messages;
  state.memories = memories;
  state.conversation = conversation;
  const index = state.conversations.findIndex((item) => item.id === conversation.id);
  if (index >= 0) state.conversations[index] = conversation;
  renderMessages({ stick });
  renderMemories();
  renderConversationSelect();
  renderBranchSelect();
  await loadRelationship();
}

/* --------------------------------------------------------------- relics */

function renderMemories() {
  const list = clear($("#relic-list"));
  $("#relic-count").textContent = state.memories.length;
  $("#relic-empty").hidden = state.memories.length > 0;
  const active = state.memories.filter((memory) => memory.status !== "tombstoned");
  if (active.length === 0) {
    $("#relic-empty").hidden = false;
  }
  for (const memory of state.memories) {
    const pinned = Boolean(memory.meta && memory.meta.pinned);
    const actions = el("div", { class: "relic-actions" });
    if (memory.status !== "tombstoned") {
      actions.append(
        el("button", {
          type: "button",
          text: pinned ? "unpin" : "pin",
          onclick: () => pinMemory(memory, !pinned),
        }),
        el("button", {
          type: "button",
          text: "correct",
          onclick: () => openEdit(memory, item),
        }),
        el("button", {
          type: "button",
          class: "danger",
          text: "tombstone",
          onclick: () => deleteMemory(memory),
        }),
      );
    }
    const item = el("li", {
      class: "relic",
      dataset: { pinned: String(pinned), memoryId: memory.id },
      tabindex: "-1",
    },
      el("div", { class: "relic-top" },
        el("span", { class: "relic-kind", text: memory.kind }),
        el("span", { text: `importance ${pct(memory.importance)}` }),
      ),
      el("p", { class: "relic-text", text: memory.text }),
      el("div", { class: "relic-top" },
        el("span", { text: memory.status || "active" }),
        el("span", { text: `turn ${memory.source_turn}` }),
      ),
      actions,
    );
    list.append(item);
  }
}

function openEdit(memory, item) {
  if (item.querySelector(".relic-edit")) return;
  const input = el("input", { type: "text", value: memory.text, "aria-label": "Corrected memory text" });
  const save = el("button", {
    type: "button",
    text: "Save",
    onclick: async () => {
      const text = input.value.trim();
      if (!text) return input.focus();
      save.disabled = true;
      try {
        await api(`/v1/memories/${encodeURIComponent(memory.id)}`, {
          method: "PATCH",
          body: { text },
        });
        say(roomNote, "Relic corrected. The old one is superseded, not erased.");
        await loadMemories(state.branch);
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
  say(roomNote, pinned ? "Pinning the relic…" : "Unpinning the relic…");
  try {
    await api(`/v1/memories/${encodeURIComponent(memory.id)}/${pinned ? "pin" : "unpin"}`, { method: "POST", body: {} });
    await loadMemories(state.branch);
    say(roomNote, pinned ? "Pinned. It will not decay." : "Unpinned. It may fade again.");
  } catch (error) {
    say(roomNote, error.message, { error: true });
  }
}

async function deleteMemory(memory) {
  say(roomNote, "Tombstoning the relic…");
  try {
    await api(`/v1/memories/${encodeURIComponent(memory.id)}`, { method: "DELETE" });
    await loadMemories(state.branch);
    say(roomNote, "Tombstoned. The text stays as a record, but it is no longer recalled.");
  } catch (error) {
    say(roomNote, error.message, { error: true });
  }
}

/* --------------------------------------------------------------- hearth */

function renderHearth() {
  const relationship = state.relationship;
  const affinity = relationship ? Number(relationship.affinity) || 0 : 0;
  $("#affinity-fill").style.width = `${Math.round(affinity * 100)}%`;
  $("#affinity-meter").setAttribute("aria-label", `affinity ${Math.round(affinity * 100)} percent`);
  if (!relationship) {
    $("#affinity-line").textContent = "No fire lit yet.";
    return;
  }
  const interactions = relationship.interactions || 0;
  $("#affinity-line").textContent = `Level ${relationship.level ?? 0} · affinity ${pct(affinity)} · ${plural(interactions, "interaction", "interactions")}${relationship.last_interaction_at ? ` · last ${date(relationship.last_interaction_at)}` : ""}`;
}

$("#consider").addEventListener("click", async () => {
  if (!state.characterId) return;
  const kind = $("#candidate-kind").value;
  const now = Date.now() / 1000;
  const button = $("#consider");
  button.disabled = true;
  say(hearthNote, "Weighing the interruption…");
  try {
    const result = await api("/v1/proactive/decide", {
      method: "POST",
      body: {
        character_id: state.characterId,
        user_id: "keeper",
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
      selected
        ? `A ${kind} would be sent. Utility ${(utilities[0]?.utility ?? 0).toFixed(2)} clears the bar.`
        : `A ${kind} stays unsent. Utility ${(utilities[0]?.utility ?? 0).toFixed(2)} does not justify the interruption.`,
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
  say(roomNote, "Forking the room…");
  try {
    const child = await api(`/v1/conversations/${encodeURIComponent(state.conversationId)}/branch`, {
      method: "POST",
      body: {},
    });
    state.conversations.unshift(child);
    renderConversationSelect();
    await selectConversation(child.id, { silent: true });
    say(roomNote, "Forked. The new branch carries the history and its relics.");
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
  say(roomNote, `Rolling back to turn ${toTurn}…`);
  try {
    const result = await api(`/v1/conversations/${encodeURIComponent(state.conversationId)}/rollback`, {
      method: "POST",
      body: { to_turn: toTurn },
    });
    const tombstoned = (result.rolled_back || []).length;
    await refreshConversation();
    say(roomNote, `Rolled back to turn ${toTurn}. ${plural(tombstoned, "relic", "relics")} tombstoned.`);
  } catch (error) {
    say(roomNote, error.message, { error: true });
  } finally {
    button.disabled = false;
  }
});

/* ----------------------------------------------------------------- boot */

async function reload() {
  await loadCharacters();
  if (state.characterId) await selectCharacter(state.characterId, { silent: true });
}

async function boot() {
  await loadCharacters();
  if (state.characters.length === 0) {
    $("#room-active").hidden = true;
    $("#room-empty").hidden = false;
    return;
  }
  const hash = readHash();
  const character =
    (hash.lar && state.characters.find((item) => item.id === hash.lar)) ||
    state.characters[0];
  await selectCharacter(character.id, { silent: false, conversationHint: hash.conv });
}

window.addEventListener("hashchange", () => {
  const hash = readHash();
  if (hash.lar && hash.lar !== state.characterId) {
    selectCharacter(hash.lar, { silent: true, conversationHint: hash.conv });
  } else if (hash.conv && hash.conv !== state.conversationId) {
    selectConversation(hash.conv, { silent: true });
  }
});

boot();
