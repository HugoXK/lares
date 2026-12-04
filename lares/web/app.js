"use strict";

/*
 * The reference console is a plain client of the public API. It keeps the
 * bearer token in a closure, sends it only in the Authorization header, and
 * renders every server string with textContent. No analytics, no CDN, no
 * build step, no direct database access.
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const PAGE_LIMIT = 100;
  const MAX_PAGES = 20;

  const ui = {
    gate: $("gate"),
    gateForm: $("gate-form"),
    token: $("token"),
    gateError: $("gate-error"),
    localMode: $("local-mode"),
    console: $("console"),
    status: $("status"),
    shelfList: $("shelf-list"),
    shelfEmpty: $("shelf-empty"),
    larForm: $("lar-form"),
    larError: $("lar-error"),
    room: $("room"),
    roomTitle: $("room-title"),
    newConversation: $("new-conversation"),
    conversationSelect: $("conversation-select"),
    transcript: $("transcript"),
    composer: $("composer"),
    draft: $("draft"),
    draftTo: $("draft-to"),
    send: $("send"),
    roomError: $("room-error"),
    ribbon: $("ribbon"),
    ribbonTitle: $("ribbon-title"),
    ribbonFor: $("ribbon-for"),
    relicList: $("relic-list"),
    ribbonEmpty: $("ribbon-empty"),
  };

  const state = {
    token: null,
    characters: [],
    character: null,
    conversation: null,
    conversations: [],
    messages: [],
    memories: [],
    drafts: new Map(),
    activeTurn: null,
    pending: false,
    selection: 0,
  };

  class AuthError extends Error {}

  const timeFormat = new Intl.DateTimeFormat(undefined, {
    hour: "2-digit",
    minute: "2-digit",
  });
  const dateFormat = new Intl.DateTimeFormat(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
  });

  const formatTime = (seconds) =>
    timeFormat.format(new Date(Number(seconds || 0) * 1000));
  const formatDate = (seconds) =>
    dateFormat.format(new Date(Number(seconds || 0) * 1000));
  const score = (value) => Number(value || 0).toFixed(2);
  const iso = (seconds) => {
    const date = new Date(Number(seconds || 0) * 1000);
    return Number.isNaN(date.getTime()) ? "" : date.toISOString();
  };

  function setStatus(text) {
    ui.status.textContent = text;
  }

  function showError(node, message) {
    node.textContent = message || "";
    node.hidden = !message;
  }

  function clearErrors() {
    showError(ui.gateError, "");
    showError(ui.larError, "");
    showError(ui.roomError, "");
  }

  async function api(path, options = {}) {
    const method = options.method || "GET";
    const body = options.body === undefined ? null : options.body;
    const bearer = options.bearer === undefined ? state.token : options.bearer;
    const headers = { Accept: "application/json" };
    if (body !== null) headers["Content-Type"] = "application/json";
    if (bearer) headers.Authorization = `Bearer ${bearer}`;
    const response = await fetch(path, {
      method,
      headers,
      body: body === null ? undefined : JSON.stringify(body),
      credentials: "same-origin",
      cache: "no-store",
    });
    let payload = null;
    try {
      payload = await response.json();
    } catch (error) {
      payload = null;
    }
    if (response.status === 401) {
      throw new AuthError("A bearer token is required.");
    }
    if (!response.ok) {
      const detail =
        payload && payload.error && payload.error.message
          ? payload.error.message
          : `Request failed (${response.status}).`;
      throw new Error(detail);
    }
    return payload;
  }

  async function fetchAll(path) {
    const items = [];
    let cursor = null;
    for (let page = 0; page < MAX_PAGES; page += 1) {
      const url = new URL(path, window.location.origin);
      url.searchParams.set("limit", String(PAGE_LIMIT));
      if (cursor) url.searchParams.set("cursor", cursor);
      const payload = await api(url.pathname + url.search);
      items.push(...((payload && payload.items) || []));
      cursor = payload && payload.next_cursor;
      if (!cursor) break;
    }
    return items;
  }

  function showGate(message) {
    state.token = null;
    ui.console.hidden = true;
    ui.ribbon.hidden = true;
    ui.gate.hidden = false;
    showError(ui.gateError, message || "");
    setStatus("Not connected");
    ui.token.focus();
  }

  function handleError(error, node) {
    if (error instanceof AuthError) {
      showGate("The session is no longer valid. Enter a token to reconnect.");
      return;
    }
    showError(node, error && error.message ? error.message : "Something went wrong.");
    setStatus("Request failed");
  }

  function guard(fn, node) {
    return async (...args) => {
      try {
        await fn(...args);
      } catch (error) {
        handleError(error, node);
      }
    };
  }

  async function connect(bearer) {
    clearErrors();
    setStatus("Connecting...");
    await api("/v1/auth/me", { bearer });
    state.token = bearer || null;
    ui.token.value = "";
    ui.gate.hidden = true;
    ui.console.hidden = false;
    setStatus(state.token ? "Connected" : "Connected locally");
    await loadShelf();
    ui.room.hidden = true;
    ui.ribbon.hidden = true;
    $("shelf-heading").focus();
  }

  async function connectWith(bearer) {
    try {
      await connect(bearer);
    } catch (error) {
      if (!(error instanceof AuthError)) {
        handleError(error, ui.gateError);
        return;
      }
      state.token = null;
      ui.console.hidden = true;
      ui.ribbon.hidden = true;
      ui.gate.hidden = false;
      showError(
        ui.gateError,
        bearer
          ? "That token was rejected. Check LARES_TOKEN and try again."
          : "This server requires a bearer token.",
      );
      setStatus("Not connected");
      ui.token.focus();
    }
  }

  async function loadShelf() {
    state.characters = await fetchAll("/v1/characters");
    renderShelf();
  }

  function renderShelf() {
    ui.shelfList.replaceChildren();
    ui.shelfEmpty.hidden = state.characters.length > 0;
    for (const character of state.characters) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "lar";
      button.textContent = character.name;
      if (state.character && state.character.id === character.id) {
        button.setAttribute("aria-current", "true");
      }
      button.addEventListener(
        "click",
        guard(() => openCharacter(character), ui.larError),
      );
      item.append(button);
      ui.shelfList.append(item);
    }
  }

  function rememberDraft() {
    if (state.conversation) {
      state.drafts.set(state.conversation.id, ui.draft.value);
    }
  }

  async function openCharacter(character) {
    const selection = ++state.selection;
    rememberDraft();
    state.character = character;
    state.conversation = null;
    state.conversations = [];
    state.messages = [];
    state.memories = [];
    state.activeTurn = null;
    renderShelf();
    ui.ribbon.hidden = true;
    ui.room.hidden = false;
    ui.roomTitle.textContent = character.name;
    ui.draftTo.textContent = character.name;
    clearErrors();

    const conversations = await fetchAll(
      `/v1/conversations?character_id=${encodeURIComponent(character.id)}`,
    );
    if (selection !== state.selection) return;
    conversations.sort(
      (left, right) => Number(right.created_at || 0) - Number(left.created_at || 0),
    );
    let conversation = conversations[0];
    if (!conversation) {
      conversation = await api("/v1/conversations", {
        method: "POST",
        body: { character_id: character.id },
      });
      conversations = [conversation];
    }
    if (selection !== state.selection) return;
    state.conversations = conversations;
    await openConversation(conversation, selection);
    if (selection === state.selection) ui.draft.focus();
  }

  function renderConversationPicker(activeId) {
    const ordered = [...state.conversations].sort(
      (left, right) => Number(left.created_at || 0) - Number(right.created_at || 0),
    );
    ui.conversationSelect.replaceChildren();
    ordered.forEach((conversation, index) => {
      const option = document.createElement("option");
      option.value = conversation.id;
      option.textContent = `Page ${index + 1} · turn ${conversation.turn}`;
      if (conversation.id === activeId) option.selected = true;
      ui.conversationSelect.append(option);
    });
    ui.conversationSelect.hidden = ordered.length < 2;
  }

  async function openConversation(conversation, selection) {
    rememberDraft();
    state.conversation = conversation;
    state.activeTurn = null;
    ui.draft.value = state.drafts.get(conversation.id) || "";
    ui.ribbon.hidden = true;
    renderConversationPicker(conversation.id);
    const [messages, memories] = await Promise.all([
      fetchAll(`/v1/conversations/${encodeURIComponent(conversation.id)}/messages`),
      loadMemories(state.character.id),
    ]);
    if (selection !== state.selection) return;
    state.messages = messages;
    state.memories = memories;
    renderTranscript();
  }

  async function loadMemories(characterId) {
    return fetchAll(
      `/v1/characters/${encodeURIComponent(characterId)}/memories?status=all`,
    );
  }

  function relicsForTurn(turn) {
    return state.memories
      .filter((memory) => Number(memory.source_turn || 0) === Number(turn))
      .sort((left, right) => Number(left.created_at || 0) - Number(right.created_at || 0));
  }

  function renderTranscript() {
    ui.transcript.replaceChildren();
    if (!state.messages.length) {
      const item = document.createElement("li");
      item.className = "empty";
      item.textContent = "The page is blank. Say something to begin.";
      ui.transcript.append(item);
      return;
    }
    for (const message of state.messages) {
      ui.transcript.append(renderMessage(message));
    }
  }

  function renderMessage(message) {
    const item = document.createElement("li");
    const assistant = message.role === "assistant";
    item.className = `message ${assistant ? "from-lar" : "from-keeper"}`;

    const meta = document.createElement("p");
    meta.className = "message-meta";
    const who = document.createElement("span");
    who.textContent = assistant ? state.character.name : "You";
    const turn = document.createElement("span");
    turn.textContent = `turn ${message.turn}`;
    const time = document.createElement("time");
    time.dateTime = iso(message.created_at);
    time.textContent = formatTime(message.created_at);
    meta.append(who, turn, time);

    const text = document.createElement("p");
    text.className = "message-text";
    text.textContent = message.text;
    item.append(meta, text);

    if (assistant) {
      const relics = relicsForTurn(message.turn);
      const toggle = document.createElement("button");
      toggle.type = "button";
      toggle.className = "ribbon-toggle";
      toggle.textContent =
        relics.length === 1 ? "1 relic" : `${relics.length} relics`;
      toggle.setAttribute("aria-expanded", String(state.activeTurn === message.turn));
      toggle.addEventListener("click", () => {
        state.activeTurn = Number(message.turn);
        renderTranscript();
        renderRibbon();
        ui.ribbonTitle.focus();
      });
      item.append(toggle);
    }
    return item;
  }

  function renderRibbon() {
    const turn = state.activeTurn;
    if (turn === null || !state.character) {
      ui.ribbon.hidden = true;
      return;
    }
    const relics = relicsForTurn(turn);
    ui.ribbon.hidden = false;
    ui.ribbonFor.textContent = `Turn ${turn} of ${state.character.name}`;
    ui.relicList.replaceChildren();
    ui.ribbonEmpty.hidden = relics.length > 0;
    for (const relic of relics) {
      ui.relicList.append(renderRelic(relic));
    }
  }

  function renderRelic(relic) {
    const forgotten = relic.status === "tombstoned";
    const item = document.createElement("li");
    item.className = `relic${forgotten ? " tombstone" : ""}`;
    item.dataset.memoryId = relic.id;

    const head = document.createElement("p");
    head.className = "relic-head";
    const kind = document.createElement("span");
    kind.className = "kind";
    kind.textContent = relic.kind;
    const status = document.createElement("span");
    status.className = "status";
    status.textContent = forgotten ? "forgotten" : relic.status;
    head.append(kind, status);

    const text = document.createElement("p");
    text.className = "relic-text";
    text.textContent = relic.text;

    const facts = document.createElement("p");
    facts.className = "relic-meta";
    facts.textContent =
      `importance ${score(relic.importance)} · ` +
      `confidence ${score(relic.confidence)} · ` +
      `branch ${relic.branch_id} · source turn ${relic.source_turn}`;

    item.append(head, text, facts);

    if (forgotten) {
      const meta = relic.meta || {};
      const when = meta.deleted_at || relic.created_at;
      const tombstone = document.createElement("p");
      tombstone.className = "forgotten";
      const reason = meta.tombstone_reason ? ` · ${meta.tombstone_reason}` : "";
      tombstone.textContent =
        meta.deleted_at !== undefined && meta.deleted_at !== null
          ? `Tombstone · forgotten ${formatDate(meta.deleted_at)}${reason}`
          : `Tombstone · recorded ${formatDate(when)}${reason}`;
      item.append(tombstone);
    }
    return item;
  }

  async function send() {
    if (!state.conversation || state.pending) return;
    const conversation = state.conversation;
    const text = ui.draft.value.trim();
    if (!text) return;
    state.pending = true;
    ui.send.disabled = true;
    clearErrors();
    state.drafts.set(conversation.id, "");
    ui.draft.value = "";
    setStatus("Sending...");
    try {
      const result = await api(
        `/v1/conversations/${encodeURIComponent(conversation.id)}/messages`,
        { method: "POST", body: { text } },
      );
      if (state.conversation !== conversation) return;
      state.activeTurn = Number(result.turn);
      const [messages, memories] = await Promise.all([
        fetchAll(`/v1/conversations/${encodeURIComponent(conversation.id)}/messages`),
        loadMemories(state.character.id),
      ]);
      if (state.conversation !== conversation) return;
      state.messages = messages;
      state.memories = memories;
      const known = state.conversations.find((item) => item.id === conversation.id);
      if (known) known.turn = Number(result.turn);
      renderConversationPicker(conversation.id);
      renderTranscript();
      renderRibbon();
      setStatus(`Replied on turn ${result.turn}`);
      ui.ribbonTitle.focus();
    } catch (error) {
      state.drafts.set(conversation.id, text);
      ui.draft.value = text;
      handleError(error, ui.roomError);
    } finally {
      state.pending = false;
      ui.send.disabled = false;
      if (state.conversation === conversation) ui.draft.focus();
    }
  }

  ui.gateForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const bearer = ui.token.value.trim();
    if (!bearer) {
      showError(ui.gateError, "Enter a bearer token, or use the local-server option.");
      return;
    }
    guard(connectWith, ui.gateError)(bearer);
  });

  ui.localMode.addEventListener("click", () => {
    guard(connectWith, ui.gateError)(null);
  });

  ui.larForm.addEventListener("submit", (event) => {
    event.preventDefault();
    guard(async () => {
      const name = $("lar-name").value.trim();
      if (!name) {
        showError(ui.larError, "A Lar needs a name.");
        return;
      }
      const character = await api("/v1/characters", {
        method: "POST",
        body: {
          name,
          description: $("lar-description").value.trim(),
          greeting: $("lar-greeting").value.trim(),
        },
      });
      ui.larForm.reset();
      showError(ui.larError, "");
      await loadShelf();
      await openCharacter(character);
    }, ui.larError)();
  });

  ui.newConversation.addEventListener("click", () => {
    guard(async () => {
      if (!state.character) return;
      const selection = ++state.selection;
      rememberDraft();
      const conversation = await api("/v1/conversations", {
        method: "POST",
        body: { character_id: state.character.id },
      });
      if (selection !== state.selection) return;
      state.conversation = null;
      state.conversations = [conversation, ...state.conversations];
      await openConversation(conversation, selection);
      if (selection === state.selection) ui.draft.focus();
    }, ui.roomError)();
  });

  ui.conversationSelect.addEventListener("change", () => {
    const conversation = state.conversations.find(
      (item) => item.id === ui.conversationSelect.value,
    );
    if (!conversation) return;
    const selection = ++state.selection;
    guard(async () => {
      await openConversation(conversation, selection);
      if (selection === state.selection) ui.draft.focus();
    }, ui.roomError)();
  });

  ui.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    send();
  });

  ui.draft.addEventListener("input", () => {
    if (state.conversation) {
      state.drafts.set(state.conversation.id, ui.draft.value);
    }
  });
})();
