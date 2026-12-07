/* The console is one static page. This module owns the locale: the dictionary,
   the persisted choice, and every date/number formatter. English is the
   fallback; a Chinese page must be Chinese through the chrome and the dates,
   never an English frame around 年月日. */
const STORE = "lares.locale";
export const LOCALES = ["en", "zh"];
const TAG = { en: "en", zh: "zh-CN" };

/* One line per string: [English, Chinese]. A value may hold "one|many"; the
   plural helper picks the side, so Chinese only needs the noun once. */
const DICT = {
  "app.title": ["Lares — the household gods", "Lares — 家灵"],
  "skip": ["Skip to the room", "跳到房间"],
  "lang.label": ["Language", "语言"],
  "motto": ["A companion is a room you keep coming back to.", "陪伴，是一间你会一再回来的房间。"],
  "nav.access": ["Access", "访问"],
  "nav.new": ["Invite a Lar", "请家灵入住"],
  "access.title": ["Household access", "家宅访问"],
  "access.body": ["The gateway may inject a bearer token for same-origin use. Direct use needs one paste; it stays in this tab and is never printed into the page.", "网关可以为同源请求注入 bearer token。直接访问需要粘贴一次；它只留在当前标签页，绝不会写进页面。"],
  "access.token": ["Bearer token", "Bearer token"],
  "access.use": ["Use token", "使用 token"],
  "access.clear": ["Clear", "清除"],
  "access.remember": ["Remember on this device", "在此设备上记住"],
  "new.kicker": ["A new niche", "一处新壁龛"],
  "new.title": ["Give the room someone to keep.", "给这间房，一个值得守候的人。"],
  "new.hint": ["A Lar is a name, a voice, and the things it refuses to forget. Canon is what it will not bend on.", "家灵是一个名字、一种声音，以及它不肯忘记的事。Canon 是它不会让步的部分。"],
  "new.name": ["Name", "名字"],
  "new.greeting": ["Greeting", "问候语"],
  "new.description": ["Description", "描述"],
  "new.personality": ["Personality", "性格"],
  "new.system": ["System prompt", "系统提示词"],
  "new.canon": ["Canon, one per line", "Canon，每行一条"],
  "new.name.ph": ["Aurelia", "Aurelia"],
  "new.greeting.ph": ["You're back. The kettle is still warm.", "你回来了。水壶还温着。"],
  "new.description.ph": ["A quiet archivist who remembers what the house was like before.", "一位安静的档案管理员，记得这栋房子从前的样子。"],
  "new.personality.ph": ["Warm, exacting, unhurried.", "温和、精确、不慌不忙。"],
  "new.system.ph": ["You are Aurelia. Speak plainly. Never invent a memory you were not given.", "你是 Aurelia。说话直接。绝不要编造没有给你的记忆。"],
  "new.canon.ph": ["Tea before coffee.\nNever calls the house a project.", "茶在咖啡之前。\n从不把家称作项目。"],
  "new.submit": ["Make room for the Lar", "请家灵入住"],
  "shelf.title": ["The Lararium", "家神龛"],
  "shelf.empty": ["The shelf is bare. Invite the first Lar and the house will have someone in it.", "架上还空着。请第一位家灵入住，这间房子就有人了。"],
  "room.kicker": ["The room", "房间"],
  "room.empty.title": ["Choose a Lar from the shelf.", "从架上请一位家灵。"],
  "room.empty.body": ["A Lar keeps a conversation, a ribbon of relics, and a small fire. Nothing here is generated until you speak.", "一位家灵守着一场对话、一条遗物缎带和一小簇火。你不开口，这里什么都不会发生。"],
  "room.open": ["Open a conversation", "开始对话"],
  "room.conversation": ["conversation", "对话"],
  "room.branch": ["branch", "分支"],
  "hearth.label": ["Hearth", "炉火"],
  "hearth.fire": ["the fire", "炉火"],
  "hearth.affinity": ["affinity", "亲密度"],
  "hearth.kicker": ["a small test of care", "一次小小的关照测试"],
  "hearth.reason": ["reason", "理由"],
  "hearth.kind.check_in": ["check in", "问候"],
  "hearth.kind.milestone": ["milestone", "里程碑"],
  "hearth.kind.anniversary": ["anniversary", "纪念日"],
  "hearth.consider": ["Consider", "斟酌"],
  "messages.empty": ["No turn yet. The greeting above is the only thing the Lar has said in this room.", "还没有对话。上面那句问候，是这位家灵在这间房里说过的唯一一句话。"],
  "composer.label": ["Message", "消息"],
  "composer.placeholder": ["Say something to the Lar…", "对家灵说点什么…"],
  "composer.send": ["Send", "发送"],
  "relic.title": ["Relic ribbon", "遗物缎带"],
  "relic.hint": ["What this Lar has kept, in the order it was learned. Pin a relic so it never fades.", "这位家灵记住的事，按学会的先后排列。钉住一件遗物，它就不会淡去。"],
  "relic.branch": ["branch", "分支"],
  "relic.empty": ["No relic yet. A memory is written when the Lar learns something worth keeping.", "还没有遗物。当它学到值得留下的事，记忆才会被写下。"],
  "branch.label": ["Branch controls", "分支控制"],
  "branch.title": ["Branches", "分支"],
  "branch.fork": ["Fork this conversation", "派生这场对话"],
  "branch.turn": ["roll back to turn", "回滚到第几轮"],
  "branch.rollback": ["Roll back", "回滚"],
  "branch.hint": ["A fork keeps a second history. A rollback tombstones the relics written after the turn and keeps the room.", "派生保留第二段历史。回滚会为那一轮之后写下的遗物立碑，并保留房间。"],
  "colophon": ["Lares is a local reference gateway. It keeps the contract honest: every memory has a branch, every proactive message has a cost, and nothing is recalled that was never written.", "Lares 是一个本地参考网关。它让契约保持诚实：每一段记忆都有分支，每一条主动消息都有代价，没有被写下的事绝不会被回忆。"],

};

function storedLocale() {
  try {
    const saved = localStorage.getItem(STORE);
    if (LOCALES.includes(saved)) return saved;
  } catch {
    // A blocked store is not an error; fall through to the browser.
  }
  return String(navigator.language || "en").toLowerCase().startsWith("zh") ? "zh" : "en";
}

let locale = storedLocale();
let cache = null;

function entry(key) {
  return DICT[key] || null;
}

export function getLocale() {
  return locale;
}

export function setLocale(next) {
  if (!LOCALES.includes(next) || next === locale) return locale;
  locale = next;
  cache = null;
  try {
    localStorage.setItem(STORE, next);
  } catch {
    // Keep the in-memory choice for this page.
  }
  applyChrome();
  return locale;
}

export function t(key, vars) {
  const value = entry(key);
  let text = value ? value[locale === "zh" ? 1 : 0] : key;
  if (vars) {
    for (const [name, replacement] of Object.entries(vars)) {
      text = text.split(`{${name}}`).join(String(replacement));
    }
  }
  return text;
}

export function plural(count, key) {
  const value = entry(key);
  const raw = value ? value[locale === "zh" ? 1 : 0] : key;
  const side = count === 1 ? 0 : 1;
  const word = raw.includes("|") ? raw.split("|")[side] : raw;
  return `${count} ${word}`;
}

function toDate(value) {
  // created_at is epoch seconds on some routes; treat a small number as s.
  if (typeof value === "number" && Number.isFinite(value) && value < 1e12) {
    return new Date(value * 1000);
  }
  return new Date(value);
}

function formatters() {
  if (!cache) {
    cache = {
      date: new Intl.DateTimeFormat(TAG[locale], { dateStyle: "medium" }),
      stamp: new Intl.DateTimeFormat(TAG[locale], { dateStyle: "medium", timeStyle: "short" }),
      number: new Intl.NumberFormat(TAG[locale]),
    };
  }
  return cache;
}

export function formatDate(value) {
  const parsed = toDate(value);
  return Number.isNaN(parsed.getTime()) ? "—" : formatters().date.format(parsed);
}

export function formatStamp(value) {
  const parsed = toDate(value);
  return Number.isNaN(parsed.getTime()) ? "—" : formatters().stamp.format(parsed);
}

export function formatNumber(value) {
  return Number.isFinite(Number(value)) ? formatters().number.format(Number(value)) : "—";
}

/* The static page carries English fallbacks so a browser without scripts still
   reads; this rewrites every tagged node once the module runs. */
export function applyChrome() {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.lang = TAG[locale];
  document.title = t("app.title");
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-placeholder]")) {
    node.placeholder = t(node.dataset.i18nPlaceholder);
  }
  for (const node of document.querySelectorAll("[data-i18n-label]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nLabel));
  }
  for (const node of document.querySelectorAll("[data-i18n-title]")) {
    node.title = t(node.dataset.i18nTitle);
  }
  for (const button of document.querySelectorAll("[data-locale]")) {
    const active = button.dataset.locale === locale;
    button.setAttribute("aria-pressed", String(active));
    button.classList.toggle("is-active", active);
  }
}

if (typeof document !== "undefined") applyChrome();
