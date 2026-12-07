/* The console is one static page. This module owns the locale: the dictionary,
   the persisted choice, and every date/number formatter. English is the
   fallback; a Chinese page must be Chinese through the chrome and the dates,
   never an English frame around 年月日. */
const DATA = globalThis.LaresI18nData || {};
export const LOCALES = DATA.LOCALES || ["en", "zh"];
const TAG = DATA.TAG || { en: "en", zh: "zh-CN" };
const DICT = DATA.DICT || {};
const STORE = DATA.STORE || "lares.locale";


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

function rendered(value, key) {
  if (!value) return key;
  return value[locale === "zh" ? 1 : 0] || value[0] || key;
}

export function t(key, vars) {
  let text = rendered(entry(key), key);
  if (vars) {
    for (const [name, replacement] of Object.entries(vars)) {
      text = text.split(`{${name}}`).join(String(replacement));
    }
  }
  return text;
}

export function plural(count, key) {
  const raw = rendered(entry(key), key);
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
  root.dataset.locale = locale;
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
