/* Runs as a classic blocking script before the stylesheet paints, so a saved
   locale sets <html lang> and rewrites the tagged chrome before the deferred
   module is fetched. The module i18n.js owns runtime switching; this file owns
   the dictionary and the first paint. */
(function () {
  "use strict";

  var STORE = "lares.locale";
  var LOCALES = ["en", "zh"];
  var TAG = { en: "en", zh: "zh-CN" };

  /* One line per string: [English, Chinese]. A value may hold "one|many"; the
     plural helper picks the side, so Chinese only needs the noun once. */
  var DICT = {
  "app.title": ["Lares — the household gods", "Lares — 家灵"],
  "skip": ["Skip to the room", "跳到房间"],
  "lang.label": ["Language", "语言"],
  "theme.day": ["Day", "白昼"],
  "theme.hearth": ["Hearth", "炉火"],
  "theme.named": ["Theme: {name}", "主题：{name}"],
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
  "hearth.meter": ["affinity {pct}", "亲密度 {pct}"],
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

  "err.token": ["The gateway needs a bearer token.", "网关需要一个 bearer token。"],
  "err.request": ["Request failed ({status})", "请求失败（{status}）"],
  "note.token.stored": ["Token stored for this tab.", "token 已存入当前标签页。"],
  "note.token.cleared": ["Token cleared from this browser.", "token 已从浏览器清除。"],
  "note.name.required": ["A Lar needs a name.", "家灵得有个名字。"],
  "note.lar.setting": ["Making room for the Lar…", "正在为家灵收拾房间…"],
  "note.lar.opened": ["{name} has moved in.", "{name} 住进来了。"],
  "shelf.no.greeting": ["No greeting recorded.", "还没有留下问候。"],
  "shelf.kept": ["kept", "已守护"],
  "canon": ["canon|canon", "条 canon"],
  "spec.issue": ["issue|issues", "个问题"],
  "meta.clean": ["clean", "干净"],
  "meta.canon": ["canon", "canon"],
  "meta.spec": ["spec", "规范"],
  "meta.opened": ["opened", "开启于"],
  "meta.id": ["id", "id"],
  "note.room.opening": ["Opening the room…", "正在打开房间…"],
  "note.room.reading": ["Reading the conversation…", "正在读取对话…"],
  "note.room.starting": ["Opening a conversation…", "正在开始对话…"],
  "note.room.open": ["Room open. Say something.", "房间开了。说点什么吧。"],
  "note.room.ready": ["The room is ready. Open the first conversation.", "房间收好了。开始第一场对话吧。"],
  "composer.disabled": ["Open a conversation first.", "先开始一场对话。"],
  "composer.say": ["Say something to {name}…", "对 {name} 说点什么…"],
  "meta.copied": ["carried from a fork", "从一个分支带过来"],
  "meta.screened": ["screened: {action}", "已筛查：{action}"],
  "meta.partial": ["interrupted", "已中断"],
  "screen.block": ["blocked", "已拦下"],
  "screen.support": ["supported", "已接住"],
  "screen.yes": ["screened", "已筛查"],
  "role.you": ["you", "你"],
  "role.lar": ["lar", "家灵"],
  "lar.code": ["lar {id}", "家灵 {id}"],
  "note.listening": ["The Lar is listening…", "家灵在听…"],
  "note.forgetting": ["Forgetting the relic…", "正在忘却这件遗物…"],
  "note.forgotten": ["Relic forgotten. Undo stays available for 24 hours.", "遗物已忘却，24 小时内仍可撤销。"],
  "note.restoring": ["Restoring the relic…", "正在恢复这件遗物…"],
  "note.restored": ["Relic restored.", "遗物已恢复。"],
  "relic": ["relic|relics", "件遗物"],
  "note.used": ["{relics} used", "用了 {relics}"],
  "note.written": ["{n} written", "写下 {n} 条"],
  "note.critic": ["critic {score}", "评审 {score}"],
  "relic.pin": ["pin", "钉住"],
  "relic.unpin": ["unpin", "取消钉住"],
  "relic.correct": ["correct", "修正"],
  "relic.tombstone": ["tombstone", "立碑"],
  "relic.save": ["Save", "保存"],
  "relic.edit.label": ["Corrected memory text", "修正后的记忆文本"],
  "relic.importance": ["importance {pct}", "重要度 {pct}"],
  "memory.fact": ["fact", "事实"],
  "memory.event": ["event", "事件"],
  "memory.preference": ["preference", "偏好"],
  "memory.promise": ["promise", "承诺"],
  "memory.relationship": ["relationship", "关系"],
  "status.active": ["active", "有效"],
  "status.superseded": ["superseded", "已被取代"],
  "status.tombstoned": ["tombstoned", "已立碑"],
  "status.quarantined": ["quarantined", "已隔离"],
  "turn": ["turn {n}", "第 {n} 轮"],
  "note.pinning": ["Pinning the relic…", "正在钉住遗物…"],
  "note.unpinning": ["Unpinning the relic…", "正在取消钉住…"],
  "note.pinned": ["Pinned. It will not decay.", "已钉住。它不会淡去。"],
  "note.unpinned": ["Unpinned. It may fade again.", "已取消钉住。它可能会再次淡去。"],
  "note.tombstoning": ["Tombstoning the relic…", "正在为遗物立碑…"],
  "note.tombstoned": ["Tombstoned. The text stays as a record, but it is no longer recalled.", "已立碑。文本作为记录保留，但不会再被回忆。"],
  "note.corrected": ["Relic corrected. The old one is superseded, not erased.", "遗物已修正。旧的那条被取代，而不是被抹去。"],
  "hearth.none": ["No fire lit yet.", "炉火还没点起来。"],
  "hearth.line": ["Level {level} · affinity {affinity} · {interactions}{last}", "等级 {level} · 亲密度 {affinity} · {interactions}{last}"],
  "interaction": ["interaction|interactions", "次互动"],
  "hearth.last": [" · last {date}", " · 最近 {date}"],
  "note.weighing": ["Weighing the interruption…", "正在权衡这次打扰…"],
  "hearth.sent": ["A {kind} would be sent. Utility {utility} clears the bar.", "一条{kind}会被发出。效用 {utility} 越过了门槛。"],
  "hearth.unsent": ["A {kind} stays unsent. Utility {utility} does not justify the interruption.", "一条{kind}暂不发出。效用 {utility} 不足以证明这次打扰值得。"],
  "note.forking": ["Forking the room…", "正在派生房间…"],
  "note.forked": ["Forked. The new branch carries the history and its relics.", "已派生。新分支带着历史和它的遗物。"],
  "note.rolling": ["Rolling back to turn {n}…", "正在回滚到第 {n} 轮…"],
  "note.rolled": ["Rolled back to turn {n}. {relics} tombstoned.", "已回滚到第 {n} 轮。{relics}被立碑。"],
  "note.replying": ["The Lar is replying…", "家灵正在回复…"],
  "note.regenerating": ["Asking for another reply…", "正在请求另一条回复…"],
  "note.regenerated": ["Regenerated · {summary}", "已重新生成 · {summary}"],
  "error.model_truncated": ["The reply reached its length limit before finishing. The partial answer is kept; regenerate to continue.", "回复在完成前达到了长度上限。已保留部分内容；可重新生成以继续。"],
  "error.stream_incomplete": ["The connection dropped before the reply finished. The partial answer is kept; regenerate to try again.", "回复完成前连接中断了。已保留部分内容；可重新生成再试一次。"],
  "error.model_filtered": ["The provider stopped this reply. Regenerate to try again.", "服务商中止了这条回复。可重新生成再试一次。"],
  "error.upstream": ["The companion could not answer just now. Please try again.", "家灵刚才没能回答。请再试一次。"],
  "turn.regenerate": ["regenerate", "重新生成"],
  "turn.regenerating": ["regenerating…", "正在重新生成…"],
  "claim": ["claim|claims", "条断言"],
  "grounding.grounded": ["grounded · {supported}/{claims} cited", "有据 · 已引用 {supported}/{claims}"],
  "grounding.partial": ["partly grounded · {supported}/{claims} cited", "部分有据 · 已引用 {supported}/{claims}"],
  "grounding.unsupported": ["{claims} uncited", "{claims}未引用"],
  "grounding.none": ["no factual claims", "没有事实性断言"],
  "grounding.unknown": ["grounding unavailable", "无法核对依据"],
  "citation.matched": ["matched terms: {terms}", "命中词：{terms}"],
  "citation.score": ["score {score}", "分数 {score}"],
  "citation.relic": ["Relic cited: {text}", "引用遗物：{text}"],
  "citation.erased": ["erased", "已删除"],
  "citation.corrected": ["corrected since this reply", "自本条回复后已修正"],
  "note.relic.missing": ["That relic is not on this branch.", "这条遗物不在当前分支上。"],
  "branch.main": ["main", "main"],
  "branch.other": ["branch {id}", "分支 {id}"],
  };

  globalThis.LaresI18nData = {
    STORE: STORE,
    LOCALES: LOCALES,
    TAG: TAG,
    DICT: DICT,
  };

  function storedLocale() {
    var saved = null;
    try {
      saved = localStorage.getItem(STORE);
    } catch (error) {
      saved = null;
    }
    if (LOCALES.indexOf(saved) >= 0) return saved;
    var ambient = String(
      (typeof navigator !== "undefined" && navigator.language) || "en",
    ).toLowerCase();
    return ambient.indexOf("zh") === 0 ? "zh" : "en";
  }

  var locale = storedLocale();
  var root = document.documentElement;
  root.lang = TAG[locale];
  root.dataset.locale = locale;

  /* The stylesheet hides the body while this attribute is set. apply() clears
     it once the tagged chrome is rewritten; the timer is only a failsafe, so a
     broken dictionary cannot leave the page invisible. */
  var watchdog = 0;
  function show() {
    delete root.dataset.booting;
    if (watchdog) {
      clearTimeout(watchdog);
      watchdog = 0;
    }
  }

  function text(key, vars) {
    var value = DICT[key];
    var english = value ? value[0] || "" : "";
    var rendered = value ? value[locale === "zh" ? 1 : 0] || english : key;
    if (vars) {
      Object.keys(vars).forEach(function (name) {
        rendered = rendered.split("{" + name + "}").join(String(vars[name]));
      });
    }
    return rendered;
  }

  function apply() {
    document.title = text("app.title");
    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i += 1) {
      nodes[i].textContent = text(nodes[i].dataset.i18n);
    }
    var placeholders = document.querySelectorAll("[data-i18n-placeholder]");
    for (var p = 0; p < placeholders.length; p += 1) {
      placeholders[p].placeholder = text(placeholders[p].dataset.i18nPlaceholder);
    }
    var labels = document.querySelectorAll("[data-i18n-label]");
    for (var l = 0; l < labels.length; l += 1) {
      labels[l].setAttribute("aria-label", text(labels[l].dataset.i18nLabel));
    }
    var titles = document.querySelectorAll("[data-i18n-title]");
    for (var t = 0; t < titles.length; t += 1) {
      titles[t].title = text(titles[t].dataset.i18nTitle);
    }
    var buttons = document.querySelectorAll("[data-locale]");
    for (var b = 0; b < buttons.length; b += 1) {
      var active = buttons[b].dataset.locale === locale;
      buttons[b].setAttribute("aria-pressed", String(active));
      buttons[b].classList.toggle("is-active", active);
    }
    show();
  }

  if (document.readyState === "loading") {
    /* Set synchronously, while this blocking head script runs: the stylesheet
       has not painted the body yet, and the tagged nodes do not exist until
       the parser reaches them. Rewrite them at the first safe moment. */
    root.dataset.booting = "true";
    watchdog = setTimeout(show, 1500);
    document.addEventListener("readystatechange", function () {
      if (document.readyState !== "loading") apply();
    });
    document.addEventListener("DOMContentLoaded", apply);
  } else {
    apply();
  }
})();
