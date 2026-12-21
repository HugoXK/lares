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
  "memory.revisit": ["Talk about this", "接着聊"],
  "memory.prompt": ["I’d like to come back to this: “{body}”", "我想接着聊聊这件事：“{body}”"],
  "memory.undo": ["Undo", "撤销忘记"],
  "memory.expired": ["Undo period ended", "已过撤销期限"],
  "memory.forgotten": ["Forgotten · {when}", "已忘记 · {when}"],
  "home.one": ["1 shared memory", "共同记忆 1 条"],
  "home.meet": ["Start your first conversation together.", "你们的第一段故事，从一句问候开始。"],
  "home.open": ["Visit {name}", "去见{name}"],
  "home.resume": ["Continue with {name}", "和{name}接着聊"],
  "home.count": ["{n} shared memories", "共同记忆 {n} 条"],
  "home.summary": ["Last conversation · {date}", "上次交谈 · {date}"],
  "home.name": ["Sit with {name}.", "和{name}坐坐吧。"],
  "home.welcome": ["Welcome back.", "回来了，"],
  "home.return": ["By the hearth", "炉边 · 私人空间"],
  "home.back": ["Return to the hearth", "回到炉边"],
  "note.done": ["Reply received", "已收到回复"],
  "note.saved": ["Saved · {n}", "已记下 {n} 条记忆"],
  "room.nochat": ["Open a conversation to send your first message.", "开始对话后，就可以发出第一条消息。"],
  "space.logoutfailed": ["Sign-out failed. Please retry.", "退出未完成，请重试。"],
  "profile.canon": ["Character rules", "角色准则"],
  "memory.none": ["No matching memories", "没有匹配的记忆"],
  "memory.search": ["Search memories", "搜索记忆"],
  "panel.memories": ["Shared memories", "共同记忆"],
  "panel.care": ["The hearth", "炉火与问候"],
  "panel.profile": ["Character profile", "家灵档案"],
  "panel.technical": ["Technical details", "技术详情"],
  "panel.back": ["← Back to chat", "← 返回对话"],
  "login.retry": ["Retry", "重新连接"],
  "login.error": ["Cannot verify your session. Check your connection.", "无法确认登录状态，请检查网络后重试。"],
  "login.failed": ["Sign-in did not finish. Please try again.", "未能完成登录，请重试。"],
  "login.hint": ["We use your public GitHub identity. No repository access requested.", "仅使用 GitHub 公开身份，不请求仓库权限。"],
  "login.github": ["Continue with GitHub", "使用 GitHub 登录"],
  "login.body": ["Come back to your Lar. The conversations you started and the memories you kept are here.", "回来坐坐吧。和家灵聊过的事、想要留下的记忆，都在你的私人空间里。"],
  "login.title": ["Come in from the cold.", "炉火还亮着。"],
  "space.planned": ["Planned · not available yet", "后续支持 · 暂未开放"],
  "space.privacy": ["Privacy & data export", "隐私与数据导出"],
  "space.usage": ["Usage & billing", "用量与订阅"],
  "space.members": ["Team spaces & invitations", "团队空间与成员邀请"],
  "space.personal": ["GitHub · Personal space · {tenant}", "GitHub · 私人空间 · {tenant}"],
  "space.localinfo": ["Local gateway · GitHub sign-in has not been configured.", "本地网关 · 尚未配置 GitHub 登录。"],
  "space.logout": ["Sign out", "退出登录"],
  "space.private": ["Private workspace", "私人空间"],
  "space.title": ["Account & workspace", "账户与空间"],
  "space.local": ["Local workspace", "本地空间"],
  "turn.details": ["Turn details", "本轮详情"],
  "room.another": ["New conversation", "新对话"],
  "sol.canon": ["Respect a refusal to try an activity.", "对方拒绝一项活动时，不再劝说。"],
  "luna.canon": ["Never invent a shared memory.", "不虚构共同的回忆。"],
  "fern.canon": ["Always ask before giving advice.", "给建议之前，先问对方是否需要。"],
  "care": ["Hearth", "炉火"],
  "profile": ["Profile", "档案"],
  "sol.personality": ["Playful and curious. Use vivid sensory details and suggest small creative experiments.", "好奇，风趣，善用具体的感官细节，喜欢提出小小的创作实验。"],
  "sol.greeting": ["I’m sketching the sunset. What color was your day?", "我在画晚霞。你今天过得像什么颜色？"],
  "sol.role": ["The wandering artist", "旅行中的画家"],
  "sol.name": ["Sol", "向阳"],
  "luna.personality": ["Reflective and precise. Connect details from earlier stories, but ask when a memory is uncertain.", "沉静，措辞准确。会串起以往故事的细节，不确定的记忆先求证。"],
  "luna.greeting": ["If today were a page in a book, what would you call it?", "如果把今天写成一页书，你想给它起个什么名字？"],
  "luna.role": ["The night archivist", "深夜的档案员"],
  "luna.name": ["Luna", "望舒"],
  "fern.personality": ["Patient and observant. Listen before offering advice. Ask about small changes in daily routines.", "耐心细致，先听，再给建议。喜欢问起日常生活里的小变化。"],
  "fern.greeting": ["I just watered the mint. What’s been on your mind lately?", "刚给薄荷浇了水。最近心里有什么挂念的事吗？"],
  "fern.role": ["The quiet gardener", "安静的园艺师"],
  "fern.name": ["Fern", "青禾"],
  "starters": ["Meet the household spirits", "从一句问候，认识家灵"],
  "room.line": ["come home to.", "慢慢说。"],
  "invite": ["Invite your first Lar", "邀请第一位家灵"],
  "close": ["Close", "关闭"],
  "app.title": ["Lares — the household gods", "Lares — 家灵"],
  "skip": ["Skip to the room", "跳到房间"],
  "lang.label": ["Language", "语言"],
  "theme.day": ["Day", "白昼"],
  "theme.hearth": ["Hearth", "炉火"],
  "theme.named": ["Theme: {name}", "主题：{name}"],
  "motto": ["A companion is a room you keep coming back to.", "陪伴，是一间你会一再回来的房间。"],
  "nav.access": ["Gateway credentials", "网关凭据"],
  "nav.new": ["Invite a Lar", "邀请家灵"],
  "access.title": ["Household access", "家宅访问"],
  "access.body": ["Paste a bearer token if your gateway requires one. It stays in this tab unless you choose to remember it.", "如果网关需要认证，请粘贴访问令牌。默认只在当前标签页保存。"],
  "access.token": ["Bearer token", "Bearer token"],
  "access.use": ["Use token", "使用 token"],
  "access.clear": ["Clear", "清除"],
  "access.remember": ["Remember on this device", "在此设备上记住"],
  "new.kicker": ["Invitation", "邀请家灵"],
  "new.title": ["Who lives here?", "谁会住在这里？"],
  "new.hint": ["Only a name is required. The greeting opens the room. Canon lists the rules this character should always follow.", "只需填写名字。问候语是见面时的第一句话，角色准则是家灵应始终遵守的约定。"],
  "new.name": ["Name", "名字"],
  "new.greeting": ["Greeting", "问候语"],
  "new.description": ["Description", "描述"],
  "new.personality": ["Personality", "性格"],
  "new.system": ["System prompt", "系统提示词"],
  "new.canon": ["Canon, one rule per line", "角色准则，每行一条"],
  "new.name.ph": ["Aurelia", "Aurelia"],
  "new.greeting.ph": ["You're back. The kettle is still warm.", "你回来了。水壶还温着。"],
  "new.description.ph": ["A quiet archivist who remembers what the house was like before.", "一位安静的档案管理员，记得这栋房子从前的样子。"],
  "new.personality.ph": ["Warm, exacting, unhurried.", "温和、精确、不慌不忙。"],
  "new.system.ph": ["You are Aurelia. Speak plainly. Never invent a memory you were not given.", "你是 Aurelia。说话直接。绝不要编造没有给你的记忆。"],
  "new.canon.ph": ["Tea before coffee.\nNever calls the house a project.", "茶在咖啡之前。\n从不把家称作项目。"],
  "edit.toggle": ["Edit Lar", "编辑家灵"],
  "edit.save": ["Save changes", "保存更改"],
  "edit.saving": ["Saving changes…", "正在保存更改…"],
  "edit.saved": ["Changes saved.", "更改已保存。"],
  "edit.structured": ["Structured canon is managed through the API; this editor is read-only.", "结构化 canon 通过 API 管理；此编辑器为只读。"],
  "edit.threshold": ["Drift alarm threshold (0.1–20)", "漂移告警阈值（0.1–20）"],
  "drift.status": ["EWMA {ewma} · samples {samples} · baseline {baseline} · {state}", "EWMA {ewma} · 样本 {samples} · 基线 {baseline} · {state}"],
  "drift.alarm": ["alarm", "告警"],
  "drift.clear": ["in band", "正常"],
  "drift.invalid": ["Threshold must be between 0.1 and 20.", "阈值必须在 0.1 到 20 之间。"],
  "canon.conflict.title": ["Canon conflict", "Canon 冲突"],
  "canon.conflict.detail": ["Two rules contradict each other. Keep one and remove the other.", "两条规则互相矛盾。保留一条，移除另一条。"],
  "canon.conflict.remove": ["Remove line", "移除此行"],
  "canon.conflict.removed": ["Removed {rule}. Review the canon and save again.", "已移除 {rule}。请检查 canon 后再次保存。"],
  "new.submit": ["Invite this Lar", "确认邀请"],
  "shelf.title": ["Your companions", "我的家灵"],
  "shelf.empty": ["The shelf is bare. Invite the first Lar and the house will have someone in it.", "架上还空着。请第一位家灵入住，这间房子就有人了。"],
  "room.kicker": ["Lares · A home for AI companions", "Lares · 家灵居"],
  "room.empty.title": ["A fire to", "围炉坐下，"],
  "room.empty.body": ["Invite an AI companion to the hearth. Talk a little each day, and choose which memories to keep.", "邀请一位 AI 家灵，在炉边聊聊今天。日子久了，你们会有共同的记忆。哪些留下，由你决定。"],
  "room.open": ["Open a conversation", "开始对话"],
  "room.conversation": ["conversation", "对话"],
  "room.branch": ["branch", "分支"],
  "hearth.label": ["Hearth", "炉火"],
  "hearth.fire": ["Affinity", "亲密度"],
  "hearth.affinity": ["affinity", "亲密度"],
  "hearth.meter": ["affinity {pct}", "亲密度 {pct}"],
  "hearth.kicker": ["Preview a check-in", "模拟一次主动问候"],
  "hearth.reason": ["reason", "理由"],
  "hearth.kind.check_in": ["check in", "问候"],
  "hearth.kind.milestone": ["milestone", "里程碑"],
  "hearth.kind.anniversary": ["anniversary", "纪念日"],
  "hearth.consider": ["Preview", "预览判断"],
  "messages.empty": ["Your conversation will appear here.", "你们的对话会出现在这里。"],
  "composer.label": ["Message", "消息"],
  "composer.placeholder": ["Say something to the Lar…", "对家灵说点什么…"],
  "composer.send": ["Send", "发送"],
  "ai.badge": ["AI companion", "AI 陪伴"],
  "ai.badge.title": ["Replies are generated by an AI model, not a human.", "回复由 AI 模型生成，不是真人。"],
  "ai.notice": ["You are talking with an AI character, not a human. Replies are generated by a model, and memories are kept only to keep the room coherent.", "你正在与 AI 角色对话，而不是真人。回复由模型生成；记住的事情只用于保持这间房前后连贯。"],
  "ai.notice.ack": ["I understand", "我知道了"],
  "relic.title": ["Memories", "记忆"],
  "relic.hint": ["Pin what matters. You can correct or forget any memory.", "置顶重要的事，随时修正或忘记。"],
  "relic.branch": ["branch", "分支"],
  "relic.empty": ["Memories appear here as you talk.", "聊过之后，家灵记下的事会出现在这里。"],
  "branch.label": ["Branch controls", "分支控制"],
  "branch.title": ["Branches", "分支"],
  "branch.fork": ["Fork this conversation", "派生这场对话"],
  "branch.turn": ["roll back to turn", "回滚到第几轮"],
  "branch.rollback": ["Roll back", "回滚"],
  "branch.hint": ["Fork to keep a separate history. Rolling back marks memories written after the selected turn as deleted.", "创建分支可以保留另一段对话。回滚会将指定轮次之后写下的记忆标记为已删除。"],
  "colophon": ["Lares  ·  AI companions with memories you can edit or forget.", "Lares 家灵  ·  AI 陪伴，记忆可以修正，也可以遗忘。"],

  "err.token": ["The gateway needs a bearer token.", "网关需要一个 bearer token。"],
  "err.request": ["Request failed ({status})", "请求失败（{status}）"],
  "note.token.stored": ["Token stored for this tab.", "token 已存入当前标签页。"],
  "note.token.cleared": ["Token cleared from this browser.", "token 已从浏览器清除。"],
  "note.name.required": ["A Lar needs a name.", "家灵得有个名字。"],
  "note.lar.setting": ["Making room for the Lar…", "正在为家灵收拾房间…"],
  "note.lar.opened": ["{name} has moved in.", "{name} 住进来了。"],
  "shelf.no.greeting": ["No greeting recorded.", "还没有留下问候。"],
  "shelf.kept": ["kept", "已守护"],
  "canon": ["canon|canon", "条准则"],
  "spec.issue": ["issue|issues", "个问题"],
  "meta.clean": ["Ready", "完整"],
  "meta.canon": ["canon", "准则"],
  "meta.spec": ["spec", "规范"],
  "meta.opened": ["opened", "开启于"],
  "meta.drift": ["drift", "漂移"],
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
  "note.listening": ["Ready to chat", "可以开始聊了"],
  "note.forgetting": ["Forgetting the relic…", "正在忘却这条记忆…"],
  "note.forgotten": ["Relic forgotten. Undo stays available for 24 hours.", "记忆已忘却，24 小时内仍可撤销。"],
  "note.restoring": ["Restoring the relic…", "正在恢复这条记忆…"],
  "note.restored": ["Relic restored.", "记忆已恢复。"],
  "relic": ["relic|relics", "条记忆"],
  "note.used": ["{relics} used", "用了 {relics}"],
  "note.written": ["{n} written", "写下 {n} 条"],
  "note.critic": ["critic {score}", "评审 {score}"],
  "relic.pin": ["pin", "置顶"],
  "relic.unpin": ["unpin", "取消置顶"],
  "relic.correct": ["correct", "修正"],
  "relic.tombstone": ["Forget", "忘记"],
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
  "status.tombstoned": ["tombstoned", "已删除"],
  "status.quarantined": ["quarantined", "已隔离"],
  "turn": ["turn {n}", "第 {n} 轮"],
  "note.pinning": ["Pinning the relic…", "正在置顶记忆…"],
  "note.unpinning": ["Unpinning the relic…", "正在取消置顶…"],
  "note.pinned": ["Pinned. It will not decay.", "已置顶。它不会淡去。"],
  "note.unpinned": ["Unpinned. It may fade again.", "已取消置顶。它可能会再次淡去。"],
  "note.tombstoning": ["Tombstoning the relic…", "正在标记记忆为已删除…"],
  "note.tombstoned": ["Tombstoned. The text stays as a record, but it is no longer recalled.", "已删除。文本作为记录保留，但不会再被回忆。"],
  "note.corrected": ["Relic corrected. The old one is superseded, not erased.", "记忆已修正。旧的那条被取代，而不是被抹去。"],
  "hearth.none": ["No fire lit yet.", "炉火还没点起来。"],
  "hearth.line": ["Level {level} · affinity {affinity} · {interactions}{last}", "等级 {level} · 亲密度 {affinity} · {interactions}{last}"],
  "interaction": ["interaction|interactions", "次互动"],
  "hearth.last": [" · last {date}", " · 最近 {date}"],
  "note.weighing": ["Weighing the interruption…", "正在权衡这次打扰…"],
  "hearth.sent": ["A {kind} would be sent. Utility {utility} clears the bar.", "一条{kind}会被发出。效用 {utility} 越过了门槛。"],
  "hearth.unsent": ["A {kind} stays unsent. Utility {utility} does not justify the interruption.", "一条{kind}暂不发出。效用 {utility} 不足以证明这次打扰值得。"],
  "note.forking": ["Forking the room…", "正在派生房间…"],
  "note.forked": ["Forked. The new branch carries the history and its relics.", "已派生。新分支带着历史和它的记忆。"],
  "note.rolling": ["Rolling back to turn {n}…", "正在回滚到第 {n} 轮…"],
  "note.rolled": ["Rolled back to turn {n}. {relics} tombstoned.", "已回滚到第 {n} 轮。{relics}已标记为删除。"],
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
  "citation.relic": ["Relic cited: {text}", "引用记忆：{text}"],
  "citation.erased": ["erased", "已删除"],
  "citation.corrected": ["corrected since this reply", "自本条回复后已修正"],
  "citation.edit": ["edit this relic", "修正这条记忆"],
  "citation.forget": ["forget this relic", "忘却这条记忆"],
  "citation.save": ["Save", "保存"],
  "citation.busy": ["Waiting for the receipt to refresh — try again in a moment.", "正在刷新回执，请稍后再试。"],
  "citation.terminal": ["This relic is already gone or replaced; the receipt below is the server's answer.", "这条记忆已被删除或被取代，下面的回执以服务端为准。"],
  "citation.forget.confirm": ["Forget this relic?", "忘却这条记忆？"],
  "relic.forget": ["forget", "忘却"],
  "relic.keep": ["keep", "保留"],
  "relic.forget.confirm": ["Forget this relic?", "忘却这条记忆？"],
  "note.citation_forgotten": ["Relic forgotten. Undo stays in the relic panel for 24 hours.", "记忆已忘却，24 小时内可在记忆面板撤销。"],
  "trace.open": ["how this reply was built", "本条回复的构建轨迹"],
  "trace.expired": ["trace expired (retention pruned it)", "轨迹已过期（已按保留策略清理）"],
  "trace.failed": ["trace unavailable", "轨迹暂不可用"],
  "note.relic.missing": ["That relic is not on this branch.", "这条记忆不在当前分支上。"],
  "branch.main": ["Main", "主线"],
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
