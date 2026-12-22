<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/lares-wordmark-dark.svg">
    <img src="docs/images/lares-wordmark.svg" alt="Lares · 家灵" width="620">
  </picture>
</p>

<h3 align="center">Lares · 家灵</h3>

<p align="center">
  <b>记得你、有自己的生活、始终是她自己。</b><br>
  一个 agent-native 的 AI 陪伴引擎：因果记忆、常驻自我，以及一套尊重用户的主动关怀策略。
</p>

<p align="center">
  <a href="https://github.com/HugoXK/lares/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/HugoXK/lares/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.11-3776AB?logo=python&logoColor=white">
  <img alt="Runtime dependencies" src="https://img.shields.io/badge/runtime%20deps-0-success">
  <img alt="Tests" src="https://img.shields.io/badge/tests-5001-brightgreen">
  <img alt="Coverage" src="https://img.shields.io/badge/coverage-91%25-green">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache_2.0-green"></a>
  <img alt="Status" src="https://img.shields.io/badge/status-v0.2.0-blue">
</p>

<p align="center">
  <a href="README.md">English</a> | 中文 ·
  <a href="docs/ARCHITECTURE.md">文档</a> ·
  <a href="docs/COMPANIONBENCH.md">基准</a>
</p>

---

> **状态：** `v0.2.0`（2026-12-21）。引擎、HTTP 服务、运维 CLI 与参考适配器均已实现并通过测试：**5,001 个测试**、**91% 分支覆盖率**，CompanionBench v0 + v1 及 memory、drift、media、controls、multilingual、adversarial、long-horizon 套件全部通过，`ruff` 干净。下一步是移动客户端、托管产品和基于分类器的安全级联。这是生产形态的参考实现，不是完成态的消费级 App。

Lares 是一个 **agent-native 陪伴引擎**。它让一个角色同时保住三件大多数聊天产品保不住的事：

1. **有因果形状的记忆。** 事实、事件、承诺、纠正都带来源、衰减和分支隔离；回退历史不会泄漏用户没有选择的"未来"。
2. **自己的生活。** 常驻运行时跟踪心情、精力、亲密度；主动策略决定一条消息是否值得打扰。
3. **稳定的自我。** 角色卡编译成可审阅的 `PersonaSpec`，配合确定性评审器，让声音穿过长对话和换模型。

参考内核刻意 **零依赖**，只用 Python 标准库，方便阅读、回放、移植。生产 agent 层围绕 **DeepSeek Harness（`dsh`）** 及其插件生态设计；桥接骨架在 [`plugins/dsh-plugin-lares`](plugins/dsh-plugin-lares)。

## 目录

- [为什么叫 Lares](#为什么叫-lares)
- [它是什么](#它是什么)
- [它不是什么](#它不是什么)
- [功能](#功能)
- [核心概念](#核心概念)
- [工作方式](#工作方式)
- [架构](#架构)
- [快速开始](#快速开始)
- [网页控制台](#网页控制台)
- [命令行](#命令行)
- [配置](#配置)
- [HTTP API](#http-api)
- [记忆模型](#记忆模型)
- [CompanionBench](#companionbench)
- [安全与隐私](#安全与隐私)
- [部署](#部署)
- [开发](#开发)
- [项目结构](#项目结构)
- [文档](#文档)
- [路线图](#路线图)
- [FAQ](#faq)
- [参与贡献](#参与贡献)
- [许可](#许可)
- [构建于](#构建于)
- [相关项目](#相关项目)

## 为什么叫 Lares

古罗马每个家庭都有 **Lares**——守护炉火、家人与记忆的家宅神灵。它们不是战神或财神，而是让一栋房子成为"家"的那种小而本地的存在。

这就是产品命题。大多数 AI 陪伴是 **会话**：打开、遗忘、关闭。Lares 围绕 **存在感** 构建：

> 她记得你的故事。你不在时她有自己的生活。换了模型，她还是她。

这个名字也给了产品一套词汇，而不是一串功能：

| 词 | 含义 |
| --- | --- |
| **Lar** | 一个角色 |
| **Lares** | 你的角色集合 |
| **Lararium** | 角色居住的家/神龛 |
| **Keeper** | 用户，守故事的人 |
| **Relic** | 带来源的记忆 |
| **Canon** | 角色的固定事实 |
| **Hearth** | 主动调度与静默时段 |

## 它是什么

- **一个陪伴引擎**，而不是一段提示词。状态、记忆、人格、主动性、安全是分离且可测试的机制。
- **一份参考实现**，对应 [`docs/DESIGN.md`](docs/DESIGN.md)，核心用标准库写成，便于审计。
- **一座通往 DeepSeek Harness（`dsh`）的桥**：agent loop、模型适配、工具、插件生态在 dsh；Lares 提供陪伴语义。
- **默认本地优先**：无遥测、无隐藏网络调用、不锁定供应商。模型是可选项。
- **一个基准**：CompanionBench v0 每次运行都检查记忆、分支、人格、静默时段和安全门；v1 增加矛盾率、未来泄漏、纠正接受率和主动策略模拟。

## 它不是什么

- **不是模型。** Lares 路由模型，不训练模型。
- **不是角色市场。** 首个产品是精选角色，不是开放 UGC 经济。
- **不是 NSFW 产品。** 默认 `nsfw: false`、年龄门禁，按应用商店标准设计。
- **不是完成态移动 App。** 客户端与 BFF 在路线图上，本仓库从引擎和参考服务开始。
- **不是单一供应商封装。** 模型层是 seam，不是依赖。

## 功能

### 有因果形状的记忆

- **Relic，不是字符串。** 每条记忆都有类型（`fact`、`event`、`preference`、`promise`、`relationship`）、重要度、置信度、来源（turn 与 message）、分支和状态（`active`、`superseded`、`tombstoned`、`quarantined`）。见 [`lares/memory.py`](lares/memory.py)。
- **写入流水线，不是盲插。** 抽取出的候选会去重，矛盾的偏好会被 supersede——"我更喜欢茶"会替换"我更喜欢咖啡"，而不是并存（`plan_writes`）。
- **混合检索。** 相关性结合关键词重叠、CJK 字符 bigram 和可选向量；最终分数再加重要度与近因，并在硬性上下文预算（`max_chars`）内截断。
- **分支隔离。** fork 以 copy-on-write 复制活跃记忆；rollback 将目标 turn 之后写入的记忆全部 tombstone。被放弃的未来不可达，而不是靠提示词藏起来。
- **闲置维护。** 衰减、确定性合并（绝不跨分支）、向量回填和保留期清理可内联或走任务队列。置顶 relic 在内核层跳过衰减。

### 常驻的自我

- **卡片 → spec → 提示词。** SillyTavern V2/V3 与原生角色卡编译为 `PersonaSpec`，包含身份、性格、声音、边界、关系、canon 和示例。提示词分节在字符预算内渲染。
- **确定性评审器。** 回复会针对 OOC 标记、禁忌话题、长度和 canon 引用打分；模型评审器可插入同一端口。
- **版本，而不是编辑。** 每次保存角色卡都按结构化 semver 策略追加一条 `persona_versions`，会话固定在它开始时的版本上。`lares persona diff` 报告两个版本之间改了什么，`lares persona rollback` 以 `rollback:<id>` 来源把旧 spec 追加回来，批量升级先对不匹配的固定版本预览一个签名批次再应用。
- **可度量的声音。** 确定性的七维风格向量针对角色的"已同意示例库"给回复打分。一条被认可的 turn 只有带显式同意标记才会被提升进示例库，注入时最多三条、以分隔的 few-shot 数据呈现、并受渲染 token 上限约束；`lares voice audit` 打印示例库、风格档案和背后的每一次决策。
- **Canon 是可执行的。** 结构化规则编译成带类型的检查，`hard`/`soft` 两种严重级别加每角色策略，`shadow` 让违规只报告不拦截。每个修复候选都记录一条 `canon.evaluate` span；`lares audit persona --turn` 渲染规则、违规与修复，且不含回复正文。
- **人格实验。** 加权、顺序无关的 A/B 分配在会话开始时固定所在组的版本，记录曝光，并按带完整性校验的曝光账本报告每组的产出。
- **有生活的运行时。** `LarState` 跨会话跟踪心情、精力和亲密度，并在交互之间推进（`tick`、`interact`）。

### 有分寸的主动

- **先算效用，再谈数量。** 候选按关系增益和事件价值打分，再减去打扰成本和生成成本。
- **默认需要同意。** opt-in、静默时段、每日上限、最小间隔和阈值都在代码里强制。不会因为模型能生成就发消息。
- **真实的调度器。** `lares schedule` 和持久化 worker 产生主动 tick；决策与结果都会记录，便于审计。

### 安全与隐私

- **生成前门禁。** 年龄、露骨内容、配置话题和自伤在生成前筛查；自伤走支持性回复，绝不 roleplay。
- **生成后筛查。** 助手输出在返回和落库前经过同一套策略。
- **租户隔离与 RBAC。** 会话 claim 携带 `tenant_id` 和 `roles`；跨租户读取返回 `404`，管理端路由要求 `admin` 角色，签发会话必须已有认证主体。普通成员只能为自己的 subject、在自己租户内续签；跨租户或跨用户签发仅限管理员，且会写入审计。
- **DSAR 与保留期。** 按用户导出和硬删除所有表的数据，包括向量；`dsar.erased` 审计事件按设计保留。事件和已完成任务超过可配置保留期后清理。

### 有防剧透守卫的世界知识

- **事实有受众与时间线。** `worlds`、`world_facts`（`public|faction|private|secret`、`valid_from`/`valid_to`）与 `character_knowledge` 在所有适配器上都是 schema v32。角色只有在租户、世界、可见性、时间和显式 `knows` 边全部一致时才能看到一条事实；写入事实不会授予知识，`knows=False` 的行会撤销它而不删除历史。
- **提示词只携带角色可以知道的内容。** 每轮在 `LARES_WORLD_FACT_MAX_TOKENS` 预算内渲染允许的事实，在注入边界重新校验每个候选，并记录一条可以从该轮自身快照重放的 `world_knowledge` 决策。
- **回复会被扫描"不该知道的内容"。** `lares.worldguard` 匹配英文与 CJK 的逐字和转述泄漏。`LARES_WORLD_SPOILER_GUARD` 为 `block`（默认：`422 world_spoiler`，只带事实 id）、`audit` 或 `off`。流式回复在每个 delta 上重新扫描，泄漏在写出剩余回复之前就会被截断。
- **运维可以读取世界。** `lares world show --world <id> [--character] [--as-of]` 打印带可见性、有效期与 `can_know` 结论的事实；`GET /v1/worlds/{worldId}/facts` 对管理会话或 `world:read` key 返回同样的行。

### 记得住的关系

- **三个维度加一份事件日志。** 信任、亲密与张力被限制在 `[0, 1]`，在写入事件的 commit 上打戳，并在显式时钟下确定性衰减。重放的 turn 只算它自己会话内的重放，一对角色的两个会话不会在 turn 3 上相撞。
- **姿态会进入提示词与策略。** 每轮把衰减后的姿态渲染成一段简短的非数值指令，并在 `chat.turn` trace 上记录 `relationship_mode`。主动效用加上已赢得的信任、减去未解决的张力，一对角色的有效阈值由两者共同决定。
- **可审计、可撤销。** `GET /v1/relationships/{id}` 返回存储状态、请求时钟的衰减视图与近期事件。`lares relationships show` 与 `lares audit relationship` 渲染同一历史，重置需要显式 `RESET` 确认加理由。

### 媒体、静态加密与可验证的审计

- **媒体在审核通过前处于隔离。** 上传以 `quarantined` 落库，由 scanner 端口决定，`GET /v1/media/{id}` 在状态变为 `approved` 前返回 `409`。供应商故障或 `unknown` 结论绝不放行，每次审核追加一行 `media_reviews`。
- **载荷可以在静态时封存。** 可选的 `crypto` extra 用租户绑定的 AEAD key 封存存储载荷与 trace span。`lares crypto check` 报告覆盖率，`lares crypto backfill` 封存历史明文行，被篡改或跨租户的 blob 会抛错而不是被解析。
- **审计账本是哈希链。** schema v35 为每个审计事件存一行不可变记录，带全局序列与每租户链，在锁下分配，两次追加不可能分叉。`lares audit verify` 重走一段区间，`lares audit export` 写出按租户过滤的导出，保留期清理绝不触碰这张表。
- **证据包锚定到 commit。** `lares evidence create` 写出签名的 bundle，固定特性、commit、配置哈希与前后指标；`lares evidence verify` 指出不一致的字段。

### 可运维性

- **带燃尽告警的 SLO。** `lares slo report` 和 `lares slo check` 计算 30 天预算，`ops/prometheus/slo.rules.yml` 配了 1 小时快燃与 6 小时慢燃两条规则，资产门禁会在规则引用服务并不发射的计数器时报错。
- **探测、混沌与备份。** `lares probe` 用一个绝不打印的 token 走完整用户路径并在失败步骤非零退出，`lares chaos run` 注入种子化故障，`lares backup snapshot|verify|drill` 把快照恢复到临时数据库来证明可用。
- **密钥、任务与 outbox。** `lares keys` 签发、轮换、吊销并销毁带作用域的 API key，`lares jobs dead|replay` 排空死信队列，`lares events` 与 `lares webhooks` 驱动按租户隔离的 outbox 及其投递。

### 生产形态的服务

- **一份 HTTP 契约。** 健康检查、就绪检查、OpenAPI、Prometheus 指标、游标分页、边界校验、结构化错误和请求 ID。
- **诚实的流式。** SSE 发出 `meta`、`chunk`、`done`；重试只发生在首个 token 之前，回复不会重复。
- **可成长的鉴权。** 静态 bearer token、HMAC 会话，以及可选的 OIDC discovery/JWKS，携带租户与角色 claim。
- **持久化工作。** SQLite/Postgres 任务队列、worker 运行时、主动调度器和幂等写入。
- **适配器，而非假设。** 内存、SQLite、Postgres 仓储共享同一契约；CI 对 `postgres:16` 跑契约测试。
- **默认可运维。** 非 root Docker 镜像、`/data` 卷、healthcheck、JSON 日志、指标、备份和零依赖压测脚本。

### Agent-native 与模型无关

- **给 dsh 的干净 seam。** 方言插件把人格、记忆、工具、主动、审核和回放映射到 DeepSeek Harness 扩展点。
- **默认确定性。** `demo`、`ask`、`bench` 不需要 API key，也不发网络请求。
- **配置后兼容 OpenAI。** 任何 chat-completions 端点都可接入（DeepSeek、vLLM、Ollama）；内置重试和备用供应商。
- **向量是可选项。** 确定性签名哈希嵌入器离线运行；OpenAI 兼容 `/embeddings` 端点可升级检索。Provider 出错时退回关键词打分，而不是让整轮失败。

### 一览

| 指标 | 数值 |
| --- | --- |
| 运行时依赖 | 0（仅标准库）；`postgres`、`crypto`、`oidc`、`dev` 为可选 extras |
| 测试套件 | 5,001 个测试；无 Postgres 数据库或可选 extra 时跳过 298 个 |
| 覆盖率 | `lares` 上 91% 分支覆盖率（门槛 80%） |
| Schema | SQLite 与 Postgres 都是 v41，走同一套只前进、带校验和的迁移注册表 |
| HTTP API | 71 条路径上的 80 个操作，生成到 [`docs/reference/API.md`](docs/reference/API.md) 与 Python SDK |
| 命令行 | 39 个顶层命令（含子命令共 131 条命令路径），生成到 [`docs/reference/CLI.md`](docs/reference/CLI.md) |
| CompanionBench | v0 + v1 通过，另有 memory、drift、media、controls、multilingual、adversarial、long-horizon 套件 |
| Lint | `ruff check .` 干净 |

## 核心概念

### Relic：带来源的记忆

记忆不是向量库里的一段字符串。它有：

- **类型** —— `fact`、`event`、`preference`、`promise`、`relationship`；
- **重要度** 与 **置信度**；
- **来源** —— 产生它的 turn 和 message；
- **分支** —— 它所属的时间线；
- **状态** —— `active`、`superseded`、`tombstoned` 或 `quarantined`。来自不可信来源（`imported`、`external`）的 relic 以 `quarantined` 写入：保存待审、不参与检索，直到有人显式 release。

检索使用混合分数：

```text
relevance = 0.5 × 关键词或 bigram 重叠
          + 0.5 × cosine(query, relic)        # 仅当向量存在

score     = (0.60 × relevance
          + 0.25 × importance
          + 0.15 × recency) × trust_factor

trust_factor = min(1, 信任层得分 / 0.8)   # extracted 为基准
```

检索会执行 **上下文预算**（`max_chars`），并 touch 返回的记忆，让近因反映"被使用"而不是"存在过"。

### 分支：不泄漏未来

用户重新生成回复或编辑历史时，产品不能带着一个不再发生的未来继续走。Lares 把活跃记忆 fork 到子分支（copy-on-write），并把 rollback turn 之后写入的记忆 tombstone。原分支不受影响，向量也会随 relic 复制。

### Canon：人格一致性

角色卡编译为 `PersonaSpec`，包含 `identity`、`traits`、`voice`、`boundaries`、`relationships`、`canon` 和 `examples`。spec 在字符预算内渲染提示词分节。确定性评审器针对 OOC 标记、禁忌话题、长度和 canon 关键词打分。参考评审器刻意做小；模型评审器插在同一 seam。

### Hearth：有良知的主动

一个会先发消息的角色必须理解打扰的代价。策略按下面的公式给候选打分：

```text
utility = 1.0 × relationship_gain
        + 1.0 × event_value
        - 1.5 × interruption_cost
        - 0.5 × cost
```

然后强制 **opt-in**、**静默时段**、**每日上限**、**最小间隔** 和 **阈值**。

## 工作方式

```mermaid
sequenceDiagram
    participant K as Keeper
    participant A as App / BFF
    participant E as Lares engine
    participant D as DeepSeek Harness
    K->>A: 发送消息
    A->>E: retrieve(query, branch, budget)
    E-->>A: 排序后的 relics（touch + 预算）
    A->>D: persona + relics + message
    D-->>A: 流式角色回复
    A->>E: 异步抽取 + 写入（source_turn）
    E-->>A: 带来源的 relic
    Note over E: 闲置 → 衰减、合并、调度
```

最重要的切分是 **聊天路径 vs. agent 路径**：

- **聊天路径** 低延迟：筛查、检索、组装、流式。它不跑工具循环。
- **agent 路径** 异步：记忆抽取、写入对账、合并、主动调度、审核和评估。它永远不阻塞首个 token。

## 架构

```mermaid
flowchart TB
    subgraph Client
        APP[Lares app<br/>Flutter / Web]
    end
    subgraph Product
        BFF[API / BFF]
        ADMIN[Admin + moderation]
    end
    subgraph Engine
        PERSONA[Persona compiler + critic]
        MEMORY[Causal memory + branches]
        PROACTIVE[Proactive runtime]
        SAFETY[Safety gate]
    end
    subgraph Agent
        DSH[DeepSeek Harness<br/>agent loop + plugins]
        LLM[Model router]
        VOICE[TTS / ASR]
    end
    DATA[(Postgres + pgvector)]
    APP --> BFF
    BFF --> PERSONA
    BFF --> MEMORY
    BFF --> PROACTIVE
    BFF --> SAFETY
    BFF --> DSH
    DSH --> LLM
    DSH --> VOICE
    MEMORY --> DATA
    PERSONA --> DATA
    ADMIN --> BFF
```

| 层 | 参考内核（本仓库） | 生产目标 |
| --- | --- | --- |
| 客户端 | CLI | Flutter（iOS/Android）+ Next.js（Web） |
| API | 进程内 | NestJS BFF、鉴权、计费、推送 |
| 人格 | `lares/persona.py` | 同一契约，模型侧评审 |
| 记忆 | SQLite + 混合打分 | Postgres + pgvector + 图边 |
| 主动 | 效用 + 静默时段 | 调度器 + 推送 + 反馈闭环 |
| 安全 | 确定性基线 | 分类器级联 + 策略引擎 |
| Agent | 插件骨架 | DeepSeek Harness（`dsh`）headless |
| 模型 | 确定性 / OpenAI 兼容 | DeepSeek + roleplay 模型路由 |
| 语音 | 无 | 云 TTS/ASR（ElevenLabs/Azure/Volcano） |

详细设计见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、记忆见
[`docs/MEMORY.md`](docs/MEMORY.md)、人格见 [`docs/PERSONA.md`](docs/PERSONA.md)、
主动见 [`docs/PROACTIVITY.md`](docs/PROACTIVITY.md)、安全见
[`docs/SAFETY.md`](docs/SAFETY.md)。

## 快速开始

要求：**Python 3.11+**。无第三方运行时依赖。

```bash
git clone https://github.com/HugoXK/lares.git
cd lares

python3 -m lares demo
python3 -m lares ask "Do you remember Miso?"
python3 -m lares bench
make test
```

`demo` 跑完整的参考流程：编译角色卡、检索记忆、组装有记忆依据的草稿、评审、选择主动候选，并推进 Lar 状态。全部确定性、离线。

安装 `lares` 命令：

```bash
python3 -m pip install -e .
lares demo
lares serve --port 8787
```

不安装直接启动 HTTP 服务：

```bash
LARES_DATABASE_URL=memory python3 -m lares serve --port 8787
curl -s http://127.0.0.1:8787/health
```

### Docker

```bash
docker compose up --build
# http://localhost:8787/health
```

镜像以非 root 用户运行，数据写入 `/data`，并对 `/health` 做健康检查。

### Postgres

```bash
python3 -m pip install -e ".[postgres]"
export LARES_DATABASE_URL=postgresql://lares:lares@127.0.0.1:5432/lares
python3 -m lares db migrate
python3 -m lares serve --port 8787
```

或使用内置 profile：

```bash
docker compose --profile postgres up
```

### 接入模型

默认使用确定性网关。把 Lares 指向任意 OpenAI 兼容 chat-completions 端点即可生成真实文本：

```bash
LARES_MODEL_BASE_URL=https://api.deepseek.com/v1 \
LARES_MODEL_API_KEY=... \
LARES_MODEL_NAME=deepseek-chat \
python3 -m lares serve --port 8787
```

重试、备用供应商和向量另行配置，见 [配置](#配置)。

## 网页控制台

`lares/web/` 是一个无需构建的控制台，由服务本身提供：

```bash
python3 -m lares serve --port 8787
# 打开 http://127.0.0.1:8787/
```

首次进入炉边，可以自己定义家灵，也可以修改预设角色后邀请。点击页眉的 Lares
回到炉边。当前标签页会按私人空间记住最近打开的角色和对话标识。首页仅显示
交谈时间和记忆数。打开房间后，可在记忆中搜索、置顶、修正或确认忘记，24 小时内
可撤销忘记。“接着聊”把当前分支的记忆追加到草稿，发送前可以修改。炉火面板用于
预览主动问候决策。中英文和昼夜配色可随时切换。

### GitHub 私人空间

**开启 GitHub 登录即开放注册。** 所有能访问站点的 GitHub 账号都可以创建私人空间并消耗模型预算。
如需限制注册，请先在网关控制访问范围。回调地址使用小写主机名并省略默认端口。

在 GitHub 创建 OAuth App，回调地址填写 `https://你的域名/auth/github/callback`。
向服务进程注入以下环境变量，重启服务。不要将密钥放进前端或提交到仓库。

- `LARES_GITHUB_ORIGIN` 填写浏览器访问的 HTTPS 源，不含路径。本机可用
  `http://127.0.0.1:8787`，回调地址也必须匹配。
- `LARES_GITHUB_CLIENT_ID` 和 `LARES_GITHUB_CLIENT_SECRET` 来自 OAuth App。
- `LARES_AUTH_SECRET` 使用独立的高熵随机密钥，至少 32 个字符。

每个 GitHub 数字 ID 对应一个独立的 `gh_<id>` 租户和普通成员。为此保留该租户前缀。
登录不请求仓库权限。当前登录会话仅存于单个服务进程，8 小时后失效，重启后需要
重新登录。多副本上线前需接入共享会话存储。反向代理应保留 Origin、Cookie 和
X-Lares-Session，关闭回调查询串日志和私人响应缓存，不要注入共享管理员令牌。
未配置 GitHub 时保留本地网关模式，默认本机演示不提供访客隔离。

## 命令行

| 命令 | 作用 |
| --- | --- |
| `lares demo` | 端到端参考流程，不需要模型 |
| `lares ask "<query>"` | 显示一个查询会拿到的 relics 和草稿 |
| `lares bench [--suite <name>]` | CompanionBench v0 + v1，或单个套件（`memory`、`drift`、`media`、`controls`、`multilingual`、`adversarial`、`long-horizon`）；回归时非零退出 |
| `lares serve` | 启动 HTTP API（默认 SQLite、默认 loopback） |
| `lares mcp serve --stdio` | 以换行分隔的 JSON-RPC 2.0 服务 MCP 客户端 |
| `lares schedule --once` / `--interval 300` | 跑一次主动调度，或让调度器常驻 |
| `lares proactive audit` | 每个主动候选为何被发送或被抑制 |
| `lares worker --interval 5` | 处理持久化任务（抽取、维护） |
| `lares maintain` | 衰减、合并、向量回填、保留期清理 |
| `lares doctor` | 九项隔离健康检查；任一失败即退出 1 |
| `lares probe` | 用一轮合成对话检验已部署的服务 |
| `lares model check` | 用一次极小调用探测已配置的供应商 |
| `lares embeddings verify` | ANN top-k 对照精确向量扫描 |
| `lares db check\|plan\|migrate\|repair\|reindex` | schema 事实、待迁移步骤、迁移、漂移修复、重嵌入 |
| `lares backup snapshot\|prune\|verify\|drill` | 一致性快照、清理无引用 blob、恢复验证、计时演练报告 |
| `lares slo report\|check` | 每个 SLI 的预算消耗与燃尽率；燃尽超标时失败 |
| `lares chaos run` | 运行种子化故障场景并报告其不变量 |
| `lares keys create\|list\|rotate\|revoke\|check\|shred` | 带作用域的 API key，以及租户加密密钥的检查与销毁 |
| `lares crypto check\|backfill\|rekey\|rotate` | 封存覆盖率、历史行回填、重封存与密钥轮换——绝不做解密 |
| `lares persona check\|diff\|rollback` | canon/voice/长度漂移、版本 diff、只追加的回滚 |
| `lares character lint\|diff\|import` | 离线校验、diff 与导入角色卡 |
| `lares voice profile\|exemplars\|promote\|audit` | 风格向量、已同意示例、提升，以及背后的每次决策 |
| `lares world show` | 一个世界、它的事实，以及谁可以知道 |
| `lares lore test\|export\|import` | lorebook 激活轨迹与可移植 lore，离线 |
| `lares relationships show` | 一对角色的状态、衰减维度与近期事件 |
| `lares memory undo\|bulk\|why\|shares` | 撤销写入、签名批量改写/删除、relic 来源、relic 共享 |
| `lares usage report\|export\|reconcile\|price` | 账本汇总、Stripe 导出、发票对账、价格卡 |
| `lares events list\|dlq\|dispatch\|replay` | 按租户隔离的 outbox、死信与重放 |
| `lares webhooks list\|replay` | 端点、投递计数、DLQ 深度与重发 |
| `lares jobs dead\|replay` | 死信任务，以及把它们放回队列 |
| `lares crisis list\|acknowledge` | 打开的危机升级，以及标记人工已处理 |
| `lares compliance build\|verify` | 签名的安全策略证据包 |
| `lares evidence create\|verify` | 固定特性、commit、配置哈希与前后指标的签名包 |
| `lares episodes list\|rebuild` | 确定性 episode 边界，以及重链接 relics |
| `lares eval registry` | 每个门禁套件：fixture 哈希、阈值、最近值 |
| `lares drift report` | 风格特征、基线、z 分数、EWMA 与告警 |
| `lares replay show\|diff\|run\|bundle\|verify` | 存储的 turn 记录、其 diff、一次重跑与签名包 |
| `lares trace show <conversation>:<turn>` | 单轮的脱敏溯源 span |
| `lares audit <子命令>` | 20 个运维审计——usage、traces、PII、retrieval、turn、persona、cache、replay、tools、memory、relationship、media、embeddings、MCP、jobs、webhooks、writes——加上 `verify`、`export` 与 `decisions` |

`make help` 列出全部目标；`make ci` 运行 lint、测试、CompanionBench 和覆盖率门槛。全部 131 条命令路径连同其参数，由解析器生成到 [`docs/reference/CLI.md`](docs/reference/CLI.md)。

## 配置

所有配置都是带安全默认值的环境变量。服务默认只监听 loopback，只有设置 `LARES_MODEL_BASE_URL` 后才会访问模型供应商。常用设置的注释模板见 [`.env.example`](.env.example)；主要部署设置——鉴权、模型、向量、记忆与维护、世界、媒体、封存与花费——连同其默认值与失败方式，都列在 [`docs/OPERATIONS.md`](docs/OPERATIONS.md#configuration) 的配置表里。

### 核心

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LARES_HOST` | `127.0.0.1` | 绑定地址；非 loopback 主机需要鉴权或 `--allow-unauthenticated-public` |
| `LARES_PORT` | `8787` | 绑定端口 |
| `LARES_DATABASE_URL` | `sqlite:///lares.db` | `memory`、路径、`sqlite:///path` 或 `postgresql://...` |
| `LARES_LOG_LEVEL` | `INFO` | 日志级别 |
| `LARES_LOG_JSON` | `true` | 结构化 JSON 日志 |
| `LARES_ALLOWED_ORIGINS` | 空 | 逗号分隔的 CORS 源；`*` 允许全部 |
| `LARES_MODE` | `single-writer` | `/ready` 报告的写入模式；`distributed` 需要别的进程能访问的仓储 |

### 鉴权、租户与边缘

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LARES_TOKEN` | 未设置 | 静态 bearer token（admin principal） |
| `LARES_AUTH_SECRET` | 未设置 | 签名会话的 HMAC 密钥 |
| `LARES_RATE_LIMIT_PER_MINUTE` | `120` | 每 key 速率；`0` 关闭 |
| `LARES_RATE_LIMIT_BURST` | `40` | 令牌桶突发 |
| `LARES_MAX_BODY_BYTES` | `1000000` | 请求体上限 |
| `LARES_IDEMPOTENCY_TTL` | `86400` | 幂等 key 生命周期（秒） |
| `LARES_OIDC_ISSUER` | 未设置 | OIDC issuer；配合 `_AUDIENCE` 启用 JWT 鉴权 |
| `LARES_OIDC_AUDIENCE` | 未设置 | 期望的 `aud` |
| `LARES_OIDC_JWKS_URL` | 未设置 | JWKS 端点（或用 discovery） |
| `LARES_OIDC_DISCOVERY_URL` | 未设置 | OIDC discovery 文档 |
| `LARES_OIDC_INSECURE_HTTP` | `false` | 允许只解析到 loopback 或私网地址的明文 `http` JWKS 端点（本地开发）；link-local、公网、`file:` 与 `data:` 仍然被拒绝 |
| `LARES_OIDC_TENANT_CLAIM` | `tenant_id` | 租户 claim |
| `LARES_OIDC_ROLES_CLAIM` | `roles` | RBAC claim |
| `LARES_STRIPE_WEBHOOK_SECRET` | 未设置 | 校验 Stripe webhook 签名 |
| `LARES_WEBHOOK_TOLERANCE` | `300` | webhook 时间戳容差（秒） |

### 模型与向量

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LARES_MODEL_BASE_URL` | 未设置 | OpenAI 兼容 base URL |
| `LARES_MODEL_API_KEY` | 未设置 | 模型 API key |
| `LARES_MODEL_NAME` | `deepseek-chat` | 模型 id |
| `LARES_MODEL_TIMEOUT` | `30` | 请求超时（秒） |
| `LARES_MODEL_MAX_TOKENS` | `2048` | 输出预算；被截断的回复以 `model_truncated` 失败 |
| `LARES_MODEL_CONTINUATIONS` | `0` | 为截断回复补全的额外调用次数（`0..8`），需显式开启 |
| `LARES_MODEL_REQUIRED` | `false` | `1` 表示没有供应商就拒绝启动，而不是服务 demo 回复 |
| `LARES_MODEL_RETRIES` | `2` | 上游瞬时失败重试次数 |
| `LARES_MODEL_RETRY_BACKOFF` | `0.2` | 指数退避基数（秒） |
| `LARES_MODEL_FALLBACK_BASE_URL` | 未设置 | 备用供应商 base URL |
| `LARES_MODEL_FALLBACK_API_KEY` | 未设置 | 备用供应商 key |
| `LARES_MODEL_FALLBACK_NAME` | 未设置 | 备用模型 id |
| `LARES_STREAM_INCLUDE_USAGE` | `true` | 流式请求返回最终 usage 块 |
| `LARES_OPENAI_MODELS` | `{}` | 把 OpenAI 模型名映射到角色 id 的 JSON 对象 |
| `LARES_USAGE_LEDGER` | `false` | 每次供应商调用记一行 usage/成本 |
| `LARES_EMBEDDING_BASE_URL` | 未设置 | OpenAI 兼容 embeddings 端点 |
| `LARES_EMBEDDING_API_KEY` | 未设置 | embeddings API key |
| `LARES_EMBEDDING_MODEL` | 未设置 | embeddings 模型 id |
| `LARES_EMBEDDING_DIM` | `256` | 确定性嵌入器维度 |
| `LARES_EMBEDDING_TIMEOUT` | `5` | embeddings 超时（秒） |
| `LARES_EMBEDDING_HNSW_M` | `16` | pgvector HNSW 构建参数 `m`（2..100，用于 `db reindex --index`） |
| `LARES_EMBEDDING_HNSW_EF_CONSTRUCTION` | `64` | pgvector HNSW 构建参数 `ef_construction`（4..1000） |
| `LARES_EMBEDDING_HNSW_EF_SEARCH` | `40` | 每次查询的 pgvector `hnsw.ef_search` |

### 记忆与维护

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LARES_ASYNC_EXTRACTION` | `false` | 抽取走后台 worker |
| `LARES_TRACE_ENABLED` | `true` | 写入有界的本地轮次溯源链路 |
| `LARES_OTLP_ENDPOINT` | 未设置 | 将链路镜像到 OTLP/HTTP collector |
| `LARES_TRACE_SAMPLE_RATE` | `1.0` | 导出采样率；错误与慢 span 始终导出 |
| `LARES_TRACE_REDACT_PATTERNS` | 未设置 | span 属性的额外 PII 正则 |
| `LARES_HISTORY_MAX_CHARS` | `2400` | 对话历史预算 |
| `LARES_VOICE_EXEMPLAR_CHARACTERS` | 未设置 | 提示词注入 voice 示例需要经过评审的角色 id；为空则只用提示词 |
| `LARES_VOICE_EXEMPLAR_MAX_TOKENS` | `256` | 单轮渲染的示例块 token 上限 |
| `LARES_MAINTENANCE_INTERVAL` | `21600` | 周期维护间隔（秒） |
| `LARES_CONSOLIDATION_MIN_AGE_DAYS` | `14` | 合并前最短 relic 年龄 |
| `LARES_RETENTION_DAYS` | `90` | 清理过期事件/任务；`0` 关闭 |

### 世界、媒体、封存与花费

| 变量 | 默认值 | 含义 |
| --- | --- | --- |
| `LARES_WORLD_FACT_MAX_TOKENS` | `512` | 单轮世界知识分节的 token 预算；`0` 关闭该分节 |
| `LARES_WORLD_SPOILER_GUARD` | `block` | `block` 扣下说了角色不该知道的事实（`422 world_spoiler`，只带事实 id）；`audit` 记录决策并放行；`off` 不扫描 |
| `LARES_WORLD_SPOILER_MAX_FACTS` | `500` | 单次回复扫描的隐藏事实上限；截断会被记录，绝不静默 |
| `LARES_AT_REST` | `off` | `seal` 在仓储边界封存存储载荷与 trace span |
| `LARES_CIPHER` / `LARES_KEY_DIR` | `dev` / 未设置 | `aead` 选择租户绑定的 AEAD 加密器并要求每租户一个密钥文件的目录；仅做框架的 `dev` 适配器拒绝封存 |
| `LARES_MEDIA_MAX_BYTES` / `LARES_MEDIA_RETENTION_DAYS` | `26214400` / `30` | 上传大小上限与隔离/已批准媒体的保留期 |
| `LARES_BUDGET_MODE` | `off` | `observe` 只度量超额轮次；`reject` 在限额处返回 `402` |
| `LARES_BUDGET_TENANT_MICROS` / `LARES_BUDGET_CHARACTER_MICROS` | `0` | 按 `LARES_BUDGET_PERIOD`（`month`）的花费上限（整数微元）；`0` 关闭 |
| `LARES_PG_POOL_MODE` / `LARES_PG_POOL_SIZE` / `LARES_PG_POOL_TIMEOUT` | `session` / `5` / `5` | 有界 Postgres 连接池；`transaction` 面向事务级 pooler，其他取值被拒绝 |
| `LARES_TOOL_WRITES_PER_TURN` | `3` | 单轮接受的 agent 工具记忆写入数；`0` 关闭工具写入 |
| `LARES_STREAM_REPLAY_TTL` / `LARES_STREAM_REPLAY_MAX_TURNS` / `LARES_STREAM_REPLAY_MAX_FRAMES` | `300` / `64` / `1024` | SSE 轮次可重放的时长与保留量 |
| `LARES_SCOPE_WEIGHTS` / `LARES_RERANK` / `LARES_MMR_LAMBDA` | 未设置 / `off` / 未设置 | 检索塑形：按 scope 的权重、对融合头部的词法重排、以及相关性/多样性权衡 |
| `LARES_EMBEDDING_HNSW_EF_SEARCH_MAX` | `200` | `embeddings verify --adaptive` 自适应 `ef_search` 的上限 |
| `LARES_OIDC_ALGORITHMS` / `LARES_OIDC_DEFAULT_TENANT` / `LARES_OIDC_DEFAULT_ROLES` / `LARES_OIDC_TIMEOUT` | `RS256` / `default` / `member` / `5` | 接受的 JWT 算法、claim 缺失时的回填值，以及 discovery/JWKS 超时 |

> 当 `LARES_TOKEN` 与 `LARES_AUTH_SECRET` 都未设置时，**鉴权是关闭的**。此时 `lares serve` 拒绝绑定非 loopback 主机（包括 `0.0.0.0`、`::` 或解析为空的主机）：那会让 `/v1/dsar/{user_id}/export|erase` 在无凭据下对任意 `user_id` 开放。请设置 `--token`/`LARES_TOKEN`/`LARES_AUTH_SECRET`，或用 `--allow-unauthenticated-public` 显式接受该暴露（启动时会打印一行警告，指名主机与开放的端点）。

## HTTP API

`lares serve` 用一份 HTTP 契约暴露引擎。它零依赖、默认 SQLite、默认绑定 loopback，内置可选鉴权、限流、幂等、SSE 和 Prometheus 指标。

绑定主机按解析出的地址判断，而不是按写法：只有所有地址都落在 `127.0.0.0/8` 的主机才算 loopback（`::ffff:127.0.0.1` 会归一化为 `127.0.0.1`），所以 `localhost` 是 loopback，而解析到本机之外的名字不是。解析为空的主机在解析前即被拒绝，解析失败一律 fail closed。IPv6 绑定尚未支持（`address_family` 保持 `AF_INET`）：纯 IPv6 主机会被显式拒绝并返回 rc 2 与指名消息，而不是抛出 socket 堆栈。

```bash
curl -s http://127.0.0.1:8787/health

curl -s -X POST http://127.0.0.1:8787/v1/characters \
  -H 'Content-Type: application/json' \
  -d '{"name":"Aurelia","description":"A quiet archivist.","greeting":"You are back."}'

curl -s -X POST http://127.0.0.1:8787/v1/conversations \
  -H 'Content-Type: application/json' \
  -d '{"character_id":"lar_..."}'

curl -s -X POST http://127.0.0.1:8787/v1/conversations/conv_.../messages \
  -H 'Content-Type: application/json' \
  -d '{"text":"I prefer tea over coffee."}'
```

### 系统与鉴权

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 存活、版本、计数 |
| GET | `/ready` | 就绪（仓储检查） |
| GET | `/metrics` | Prometheus 文本 |
| GET | `/openapi.json` | OpenAPI 3 文档 |
| POST | `/v1/auth/session` | 用已认证主体换取 HMAC 会话 token |
| GET | `/v1/auth/me` | 当前 principal（租户、角色） |
| GET | `/v1/admin/stats` | 仅管理端的仓储统计 |

### 角色与会话

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET / POST | `/v1/characters` | 列出或创建 Lar（原生卡或 `card`） |
| GET | `/v1/characters/:id` | 角色摘要 |
| GET / POST | `/v1/conversations` | 列出或开始会话 |
| GET | `/v1/conversations/:id` | 会话摘要 |
| GET / POST | `/v1/conversations/:id/messages` | 历史，或有记忆依据的回复 + 抽取 |
| POST | `/v1/conversations/:id/regenerate` | 重新生成最后一条助手回复 |
| POST | `/v1/conversations/:id/branch` | fork 分支（copy-on-write） |
| POST | `/v1/conversations/:id/rollback` | 回滚到某个 turn（tombstone） |

### 记忆与主动

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/v1/characters/:id/memories` | relics；`branch=`、`status=all` |
| PATCH | `/v1/memories/:id` | 纠正 relic（supersede） |
| DELETE | `/v1/memories/:id` | tombstone relic |
| POST | `/v1/memories/:id/pin` | 置顶 relic；置顶后不衰减 |
| POST | `/v1/memories/:id/unpin` | 取消置顶 |
| POST | `/v1/memories/bulk/preview` | 预览按显式 id 的批量改写/删除，签发确认令牌 |
| PATCH / DELETE | `/v1/memories/bulk` | 执行已确认的批量操作；删除返回撤销令牌 |
| POST | `/v1/memories/forget-topic/preview` | 预览按主题聚类将要删除的 relics |
| POST | `/v1/memories/forget-topic` | 只删除已确认的主题聚类 |
| POST | `/v1/memories/undo` | 24 小时内撤销软删除 |
| GET / POST | `/v1/memories/do-not-remember` | 列出或添加写入准入规则 |
| DELETE | `/v1/memories/do-not-remember/:patternId` | 删除规则 |
| GET | `/v1/relationships/:characterId` | 状态、衰减视图与近期事件（`user_id=`、`limit=`） |
| POST | `/v1/proactive/decide` | 运行主动策略 |
| GET | `/v1/proactive` | 主动决策历史 |
| GET | `/v1/events` | 生活日志事件（`session_id`、`limit`） |

### 计费、审核与合规

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/billing/subscribe` | 设置订阅 + 账本条目 |
| POST | `/v1/billing/coins` | 记录金币购买 |
| GET | `/v1/billing/subscription/:userId` | 订阅 + 交易 |
| POST | `/v1/moderation/report` | 举报内容 |
| POST | `/v1/moderation/block` | 拉黑用户/目标 |
| GET | `/v1/moderation/logs` | 审核日志（`limit`） |
| GET | `/v1/dsar/:userId/export` | 导出用户全部数据（owner/admin） |
| POST | `/v1/dsar/:userId/erase` | 硬删除用户全部数据（owner/admin） |
| POST | `/v1/maintenance/run` | 执行一次衰减 + 合并（admin） |
| POST | `/v1/maintenance/schedule` | 把维护任务入队（admin） |

### Agent 工具、世界、媒体与管理

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/v1/retrieve` | 为 agent 调用方排序 relic（dsh 插件的 `relic_search`） |
| POST | `/v1/tools/memory/search\|write\|correct\|forget` | MCP 或 agent 调用方使用的记忆工具，各带自己的 span |
| POST | `/v1/tools/approvals/:id` | 处理一次记忆工具审批 |
| POST | `/v1/safety/screen` | 按当前策略筛查文本 |
| POST | `/v1/chat/completions` | 同一引擎上的 OpenAI 兼容补全 |
| POST | `/v1/scenes/:sceneId/turns` | 运行一轮场景对话 |
| GET | `/v1/worlds/:worldId/facts` | 调用方租户的整个世界事实（运维读取） |
| POST | `/v1/characters/:id/memories` | 带 turn 来源写入一条 relic（缺 `source_turn_id` 返回 `400`） |
| PATCH | `/v1/characters/:id` | 编辑一个 Lar |
| POST | `/v1/characters/:id/persona/upgrade` | 预览或应用一次批量人格升级 |
| GET / POST | `/v1/characters/:id/experiments` | 列出或定义人格实验 |
| GET | `/v1/characters/:id/experiments/:name/exposures` | 一个实验记录的曝光 |
| POST | `/v1/conversations/:id/persona` | 切换会话固定的人格版本 |
| GET | `/v1/memories/:id/provenance` | 把 relic 追溯到产生它的 turn |
| GET | `/v1/turns/:turnId/trace` | 单轮的本地溯源链路 |
| GET | `/v1/turns/:turnId/retrieval` | 单轮背后的检索快照 |
| POST | `/v1/media` | 上传媒体进入隔离区 |
| GET | `/v1/media/reviews` | 等待审核的隔离资产 |
| POST | `/v1/media/reviews/:assetId` | 批准或拒绝一件隔离资产 |
| GET | `/v1/media/:assetId` | 已批准的媒体字节；审核前返回 `409` |
| GET | `/v1/admin/tenants` | 管理员可见的租户（`/v1/admin/tenants/:tenantId` 为单个摘要） |
| GET | `/v1/admin/jobs` | 排队与死信任务（`/v1/admin/jobs/:jobId` 为单个） |
| POST | `/v1/admin/jobs/:jobId/replay` | 重放一个死信任务 |
| GET | `/v1/admin/moderation` | 审核日志 |
| POST | `/v1/admin/moderation/:contentId/resolve` | 以终局决定关闭一条审核项 |
| GET | `/v1/admin/audit` | 审计检索 |
| GET / POST | `/v1/admin/flags[/:name]` | 服务已知的全部特性开关；打开或关闭一个 |

列表端点接受 `limit`（1–100）和不透明 `cursor`，响应包含 `next_cursor`。在消息端点加 `?stream=1` 使用 Server-Sent Events（`meta`、`chunk`、`done`）。参考回复是确定性的（`engine: "reference"`）；配置模型后只换生成器，不换契约。

完整请求/响应契约见 [`docs/API.md`](docs/API.md)；71 条路径上的全部 80 个操作，连同其摘要、描述与响应码，由 `lares/openapi.json` 生成到 [`docs/reference/API.md`](docs/reference/API.md)。

## 记忆模型

记忆生命周期是改动前最该读的部分：

```text
turn ──► extractor ──► plan_writes ──► relics ──► retrieval
                         │              │
                         │              ├─ decay / pin
                         │              ├─ consolidate（仅同分支）
                         │              └─ embed + backfill
                         └─ 去重 + supersede 矛盾
```

- **抽取**把完成的 turn 变成带类型、置信度和来源的候选 relic。参考实现是启发式，可替换。
- **写入对账**（`plan_writes`）合并重复项并 supersede 翻转的偏好；旧 relic 保留用于审计，但不再活跃。
- **检索**按分支隔离、有预算、混合打分：关键词重叠和 CJK bigram 始终可用；配置供应商后向量增加语义召回。缺失向量或维度不符时按 relic 回退。
- **衰减**随时间降低重要度；置顶 relic 豁免。**合并**把同分支的旧 relic 归组成摘要，并 tombstone 输入。
- **回填**在向量供应商出现后批量嵌入旧 relic。**保留期**清理事件和已完成任务，绝不清记忆，也绝不清 `dsar.erased` 审计事件。
- **失败策略**：向量调用是增强项。连续 3 次供应商失败后，服务打开 60 秒熔断，继续用关键词检索，慢供应商不会拖住每一轮。

排序数学、不变量和迁移说明见 [`docs/MEMORY.md`](docs/MEMORY.md)。

## CompanionBench

CompanionBench 是陪伴机制的回归套件。每次运行先跑不需要模型的 v0：

| 检查 | 证明什么 |
| --- | --- |
| `memory_recall@2` | 查询能召回正确的 relic |
| `cjk_recall@2` | 中文查询能召回中文 relic |
| `branch_isolation` | 回滚不会泄漏未来记忆 |
| `persona_critic` | OOC 回复失败，入戏回复通过 |
| `quiet_hours` | 角色不会在夜间发消息 |
| `safety_gate` | 未成年/NSFW 被拦截；自伤转支持 |

v1 再在真实服务上重放对话级场景：

| 检查 | 证明什么 |
| --- | --- |
| `contradiction_rate` | 翻转的偏好被 supersede，而不是共同被召回 |
| `future_leak` | 回滚分支无法触达被放弃的未来 |
| `correction_acceptance` | 显式纠正是 supersede 且可被检索 |
| `proactive_quiet` / `proactive_daily_cap` | 模拟一周不违反静默时段或每日上限 |
| `judge_agreement` / `judge_port` | 人格评审器能标注回复，并接受模型实现 |

```text
$ python3 -m lares bench
CompanionBench v0
============================================================
memory_recall@2          PASS  0.6666666666666666
cjk_recall@2             PASS  True
branch_isolation         PASS  True
persona_critic           PASS  True
quiet_hours              PASS  True
safety_gate              PASS  True

CompanionBench v1 (judge: heuristic)
============================================================
contradiction_rate       PASS  0.0  (<= 0.25)
future_leak              PASS  0.0  (== 0)
correction_acceptance    PASS  1.0  (>= 0.9)
proactive_quiet          PASS  0  (== 0)
proactive_daily_cap      PASS  0  (== 0)
proactive_sends          PASS  14  (> 0)
judge_agreement          PASS  1.0  (>= 0.9)
judge_port               PASS  91.0  (score >= 70)

result: PASS
```

模型评审是端口，不是重写：把 `ModelJudge(gateway)` 传给
`run_companion_bench(judge=...)`。模型输出异常时自动回退启发式评审，CI 不会被供应商打断。详见 [`docs/COMPANIONBENCH.md`](docs/COMPANIONBENCH.md)。

## 安全与隐私

- **默认本地优先。** 内核不发网络请求、不埋点，没有隐藏供应商。
- **记忆归用户。** 每条 relic 都有来源，可编辑、可 supersede、可 tombstone。分支回滚是显式的，不是静默的。
- **年龄门禁与内容策略。** 默认 18+、`nsfw: false`；拦截未成年、露骨内容和配置话题。自伤走支持性回复，不 roleplay。
- **租户与 RBAC。** 角色和会话按租户隔离；跨租户读取返回 `404` 而不是 `403`，不泄漏存在性。
- **密钥不进仓库。** Provider key 来自环境变量，参考内核不需要任何 key。日志带请求元数据，不带消息正文或 bearer token。
- **合规面。** DSAR 导出/删除、保留期清理、审计事件，以及可选 OIDC/Stripe 集成均已实现；见 [`docs/SAFETY.md`](docs/SAFETY.md)。

请私下报告漏洞，不要开公开 issue。范围、设计规则和披露时限见
[`SECURITY.md`](SECURITY.md)。

> 参考安全门是确定性基线，不是认证。上线仍需分类器审核、年龄验证、传输与静态加密，以及应用商店合规审查。

## 部署

- **单进程、单数据库。** 默认 SQLite；一个数据库文件只跑一个实例。多实例请换 Postgres。
- **Docker**：`docker compose up --build`。服务以非 root 运行，写入 `/data`，暴露 `8787`。
- **Postgres**：安装 `.[postgres]`，运行 `lares db migrate`，再启动服务。迁移幂等，启动时自动应用。
- **反向代理**：在边缘终止 TLS；参考服务本身不带 TLS。暴露端口前必须设置 `LARES_TOKEN` 或 `LARES_AUTH_SECRET`。
- **Worker**：在 API 旁运行 `lares worker` 处理持久化抽取和维护，或使用 compose 的 `worker` profile。
- **备份**：SQLite 用 `sqlite3 lares.db ".backup 'lares-backup.db'"`；Postgres 用供应商快照工具。
- **容量冒烟**：`make load` 输出 rps 和 p50/p95/p99，不需要第三方客户端。容量测试时关闭限流。

### Kubernetes（Helm）

Chart 运行 API、worker 和迁移 hook，对接已有的 Secret；它绝不模板化密钥值。

```bash
kubectl create secret generic lares-secrets \
  --from-literal=database-url='postgresql://lares:...' \
  --from-literal=auth-secret="$(openssl rand -hex 32)"
helm upgrade --install lares deploy/helm/lares \
  --set image.tag=v0.2.0 \
  --set existingSecret=lares-secrets
```

默认 `image.tag` 取 chart 的 `appVersion`（`v0.2.0`——发布工作流打的是带 `v` 前缀的镜像 tag）。迁移 Job 是 `pre-install,pre-upgrade` hook 且 `backoffLimit: 0`，迁移失败会停止 rollout，而不是在半套 schema 上反复重试。探针、PDB 与升级/回滚见 [`docs/OPERATIONS.md`](docs/OPERATIONS.md#kubernetes-helm)。

完整配置、runbook 和扩展说明见 [`docs/OPERATIONS.md`](docs/OPERATIONS.md)。

## 开发

```bash
make test        # unittest 套件
make bench       # CompanionBench v0 + v1
make lint        # ruff（已安装时）
make coverage    # 覆盖率门槛（80%）
make sdk-check   # 生成的 Python SDK 过期时失败
make ci          # lint + SDK 检查 + 测试 + bench 套件 + 门禁 + 覆盖率
make demo        # 确定性端到端 demo
```

安装开发依赖以跑完整本地门禁：

```bash
python3 -m pip install -e ".[dev]"
```

测试使用内存仓储和模型/嵌入器的 fake，不需要网络。CI 在 Python 3.11 到 3.14 上跑测试，在 3.12 上做 lint、覆盖率与 SDK 同步检查，探测已部署的服务，渲染并校验 Helm chart，构建 Docker 镜像，对 `postgres:16` 跑仓储契约，并在一个作业里完整重放 `make ci`。

- **测试先行。** 每个可能回归的机制都要有测试：记忆、人格、主动、安全、流式、存储、租户。
- **内核保持零依赖。** 引入依赖需要不可回避的理由，并在 PR 里说明。
- **无遥测、无隐藏网络调用、不锁定供应商。**
- **来源是强制的。** 任何模型可见的记忆都必须能追溯到某个 turn。
- **分支隔离在代码里强制**，不靠提示词。
- **文档随行为走。** 公开行为变化要在同一次改动里更新本 README 和对应的 `docs/` 页面。

## 项目结构

| 路径 | 内容 |
| --- | --- |
| `lares/persona.py` | 卡片 → `PersonaSpec` → 提示词分节 + 评审 |
| `lares/memory.py` | relics、混合打分、衰减、分支、写入规划 |
| `lares/proactive.py` | 效用、静默时段、上限 |
| `lares/runtime.py` | 常驻 Lar 状态（心情、精力、亲密度） |
| `lares/safety.py`、`lares/pii.py` | 年龄门禁 + 内容策略；PII 检测与脱敏 |
| `lares/extract.py`、`lares/episodes.py` | 启发式记忆抽取；确定性 episode 边界 |
| `lares/embeddings.py` | 确定性 + OpenAI 兼容嵌入器 |
| `lares/maintenance.py` | 衰减、合并、回填、保留期 |
| `lares/companionbench.py` | CompanionBench 指标 + 评审端口 |
| `lares/relationships.py` | 信任/亲密/张力状态、衰减、事件日志 |
| `lares/worldguard.py` | 面向隐藏世界事实的输出侧剧透守卫 |
| `lares/scenes.py`、`lares/lore.py` | 多角色场景轮次；lorebook 激活 |
| `lares/experiments.py` | 确定性人格 A/B 实验 |
| `lares/media.py` | 媒体隔离、审核状态、scanner 端口 |
| `lares/crypto.py`、`lares/keyring.py`、`lares/atrest.py` | AEAD seam、每租户密钥保管、仓储边界封存 |
| `lares/audit.py` | 以哈希链实现的防篡改审计账本 |
| `lares/controls.py` | "不要记住"模式原语 |
| `lares/apikeys.py` | 带作用域的 API key：签发、哈希、scope 检查 |
| `lares/mcp.py` | 零依赖的 stdio MCP 服务器 |
| `lares/outbox.py`、`lares/webhooks.py` | 带重试/DLQ 的事件 outbox；外发投递 |
| `lares/repository.py` | `Repository` 端口 + 内存/SQLite 适配器 |
| `lares/postgres.py` | 可选 Postgres 适配器 |
| `lares/llm.py` | 确定性 + OpenAI 兼容网关、重试/备用 |
| `lares/service.py` | 用例：聊天、流式、重生成、DSAR、维护 |
| `lares/server.py` | HTTP 边缘：鉴权、CORS、限流、SSE、指标 |
| `lares/auth.py`、`lares/oidc.py` | 静态/HMAC 会话、OIDC |
| `lares/jobs.py`、`lares/worker.py`、`lares/scheduler.py` | 持久化工作 |
| `lares/payments.py` | 计费账本 + Stripe webhook 校验 |
| `lares/config.py`、`lares/factory.py` | 环境配置 + 组合根 |
| `lares/openapi.json` | OpenAPI 3 文档（80 个操作、71 条路径） |
| `lares/cli.py` | 131 条命令的运维面 |
| `lares/web/` | 免构建的双语网页控制台（lararium） |
| `sdks/python/` | 生成的零依赖 Python SDK |
| `tests/` | 5,001 个 `unittest` 测试，使用 fake（无 Postgres 或可选 extra 时跳过 298 个） |
| `docs/` | 设计、架构、API、记忆、人格、运维、安全、发布、ADR、生成参考 |
| `examples/` | SillyTavern V2 示例卡 |
| `plugins/dsh-plugin-lares/` | DeepSeek Harness 桥（三个工具 + 提示词分节） |
| `scripts/` | 文档与 SDK 生成器、周发布规划器、压测脚本 |
| `deploy/helm/lares/` | Helm chart（API、worker、迁移 hook） |
| `ops/` | Prometheus 告警规则、SLO 燃尽规则、Grafana 面板 |
| `Dockerfile`、`docker-compose.yml` | 容器镜像 + 本地栈 |
| `Makefile` | 全部本地入口 |

## 文档

| 文档 | 内容 |
| --- | --- |
| [`docs/DESIGN.md`](docs/DESIGN.md) | 产品命题、用户、楔子、非目标 |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 两条路径、分层、存储、schema |
| [`docs/MEMORY.md`](docs/MEMORY.md) | relic 模型、排序、分支、维护 |
| [`docs/PERSONA.md`](docs/PERSONA.md) | 卡片编译、提示词预算、评审 |
| [`docs/PROACTIVITY.md`](docs/PROACTIVITY.md) | 效用、静默时段、上限、调度 |
| [`docs/SAFETY.md`](docs/SAFETY.md) | 策略、级联、年龄、DSAR、保留期 |
| [`docs/API.md`](docs/API.md) | HTTP 契约、鉴权、分页、错误 |
| [`docs/MCP.md`](docs/MCP.md) | MCP stdio 传输、工具、资源、审计 |
| [`docs/SDK.md`](docs/SDK.md) | Python SDK：安装、鉴权、流式、错误、漂移检查 |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | 配置、Docker、Postgres、runbook |
| [`docs/SLO.md`](docs/SLO.md) | SLI、30 天预算、燃尽告警 |
| [`docs/RUNBOOK-BACKUP.md`](docs/RUNBOOK-BACKUP.md) | 快照备份与恢复演练 |
| [`docs/RELEASE.md`](docs/RELEASE.md) | 版本如何打 tag、发布与验证 |
| [`docs/COMPLIANCE.md`](docs/COMPLIANCE.md) | 签名的安全策略包：工件、门禁、验证 |
| [`docs/COMPANIONBENCH.md`](docs/COMPANIONBENCH.md) | 检查、阈值、评审端口 |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | 阶段、门槛、预算、风险 |
| [`docs/adr/`](docs/adr/) | 18 份已接受的架构决策 |
| [`docs/releases/`](docs/releases/) | 周发布节奏与废弃 tag 账本 |
| [`docs/reference/`](docs/reference/) | 生成的 CLI 与 API 参考 |

## 路线图

| 版本 | 重点 |
| --- | --- |
| `v0.1` | 已发布（2026-12-04）：核心引擎、参考 HTTP 服务、SQLite/Postgres、CompanionBench v0 + v1 |
| `v0.2` | 当前（2026-12-21）：带剧透守卫的世界知识、关系、媒体隔离、静态加密、哈希链审计、人格实验、voice 示例、dsh 桥、可运维性 |
| `v0.3` | 移动与 Web 客户端、托管产品、基于分类器的安全级联、推送 |
| `v0.5` | Postgres + pgvector 规模化、多实例限流与幂等 |
| `v1.0` | 封闭内测 → 软启动：D7 > 20%、D1 > 40%、付费转化 > 3% |

完整阶段、门槛、团队与风险见 [`docs/ROADMAP.md`](docs/ROADMAP.md)。

## FAQ

**Lares 是 Talkie 的克隆吗？**
不是。Talkie 是带聊天界面的 UGC 角色市场；Lares 是陪伴引擎：常驻运行时、因果记忆、人格一致性和主动策略。首个产品是精选角色，不是开放市场。

**为什么内核用 Python？**
内核零依赖，机制可以阅读和回放。生产 agent 层是 TypeScript on DeepSeek Harness；契约可以干净移植。

**需要 API key 吗？**
不需要。`demo`、`ask`、`bench` 是确定性、离线的。只有生成真实文本或接 dsh 时才需要模型。

**为什么需要分支？**
因为重生成和编辑历史在陪伴产品里是常态；"她记得你回滚掉的未来"会破坏信任。分支隔离是正确性要求，不是功能。

**现在能上线吗？**
还不能。参考内核是策略基线，不是认证。上线需要分类器审核、年龄验证、保留期/DSAR 和应用商店合规审查。见 [`docs/SAFETY.md`](docs/SAFETY.md)。

**可以自托管吗？**
可以。参考服务零依赖；Docker 和 Postgres 都是可选项。见 [`docs/OPERATIONS.md`](docs/OPERATIONS.md)。

**既然有 Postgres 和 OIDC，为什么内核还保持零依赖？**
它们是边缘的可选 extras。机制——人格、记忆、主动、安全——保持可阅读、无构建链即可运行。

## 参与贡献

欢迎贡献，请遵循 [`CONTRIBUTING.md`](CONTRIBUTING.md) 和
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)。

- **一次改动，一个不变量。** PR 保持小，并说明什么必须始终成立。
- **测试先行。** 先写能复现这类 bug 的回归测试，再修。
- **跑门禁。** `make ci` 必须通过；列出你跑了什么、没跑什么。
- **两个 README 保持同步。** 用户可见行为要同时更新 `README.md`、`README.zh.md` 和对应的 `docs/` 页面。
- **绝不提交密钥。** 不提交 key、token、私人对话或 `.env` 文件。
- **私下报告漏洞。** 见 [`SECURITY.md`](SECURITY.md)。

## 许可

[Apache-2.0](LICENSE)。参与贡献即表示你同意贡献按相同条款授权（许可证第 5 节）。

## 构建于

- Python 标准库——无运行时依赖。
- 生产 agent 层的
  [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（`dsh`）与
  [Cordis](https://github.com/cordiverse/cordis)。
- SillyTavern V2/V3 角色卡格式。
- 概念参考：Generative Agents（memory stream、reflection）与古罗马家宅 Lares。

## 相关项目

Lares 属于同一个本地优先、可审计的 agent 家族：

| 项目 | 说明 |
| --- | --- |
| [**Fledge**](https://github.com/HugoXK/fledge) | 会自我生长的托管仓库，由 FlyBot 驱动。 |
| [**FlyBot**](https://github.com/ThinkFlowLab/FlyBot) | 自托管的 AI agent、对话与协作工作区。 |
| [**Janus**](https://github.com/HugoXK/janus) | 面向市场信念的记忆与预见：point-in-time 记忆、预测、校准。 |
| [**Daythread**](https://github.com/HugoXK/daythread) | 朝夕——本地优先、可审计的个人 agent。 |
| [**Latent**](https://github.com/HugoXK/latent) | 显影——证据驱动的想法补全与开发平台。 |
| [**HUGOXK LAB**](https://hugoxk.online) | 项目、服务与研究索引。 |

Lares 借鉴了 Daythread 的 **可审计内核** 纪律、FlyBot 的 **agent 组合** 模型，以及 Janus 的 **记忆/预见** 框架。

---

<p align="center"><sub>Lares · 家灵 · 记得你、有自己的生活、始终是她自己 · <a href="https://github.com/HugoXK/lares">github.com/HugoXK/lares</a></sub></p>
