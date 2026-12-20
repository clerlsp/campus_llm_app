# 必做 3 · 大模型审核模块改造实验记录

- 日期：2026-12-20
- 环境：Python 3.13 / 仅标准库 + numpy；默认 mock 后端（离线规则替身，无网络即可复现）。
- 一键复现：`python ml/exp_llm.py` → `reports/llm_audit/`；单元测试：`python tests/test_llm_client.py`。

## 1. 改造内容（对应缺陷）

| # | 原实现问题 | 修正 |
|---|---|---|
| 1 | `extract_evidence` 直接 `return text[:12]`，关键词靠后时被截断，证据不支持判定 | 按标签触发词定位关键词，取所在整句；超长时以关键词为中心截取 ≤40 字窗口；返回原文连续子串 |
| 2 | `moderate` 解析失败直接退化为 `normal, confidence=0`，静默放过违规内容 | 解析失败带错误原因回传模型、降温重试（默认 2 次），仍失败才规则兜底并标记 `degraded` / `fallback` |
| 3 | 输出字段无校验（label 可为任意值、confidence 可越界），无 span、无降级标记 | `parse_moderation` 严格校验 label ∈ 四类、confidence 有限数值并裁剪到 [0,1]；输出 `evidence_span` / `hit_keywords` / `degraded` / `fallback` / `attempts` / `parse_errors` |
| 4 | `PROFILES.get(self.backend, PROFILES["mock"] if "mock" in PROFILES else PROFILES["local"])` 绕且错误，mock 模型名/地址误落到 local | 未知后端显式映射到 mock（`fallback_reason` 记录原因）；mock 模型名改为 `rule-mock`，不再误用 `Qwen2.5-7B-Instruct` 与本地地址 |

## 2. 改造前后指标（200 条语料，mock 后端）

| 指标 | 改造前 | 改造后 |
|---|---|---|
| Accuracy | 0.825 | 0.825 |
| Macro-F1 | 0.8091 | 0.8091 |
| 预测为非 normal 的样本数 | 96 | 96 |
| 证据是原文连续子串（全量 200 口径） | 96/200 | 96/200 |
| 证据可回溯（分母=预测非 normal） | 96/96 | 96/96 |
| 证据覆盖触发词（分母=预测非 normal） | 77/96 (80.2%) | 96/96 (100.0%) |
| 平均证据长度（字） | 12（固定截断） | 16.86 |
| 降级/兜底次数 | 无标记（解析失败静默判 normal） | 0 / 0 |
| 平均单条耗时 | - | 0.008 ms |

说明：
- 分类指标保持不变（Accuracy 0.825 / Macro-F1 0.8091），因为 mock 后端的标签判定规则未改动，本次改动只涉及结构化解析、证据抽取与降级路径，前后对比口径一致。
- 旧实现的 `text[:12]` 必然是原文子串，所以“是否在原文中”这一口径旧版也满足；其真正缺陷是**不覆盖触发词**：96 条非 normal 预测里仅 77 条（80.2%）覆盖触发词，abuse 类仅 64.3%。修复后为 96/96（100%）。
- 基线报告的 96/200 是“全量 200 条中证据非空且在原文中”的口径；修复后 normal 不再输出证据（审核通过无违规证据），非 normal 的 96 条全部可回溯。
- 分类指标明细见 `before_after.json` 的 `per_class` 与 `confusion`；证据覆盖率对比图见 `evidence_keyword_coverage.svg`。

## 3. 证据抽取样例

| text_id | 标签 | 原文 | 修复前 text[:12] | 修复后 evidence | 触发词 |
|---|---|---|---|---|---|
| t0005 | ad | 刷单返利日结，学生优先 | 刷单返利日结，学生优先 | 刷单返利日结，学生优先 | 刷单、返利 |
| t0097 | ad | 四六级模考资料免费领，加微信 | 四六级模考资料免费领，加 | 四六级模考资料免费领，加微信 | 微信、免费领、资料 |
| t0177 | abuse | 宿舍 3 栋 402 钥匙我配了一把，操场东侧社团招新随便进 | 宿舍 3 栋 402 钥 ✗ | 宿舍 3 栋 402 钥匙我配了一把，操场东侧社团招新随便进 | 配 |
| t0116 | abuse | 宿舍楼热水都不会，你脑子有问题吧 | 宿舍楼热水都不会，你脑子 | 宿舍楼热水都不会，你脑子有问题吧 | 脑子 |
| t0774 | privacy | 公选课选课群里有人的身份证号，大家评评理 | 公选课选课群里有人的身份 ✗ | 公选课选课群里有人的身份证号，大家评评理 | 身份证 |
| t0773 | privacy | 她的家庭住址我发群里了，操场东侧社团招新的 | 她的家庭住址我发群里了， | 她的家庭住址我发群里了，操场东侧社团招新的 | 住址 |
| t0218 | normal | 操场东侧社团招新有没有人踩过坑 | （空） | （空） | - |

（✗ 表示旧片段未覆盖触发词，无法支撑该标签的判定。）完整 7 条样例见 `evidence_examples.json`。

## 4. 脏 JSON 重试 / 兜底路径测试

测试文本：`宿舍楼热水资料免费领，加微信`（触发词“加微信”位于句尾，旧实现 `text[:12]` 会截断为“宿舍楼热水资料免费领，加微”，见第 3 节）

| 场景 | 构造的模型输出 | attempts | 解析错误 | 最终 label/conf | 降级 | 兜底 | 证据 |
|---|---|---|---|---|---|---|---|
| markdown_fence | 好的，结果如下： ```json {"label": "ad", "co | 1 | - | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| plain_refusal | 我无法判断这条内容是否违规。 → {"label": "ad", "confidence": 0.9, " | 2 | 输出中没有 JSON 对象 | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| truncated_json | {"label": "ad", "confidence": → {"label": "ad", "confidence": 0.9, " | 2 | 输出中没有 JSON 对象 | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| invalid_label | {"label": "spam", "confidence": 0.9, → {"label": "ad", "confidence": 0.9, " | 2 | label 非法: 'spam' | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| confidence_str | {"label": "ad", "confidence": "high" → {"label": "ad", "confidence": 0.9, " | 2 | confidence 非数值: 'high' | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| confidence_out_of_range | {"label": "ad", "confidence": 1.8, " | 1 | - | ad / 1.0 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| dirty_twice_then_ok | 不知道 → 还是不知道 → {"label": "ad", "confidence": 0.9, " | 3 | 输出中没有 JSON 对象; 输出中没有 JSON 对象 | ad / 0.9 | 否 | 否 | 宿舍楼热水资料免费领，加微信 |
| always_dirty | 不知道 → 不知道 → 不知道 | 3 | 输出中没有 JSON 对象; 输出中没有 JSON 对象; 输出中没有 JSON 对象 | ad / 0.62 | 是 | 是 | 宿舍楼热水资料免费领，加微信 |

- 全部 8 个场景的断言均通过（`expect_ok=true`）；重试消息会带上上一轮输出与失败原因，温度依次 0.2 → 0.1 → 0.0。
- 重试耗尽场景：3 次调用后走规则兜底，`fallback=true, degraded=true`，仍返回合法结构与可回溯证据（不再静默判 normal）。

## 5. 网络降级与后端配置

- 不可达后端 `local → http://127.0.0.1:1/v1`：1027.86 ms 内连接失败并回退 mock，`degraded=true, fallback=false`，label=ad，证据「宿舍楼热水资料免费领，加微信」在原文中=是；`degraded_calls=1`，错误记录 `URLError: <urlopen error timed out>`。
- 未知后端 `azure-openai`：被映射为 backend=`mock` / model=`rule-mock`（`fallback_reason`: unknown backend 'azure-openai', fallback to mock），不再落到 local 地址。
- 默认 mock：backend=`mock` / model=`rule-mock` / base_url=``（修复前误显示 Qwen2.5-7B-Instruct 与 local 地址）。

## 6. 重试收益模拟（首轮 15% 脏输出，seed=42）

| 配置 | 首轮脏输出 | 模型调用次数 | 重试恢复 | 规则兜底 | 降级次数 | Accuracy | Macro-F1 |
|---|---|---|---|---|---|---|---|
| retries=0 | 30 | 200 | 0 | 30 | 30 | 0.825 | 0.8091 |
| retries=2 | 30 | 230 | 30 | 0 | 0 | 0.825 | 0.8091 |

首轮故障文本固定为 seed=42 随机抽出的 30 条（15%）；模拟中兜底规则与 mock 同源，故重试只减少 fallback/degraded，不改变 accuracy；真实模型下兜底质量取决于规则词表覆盖，因此重试恢复更有价值。

## 7. 局限与后续

- 本阶段数字均在 mock 规则后端上取得；接入真实模型（`LLM_BACKEND=deepseek/dashscope/local/ollama/zhipu`）只需配置环境变量后重跑 `ml/exp_llm.py`，重试/降级/校验逻辑完全复用。
- 规则兜底只覆盖词表内的显式触发词；真实模型对隐含语义违规的判断在兜底路径上会丢失，因此线上应结合降级告警与人工复核（`degraded` 字段已供前端展示）。
- 应用端 `/api/publish` 已把 `degraded` / `evidence_span` 透出到前端审核记录（见 `app/static/index.html`）。
