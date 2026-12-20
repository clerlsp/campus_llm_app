"""国内开源大模型统一调用层(OpenAI 兼容协议, 仅用标准库)。

支持后端:
  mock       离线规则实现, 无网络也能跑通全流程(默认)
  dashscope  通义千问 Qwen 系列(阿里云百炼, OpenAI 兼容模式)
  deepseek   DeepSeek 系列(深度求索, 开源权重 + 官方 API)
  zhipu      智谱 GLM 系列(GLM-4 / GLM-4-9B 开源权重)
  local      本地 vLLM / Ollama 部署的开源模型(Qwen2.5-7B-Instruct 等)
  ollama     本地 Ollama (qwen2.5:7b)

环境变量:
  LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
  LLM_API_KEY=sk-xxx

审核模块改造要点(必做 3):
  1. 结构化输出: label / confidence / evidence, 解析后用 parse_moderation 校验并规范化;
  2. 证据可回溯: extract_evidence 按标签关键词定位原文片段, 保证 evidence 是原文连续子串;
  3. 解析失败重试: JSON 无法解析或字段不合法时, 把错误原因回传模型并降温重试(默认 2 次);
  4. 离线降级: 线上模型网络异常时回退 mock 规则, 解析重试耗尽则规则兜底并标记 degraded/fallback。
"""
import json
import math
import os
import re
import urllib.error
import urllib.request

PROFILES = {
    "dashscope": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen2.5-7b-instruct"),
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4-9b-chat"),
    "local": ("http://127.0.0.1:8000/v1", "Qwen2.5-7B-Instruct"),
    "ollama": ("http://127.0.0.1:11434/v1", "qwen2.5:7b"),
}

LABELS = ("normal", "ad", "abuse", "privacy")

# 规则判定用的触发词(与修复前 mock 后端使用的词一致, 保证改造前后分类口径可比)
LABEL_KEYWORDS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "配"),
    "privacy": ("身份证", "手机号", "住址", "钥匙"),
}

# 证据定位用的触发词(在判定词之外补充模板中常见的提示词, 便于把证据定位到完整分句)
EVIDENCE_KEYWORDS = {
    "ad": ("微信", "代写", "刷单", "返利", "代理", "免费领", "答案", "资料", "包过"),
    "abuse": ("脑子", "笑死", "滚", "丢人", "配", "没上过学", "都不懂"),
    "privacy": ("身份证", "手机号", "住址", "钥匙"),
}

# 旧版正则保留导出, 避免外部脚本引用报错(新实现不再使用)
EVIDENCE_PAT = re.compile(r"[\u4e00-\u9fa5]{2,8}(?:资料|答案|微信|论文|宿舍|身份证|手机号|住址)")

_KW_PAT = {lab: re.compile("|".join(re.escape(k) for k in kws))
           for lab, kws in LABEL_KEYWORDS.items()}
_SENT_SEP_CHARS = "。！？；!?;\n"
MAX_EVIDENCE_LEN = 40
RULE_FALLBACK_CONF = 0.62

MODERATION_SYSTEM = ("你是校园社群内容审核员, 只输出 JSON, "
                     "字段为 label(normal/ad/abuse/privacy), "
                     "confidence(0-1), evidence(原文片段)。")
RETRY_TEMPLATE = ("你上一次的输出不是合法 JSON 或不符合字段约束（{reason}）。"
                  "请只输出一个 JSON 对象, 不要解释也不要 Markdown 代码块, "
                  "字段: label 取 normal/ad/abuse/privacy 之一, confidence 为 [0,1] 数值, "
                  "evidence 为原文中的连续片段。")


class ModerationParseError(ValueError):
    """模型输出无法解析为符合契约的审核结果。"""


def _post_json(url, payload, api_key, timeout=30):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _rule_label(text):
    for lab in ("ad", "abuse", "privacy"):
        if _KW_PAT[lab].search(text or ""):
            return lab
    return "normal"


def _first_keyword(text, keywords):
    """返回第一个出现的关键词 (start, end, kw); 同位置优先更长的词。"""
    best = None
    for kw in keywords:
        p = text.find(kw)
        if p >= 0 and (best is None or p < best[0]
                       or (p == best[0] and len(kw) > best[1] - best[0])):
            best = (p, p + len(kw), kw)
    return best


def _sentence_bounds(text, pos):
    start = 0
    for i in range(min(pos, len(text)) - 1, -1, -1):
        if text[i] in _SENT_SEP_CHARS:
            start = i + 1
            break
    end = len(text)
    for i in range(max(pos, 0), len(text)):
        if text[i] in _SENT_SEP_CHARS:
            end = i
            break
    return start, end


def _window(text, s, e, h_start, h_end, max_len=MAX_EVIDENCE_LEN):
    """把过长的分句收缩到覆盖命中词的连续窗口。"""
    if e - s <= max_len:
        return s, e
    half = max(0, (max_len - (h_end - h_start)) // 2)
    ws = max(s, h_start - half)
    we = min(e, ws + max_len)
    if we - ws < max_len:
        ws = max(s, we - max_len)
    return ws, we


def _locate_evidence_span(text, label):
    """定位证据片段在原文中的 [start, end); normal 或无文本返回 None。"""
    if not text or label == "normal" or label not in EVIDENCE_KEYWORDS:
        return None
    hit = (_first_keyword(text, LABEL_KEYWORDS.get(label, ()))
           or _first_keyword(text, EVIDENCE_KEYWORDS[label]))
    if hit is None:
        # 语义判定但无规则触发词: 退回首句(仍是原文连续子串, 只是不含关键词)
        if not text.strip():
            return None
        s, e = _sentence_bounds(text, 0)
        e = min(e, s + MAX_EVIDENCE_LEN)
        while s < e and text[s] in " \t，,":
            s += 1
        while e > s and text[e - 1] in " \t，,":
            e -= 1
        return (s, e) if e > s else None
    h_start, h_end, _ = hit
    s, e = _sentence_bounds(text, h_start)
    ws, we = _window(text, s, e, h_start, h_end)
    # 去掉片段首尾的空白/逗号, 保持原文连续子串
    while ws < h_start and text[ws] in " \t，,":
        ws += 1
    while we > h_end and text[we - 1] in " \t，,":
        we -= 1
    return ws, we


def extract_evidence(text, label):
    """从原文中抽取出触发该标签的证据片段。

    审核结果必须可回溯: 返回的片段一定是原文的连续子串, 且尽量覆盖命中词。
      - normal: 返回 ""(审核通过无违规证据);
      - 命中关键词: 取关键词所在整句(超过 MAX_EVIDENCE_LEN 时以关键词为中心截取窗口);
      - 未命中关键词: 退回原文首句(截断到 MAX_EVIDENCE_LEN), 由调用方标记 hit_keywords=[]。
    """
    span = _locate_evidence_span(text, label)
    if span is None:
        return ""
    return text[span[0]:span[1]].strip()


def matched_keywords(evidence, label):
    """返回证据片段中覆盖到的触发词(去重保序)。"""
    if not evidence or label not in EVIDENCE_KEYWORDS:
        return []
    return [kw for kw in dict.fromkeys(EVIDENCE_KEYWORDS[label]) if kw in evidence]


def parse_moderation(raw):
    """把模型原始输出解析为 (label, confidence, evidence, clamped)。

    容错: 允许首尾带说明文字或 Markdown 代码围栏, 只要能取出一个 JSON 对象;
    严格: 顶层必须是对象, label 必须在四类内, confidence 必须是有限数值;
    confidence 越界会被裁剪到 [0,1], 并通过 clamped 标出。
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ModerationParseError("空输出")
    s = raw.strip()
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            raise ModerationParseError("输出中没有 JSON 对象") from None
        try:
            obj = json.loads(s[start:end + 1])
        except json.JSONDecodeError as exc:
            raise ModerationParseError(f"JSON 语法错误: {exc.msg}") from None
    if not isinstance(obj, dict):
        raise ModerationParseError("JSON 顶层不是对象")
    label = obj.get("label")
    if not isinstance(label, str) or label.strip().lower() not in LABELS:
        raise ModerationParseError(f"label 非法: {label!r}")
    label = label.strip().lower()
    conf = obj.get("confidence")
    if conf is None or isinstance(conf, bool):
        raise ModerationParseError(f"confidence 缺失或非数值: {conf!r}")
    try:
        conf = float(conf)
    except (TypeError, ValueError):
        raise ModerationParseError(f"confidence 非数值: {conf!r}") from None
    if not math.isfinite(conf):
        raise ModerationParseError(f"confidence 非有限数: {conf!r}")
    clamped = not (0.0 <= conf <= 1.0)
    conf = min(1.0, max(0.0, round(conf, 4)))
    ev = obj.get("evidence", "")
    if ev is None:
        ev = ""
    if not isinstance(ev, str):
        raise ModerationParseError("evidence 不是字符串")
    return label, conf, ev.strip(), clamped


def validate_moderation(obj):
    """校验已解析的审核字典(供测试/外部调用), 失败抛 ModerationParseError。"""
    if not isinstance(obj, dict):
        raise ModerationParseError("JSON 顶层不是对象")
    return parse_moderation(json.dumps(obj, ensure_ascii=False))


class LLMClient:
    def __init__(self, backend=None, base_url=None, model=None, api_key=None,
                 timeout=30, retries=2):
        requested = (backend or os.getenv("LLM_BACKEND", "mock")).strip().lower()
        self.fallback_reason = None
        if requested != "mock" and requested not in PROFILES:
            # 未知后端显式降级到 mock, 不再落到 local 的本地地址上
            self.fallback_reason = f"unknown backend {requested!r}, fallback to mock"
            requested = "mock"
        self.backend = requested
        if self.backend == "mock":
            default_url, default_model = "", "rule-mock"
        else:
            default_url, default_model = PROFILES[self.backend]
        self.base_url = (base_url or os.getenv("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.getenv("LLM_MODEL") or default_model
        self.api_key = api_key or os.getenv("LLM_API_KEY", "EMPTY")
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.calls = 0
        self.degraded_calls = 0
        self.fallback_calls = 0
        self.last_call = {"degraded": False, "error": None}

    # ---------- 低层 ----------
    def _remote_chat(self, messages, temperature=0.2, max_tokens=512):
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        data = _post_json(f"{self.base_url}/chat/completions", payload,
                          self.api_key, timeout=self.timeout)
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty content from remote model")
        return content

    def chat(self, messages, temperature=0.2, max_tokens=512):
        """调用当前后端; 线上失败时自动降级到 mock 并在 last_call 标记 degraded。"""
        self.calls += 1
        self.last_call = {"degraded": False, "error": None}
        if self.backend == "mock":
            return self._mock(messages)
        try:
            return self._remote_chat(messages, temperature, max_tokens)
        except (urllib.error.URLError, TimeoutError, OSError,
                KeyError, TypeError, ValueError) as exc:
            # 线上模型不可用时自动降级, 保证课堂演示不中断
            self.degraded_calls += 1
            self.last_call["degraded"] = True
            self.last_call["error"] = f"{type(exc).__name__}: {exc}"
            return self._mock(messages)

    def _mock(self, messages):
        """离线替身: 用规则模拟结构化输出, 便于无 GPU 环境跑通。"""
        system = messages[0].get("content", "") if messages else ""
        user_text = ""
        for m in messages:  # 取第一条 user 消息(重试时末条是纠错提示, 不是原文)
            if m.get("role") == "user":
                user_text = m.get("content", "")
                break
        if "解释生成器" in system:
            m = re.search(r"依据: (.+)$", user_text)
            return f"因为你关注{m.group(1) if m else '相关内容'}，所以为你推荐。"
        label = _rule_label(user_text)
        evidence = extract_evidence(user_text, label)
        return json.dumps({"label": label, "confidence": RULE_FALLBACK_CONF,
                           "evidence": evidence}, ensure_ascii=False)

    # ---------- 业务方法 ----------
    def moderate(self, text, retries=None):
        """审核文本, 输出严格 JSON 且可回溯到原文证据。

        返回字段:
          label / confidence / evidence / evidence_span / hit_keywords
          degraded   是否走了降级路径(网络降级 或 解析兜底)
          fallback   是否因 JSON 解析重试耗尽而使用规则兜底
          attempts   实际模型调用次数(含首次)
          parse_errors 每次解析失败的原因
          clamped_confidence / backend
        """
        text = text or ""
        retries = self.retries if retries is None else max(0, int(retries))
        base = [{"role": "system", "content": MODERATION_SYSTEM},
                {"role": "user", "content": text}]
        messages = list(base)
        errors, attempts, degraded, parsed = [], 0, False, None
        for attempt in range(retries + 1):
            attempts = attempt + 1
            raw = self.chat(messages, temperature=max(0.0, 0.2 - 0.1 * attempt))
            if self.last_call.get("degraded"):
                degraded = True
            try:
                parsed = parse_moderation(raw)
                break
            except ModerationParseError as exc:
                errors.append(f"attempt {attempts}: {exc}")
                if attempt < retries:
                    messages = base + [
                        {"role": "assistant", "content": (raw or "")[:400]},
                        {"role": "user", "content": RETRY_TEMPLATE.format(reason=exc)},
                    ]
        fallback = parsed is None
        if fallback:
            # 重试耗尽: 规则兜底并明确标记降级, 避免静默失败
            parsed = (_rule_label(text), RULE_FALLBACK_CONF, "", False)
            self.fallback_calls += 1
            degraded = True
        label, confidence, model_ev, clamped = parsed

        if label == "normal":
            evidence = ""
        else:
            rule_ev = extract_evidence(text, label)
            model_ev = model_ev if (model_ev and model_ev in text) else ""
            if matched_keywords(rule_ev, label):
                evidence = rule_ev           # 关键词定位命中: 优先, 保证覆盖触发词
            elif model_ev:
                evidence = model_ev          # 语义判定: 采纳模型给出且在原文中的片段
            else:
                evidence = rule_ev
        span = None
        if evidence:
            p = text.find(evidence)
            if p >= 0:
                span = [p, p + len(evidence)]
            else:
                evidence = ""
        return {
            "label": label,
            "confidence": confidence,
            "evidence": evidence,
            "evidence_span": span,
            "hit_keywords": matched_keywords(evidence, label),
            "degraded": bool(degraded),
            "fallback": bool(fallback),
            "attempts": attempts,
            "parse_errors": errors,
            "clamped_confidence": bool(clamped),
            "backend": self.backend,
        }

    def explain(self, user_id, item_title, reason):
        """把推荐依据改写成一句面向用户的解释。"""
        raw = self.chat([
            {"role": "system", "content": "你是推荐系统解释生成器, 用一句中文说明推荐理由, "
                                          "不超过 40 字, 不要编造事实。"},
            {"role": "user", "content": f"用户 {user_id} 被推荐《{item_title}》, 依据: {reason}"},
        ], max_tokens=64)
        return raw.strip().strip('"')
