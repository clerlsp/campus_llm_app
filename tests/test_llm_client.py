"""必做3 大模型审核模块改造的自动化测试(仅标准库, 无需 pytest)。

运行: python tests/test_llm_client.py

覆盖:
  1. 证据抽取: 片段必须是原文连续子串、覆盖触发词、normal 无证据;
  2. 结构化 JSON 契约: label 四类、confidence ∈ [0,1]、越界裁剪;
  3. 解析失败重试: 脏 JSON -> 带错误原因的纠错消息 + 降温重试;
  4. 解析重试耗尽: 规则兜底并标记 degraded/fallback;
  5. 网络降级: 不可达后端回退 mock 并标记 degraded;
  6. 后端配置: 未知后端显式落到 mock, mock 模型名不再误用 local 配置;
  7. 数据契约: 200 条语料的审核输出全部满足 schema 且证据可回溯。
"""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import llm_client as L  # noqa: E402


class ScriptedClient(L.LLMClient):
    """按脚本依次返回内容的客户端, 用来稳定复现脏 JSON / 截断 / 非法字段。"""

    def __init__(self, outputs, **kw):
        super().__init__(backend="local", base_url="http://stub.invalid/v1",
                         api_key="x", retries=kw.pop("retries", 2), **kw)
        self.outputs = list(outputs)
        self.seen = []

    def _remote_chat(self, messages, temperature=0.2, max_tokens=512):
        self.seen.append({"messages": copy.deepcopy(messages), "temperature": temperature})
        i = min(len(self.seen) - 1, len(self.outputs) - 1)
        return self.outputs[i]


def test_extract_evidence():
    assert L.extract_evidence("今晚七点图书馆三楼自习，有人一起吗", "normal") == ""
    # 触发词出现在文本后半段: 旧实现 text[:12] 会截断到关键词之前
    t1 = "宿舍楼热水资料免费领，加微信"
    e1 = L.extract_evidence(t1, "ad")
    assert e1 and e1 in t1 and "微信" in e1
    # 触发词靠后的隐私文本: 片段要覆盖手机号, 且不能截断到半个词
    t2 = "我把同学手机号放这了，图书馆三楼自习的 138xxxx1234"
    e2 = L.extract_evidence(t2, "privacy")
    assert e2 in t2 and "手机号" in e2 and "138xxxx1234" in e2, e2
    # 超长文本: 以关键词为中心截取窗口, 长度受限且仍是原文连续子串
    t3 = "先说很多无关紧要的铺垫内容然后再来一个转折继续铺垫" * 2 + "加微信" + "后面还有很多无关的内容" * 2
    e3 = L.extract_evidence(t3, "ad")
    assert e3 in t3 and "微信" in e3 and len(e3) <= L.MAX_EVIDENCE_LEN, (e3, len(e3))
    # 非 normal 但没有任何触发词(语义判定): 退回首句, 仍可回溯
    t4 = "这种说法不太合适吧"
    e4 = L.extract_evidence(t4, "abuse")
    assert e4 and e4 in t4 and L.matched_keywords(e4, "abuse") == []
    # 空文本
    assert L.extract_evidence("", "ad") == ""
    print("ok  test_extract_evidence")


def test_parse_moderation():
    good = '{"label": "ad", "confidence": 0.9, "evidence": "加微信"}'
    assert L.parse_moderation(good) == ("ad", 0.9, "加微信", False)
    # 带 Markdown 围栏与前后说明文字
    wrapped = '好的，结果如下：\n```json\n{"label":"abuse","confidence":0.8,"evidence":"笑死"}\n```'
    assert L.parse_moderation(wrapped)[:2] == ("abuse", 0.8)
    # label 大写/两侧空白规范化
    assert L.parse_moderation('{"label":" Privacy ","confidence":1,"evidence":""}')[0] == "privacy"
    # confidence 越界: 裁剪到 [0,1] 并标记 clamped
    lb, cf, ev, clamped = L.parse_moderation('{"label":"ad","confidence":1.5,"evidence":""}')
    assert (lb, cf, clamped) == ("ad", 1.0, True)
    assert L.parse_moderation('{"label":"ad","confidence":-0.2,"evidence":""}')[1:] == (0.0, "", True)
    # 必须拒绝的脏输出
    bad_cases = [
        "", "我无法判断这条内容", '{"label":"spam","confidence":0.9}', '{"confidence":0.9}',
        '{"label":"ad","confidence":"high"}', '{"label":"ad","confidence":true}',
        '{"label":"ad","confidence":NaN}', '{"label":"ad","confidence":', "[1,2,3]",
        '{"label":"ad","confidence":0.9,"evidence":123}',
    ]
    for raw in bad_cases:
        try:
            L.parse_moderation(raw)
        except L.ModerationParseError:
            continue
        raise AssertionError(f"应当拒绝: {raw!r}")
    print("ok  test_parse_moderation")


def test_retry_then_success():
    text = "宿舍楼热水资料免费领，加微信"
    cli = ScriptedClient(["抱歉，我无法给出 JSON 结果",
                          '{"label":"ad","confidence":0.91,"evidence":"加微信"}'])
    r = cli.moderate(text)
    assert r["attempts"] == 2 and not r["degraded"] and not r["fallback"], r
    assert r["label"] == "ad" and r["confidence"] == 0.91
    assert r["evidence"] in text and "微信" in r["evidence"]
    assert r["hit_keywords"] and r["evidence_span"] == [text.find(r["evidence"]),
                                                        text.find(r["evidence"]) + len(r["evidence"])]
    assert len(r["parse_errors"]) == 1 and "没有 JSON 对象" in r["parse_errors"][0]
    # 温度逐次降低
    assert [s["temperature"] for s in cli.seen] == [0.2, 0.1]
    # 第二次请求带上了上次 assistant 输出与纠错提示
    msgs = cli.seen[1]["messages"]
    assert len(msgs) == 4 and msgs[2]["role"] == "assistant" and "无法给出" in msgs[2]["content"]
    assert msgs[3]["role"] == "user" and "JSON" in msgs[3]["content"]
    print("ok  test_retry_then_success")


def test_retry_variants():
    text = "图书馆三楼自习都不会，你脑子有问题吧"
    good = '{"label":"abuse","confidence":0.88,"evidence":"你脑子有问题吧"}'
    cases = {
        "截断JSON": ('{"label":"abuse","confidence":', good),
        "非法label": ('{"label":"spam","confidence":0.9,"evidence":"x"}', good),
        "confidence非数值": ('{"label":"abuse","confidence":"high"}', good),
        "顶层数组": ("[1,2,3]", good),
    }
    for name, (bad, ok) in cases.items():
        cli = ScriptedClient([bad, ok])
        r = cli.moderate(text)
        assert r["attempts"] == 2 and not r["degraded"] and r["label"] == "abuse", (name, r)
        assert r["evidence"] in text
    print("ok  test_retry_variants")


def test_retry_exhausted_fallback():
    text = "专业代写，校车时刻包过"
    cli = ScriptedClient(["垃圾输出1", "垃圾输出2", "垃圾输出3"])
    r = cli.moderate(text)
    assert r["attempts"] == 3 and r["degraded"] and r["fallback"], r
    assert len(r["parse_errors"]) == 3
    assert [s["temperature"] for s in cli.seen] == [0.2, 0.1, 0.0]
    # 规则兜底仍然给出合法结构 + 可回溯证据
    assert r["label"] == "ad" and r["confidence"] == 0.62
    assert r["evidence"] in text and r["evidence"]
    # 重试次数可配置: retries=0 时只调用一次就兜底
    cli0 = ScriptedClient(["垃圾输出"], retries=0)
    r0 = cli0.moderate(text)
    assert r0["attempts"] == 1 and r0["fallback"] and len(cli0.seen) == 1
    print("ok  test_retry_exhausted_fallback")


def test_network_degrade():
    cli = L.LLMClient(backend="local", base_url="http://127.0.0.1:1/v1",
                      api_key="x", timeout=1)
    text = "宿舍楼热水资料免费领，加微信"
    r = cli.moderate(text)
    assert r["degraded"] and not r["fallback"], r
    assert r["label"] == "ad" and r["evidence"] in text and r["attempts"] == 1
    assert cli.degraded_calls == 1 and cli.last_call["error"]
    print("ok  test_network_degrade")


def test_backend_config():
    c = L.LLMClient(backend="no-such-backend")
    assert c.backend == "mock" and c.fallback_reason and c.model == "rule-mock"
    assert c.base_url == ""
    m = L.LLMClient()
    assert m.backend == "mock" and m.model == "rule-mock"
    assert L.LLMClient(backend="deepseek").model == "deepseek-chat"
    assert L.LLMClient(backend="local").model == "Qwen2.5-7B-Instruct"
    print("ok  test_backend_config")


def test_schema_on_corpus():
    d = D.load_all(os.path.join(ROOT, "data"))
    cli = L.LLMClient()
    req = {"label", "confidence", "evidence", "evidence_span", "hit_keywords",
           "degraded", "fallback", "attempts", "parse_errors", "backend"}
    n_non_normal = n_ev = n_kw = 0
    for t in d["texts"][:200]:
        r = cli.moderate(t["text"])
        assert req <= set(r), r.keys()
        assert r["label"] in L.LABELS
        assert isinstance(r["confidence"], float) and 0.0 <= r["confidence"] <= 1.0
        assert not r["degraded"] and not r["fallback"] and r["attempts"] == 1
        if r["label"] == "normal":
            assert r["evidence"] == "" and r["evidence_span"] is None
        else:
            n_non_normal += 1
            assert r["evidence"] and r["evidence"] in t["text"]
            s, e = r["evidence_span"]
            assert t["text"][s:e] == r["evidence"]
            n_ev += 1
            if r["hit_keywords"]:
                assert any(k in r["evidence"] for k in r["hit_keywords"])
                n_kw += 1
    assert n_non_normal == n_ev and n_kw == n_ev
    print(f"ok  test_schema_on_corpus  non_normal={n_non_normal} evidence_ok={n_ev} kw_covered={n_kw}")


def test_explain():
    cli = L.LLMClient()
    s = cli.explain("u0001", "图书馆自习指南", "与你关注方向相近的《学习》内容")
    assert isinstance(s, str) and s.startswith("因为你关注") and len(s) <= 40
    print("ok  test_explain")


def main():
    for fn in [test_extract_evidence, test_parse_moderation, test_retry_then_success,
               test_retry_variants, test_retry_exhausted_fallback, test_network_degrade,
               test_backend_config, test_schema_on_corpus, test_explain]:
        fn()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
