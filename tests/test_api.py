"""接口层端到端测试（仅标准库 + 已安装的 fastapi/uvicorn）。

做法: 在随机端口启动真实的 uvicorn 服务, 用 urllib 发 HTTP 请求,
同时直接导入 app.main 检查内存状态(评分矩阵 R、缓存等)。

运行: python tests/test_api.py
"""
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import uvicorn  # noqa: E402

from app import main as APP  # noqa: E402


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class TestServer:
    """上下文管理器: 启动/关闭测试用 uvicorn 服务。"""

    def __init__(self):
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        cfg = uvicorn.Config(APP.app, host="127.0.0.1", port=self.port,
                             log_level="error", access_log=False)
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 20
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                    return self
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("test server did not start in time")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=8)


def call(base, path, method="GET", body=None):
    """返回 (status_code, payload, headers)。"""
    data = None
    headers = {"Content-Type": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = raw
            return resp.status, payload, dict(resp.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = raw
        return exc.code, payload, dict(exc.headers)


def _hdr(headers, name):
    """不区分大小写取响应头。"""
    for k, v in headers.items():
        if k.lower() == name.lower():
            return v
    return None


def _reset_state():
    """清空进程内缓存与统计, 保证用例互不影响。"""
    with APP.ENGINE["lock"] if "lock" in APP.ENGINE else _null_ctx():
        APP.ENGINE["cache"].clear()
        APP.ENGINE["audit"].clear()
        for k in ("cache_hits", "cache_misses", "req_count"):
            if k in APP.ENGINE:
                APP.ENGINE[k] = 0
        if "latencies_ms" in APP.ENGINE:
            APP.ENGINE["latencies_ms"].clear()


class _null_ctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- 用例
def test_recommend_excludes_read_items(base):
    """推荐候选应为用户未读内容: R[i, j] == 0, 不能把已交互内容推回来。"""
    import numpy as np

    unread = (APP.R == 0).sum(axis=1)
    idx = int(np.where(unread >= 15)[0][0])
    uid = f"u{idx + 1:04d}"
    status, items, _ = call(base, f"/api/recommend?user_id={uid}&k=10")
    assert status == 200, (status, items)
    assert isinstance(items, list) and len(items) == 10, (uid, items)
    row = APP.R[idx]
    read_ids = []
    for it in items:
        j = int(it["item_id"][1:]) - 1
        assert it["item_id"].startswith("i")
        if row[j] > 0:
            read_ids.append(it["item_id"])
    assert not read_ids, f"推荐结果包含用户已交互内容: {read_ids}"
    ids = [it["item_id"] for it in items]
    assert len(set(ids)) == len(ids), "推荐结果存在重复内容"
    # 可解释性: 每条推荐都带可核验理由与依据, 证据物品必须在该用户已读集合内
    read_set = {f"i{j + 1:04d}" for j in np.where(APP.R[idx] > 0)[0]}
    for it in items:
        rb = it.get("reason_basis")
        assert it.get("reason") and isinstance(rb, dict), it
        assert rb["type"] in ("category_history", "category_popularity", "popularity_cold"), rb
        assert set(rb["evidence_item_ids"]).issubset(read_set), rb
        assert rb["read_total"] == len(read_set), rb
    # 已读完全部内容的重度用户: 未读候选为空, 应返回空列表而不是把已读内容推回来
    status, empty, _ = call(base, "/api/recommend?user_id=u0001&k=10")
    assert status == 200 and empty == [], (status, empty)


def test_score_matrix_precomputed(base):
    """评分矩阵应在启动时预计算, 请求内不再调用 rec.score(R)。"""
    S = APP.ENGINE.get("S")
    assert S is not None and S.shape == (APP.N_U, APP.N_I), None if S is None else S.shape
    rec = APP.ENGINE["rec"]
    orig = rec.score

    def _boom(*args, **kwargs):
        raise AssertionError("请求路径不应重复计算评分矩阵")

    rec.score = _boom
    try:
        out = APP._compute_recommendations("u0012", 5)
    finally:
        rec.score = orig
    assert len(out) == 5 and all(o["item_id"].startswith("i") for o in out)


def test_cache_hit_miss_and_version_key(base):
    """同一请求第二次命中缓存; 缓存键包含模型版本与参数, 便于算法变更后失效。"""
    _reset_state()
    status, first, headers = call(base, "/api/recommend?user_id=u0012&k=5")
    assert status == 200 and len(first) == 5
    assert _hdr(headers, "X-Cache") == "MISS", headers
    status, second, headers = call(base, "/api/recommend?user_id=u0012&k=5")
    assert status == 200 and second == first
    assert _hdr(headers, "X-Cache") == "HIT", headers
    stats = APP.ENGINE
    assert stats["cache_hits"] == 1 and stats["cache_misses"] == 1, (stats["cache_hits"], stats["cache_misses"])
    key = APP.cache_key("u0012", 5)
    assert key.startswith(APP.ENGINE["model_version"] + ":") and key.endswith(":u0012:5"), key
    # 不同 k 是不同缓存项
    status, _, headers = call(base, "/api/recommend?user_id=u0012&k=6")
    assert status == 200 and _hdr(headers, "X-Cache") == "MISS"
    assert len(APP.ENGINE["cache"]) == 2
    # 失效重建后重新 MISS
    APP.invalidate_cache()
    assert not APP.ENGINE["cache"]
    status, _, headers = call(base, "/api/recommend?user_id=u0012&k=5")
    assert status == 200 and _hdr(headers, "X-Cache") == "MISS"


def test_batch_recommend(base):
    """批量接口: 多用户一次返回, 复用单用户结果与缓存, 无效用户进 errors, 重复去重。"""
    _reset_state()
    status, batch, _ = call(base, "/api/recommend_batch", "POST",
                            {"user_ids": ["u0012", "u0010", "ghost", "u0012"], "k": 5})
    assert status == 200, (status, batch)
    assert batch["count"] == 2 and set(batch["results"]) == {"u0012", "u0010"}, batch
    assert "ghost" in batch["errors"], batch["errors"]
    for uid in ("u0012", "u0010"):
        assert len(batch["results"][uid]) == 5, (uid, batch["results"][uid])
        s2, single, _ = call(base, f"/api/recommend?user_id={uid}&k=5")
        assert s2 == 200 and batch["results"][uid] == single, uid
    # 第二次批量请求全部命中缓存
    status, batch2, _ = call(base, "/api/recommend_batch", "POST",
                             {"user_ids": ["u0012", "u0010"], "k": 5})
    assert status == 200 and batch2["cache_hits"] == 2, batch2
    # 参数异常
    for body in ({"user_ids": []}, {"user_ids": "u0012"}, {"user_ids": ["u0012"], "k": 0},
                 {"user_ids": ["x"] * (APP.MAX_BATCH_USERS + 1)}):
        st, payload, _ = call(base, "/api/recommend_batch", "POST", body)
        assert st == 400, (body.keys(), st, payload)


def test_validation_and_errors(base):
    """非法参数统一返回 400 + {"detail": ...}, 未知用户 404, 不出现未捕获 500。"""
    cases = [
        ("/api/recommend?user_id=u0012&k=0", "GET", None, 400),
        ("/api/recommend?user_id=u0012&k=51", "GET", None, 400),
        ("/api/recommend?user_id=u0012&k=abc", "GET", None, 400),
        ("/api/recommend?user_id=ghost&k=5", "GET", None, 404),
        ("/api/login", "POST", {"user_id": 123}, 400),
        ("/api/login", "POST", {"user_id": "ghost"}, 404),
        ("/api/publish", "POST", {"text": "abc"}, 400),
        ("/api/publish", "POST", {"text": 123}, 400),
        ("/api/publish", "POST", {"text": "ok" * (APP.MAX_TEXT_LEN + 1)}, 400),
        ("/api/audit?limit=0", "GET", None, 400),
        ("/api/audit?limit=201", "GET", None, 400),
    ]
    for path, method, body, expected in cases:
        st, payload, _ = call(base, path, method, body)
        assert st == expected, (path, method, body, st, payload)
        assert isinstance(payload, dict) and "detail" in payload, (path, payload)
    st, payload, _ = call(base, "/api/login", "POST", {"user_id": "u0012"})
    assert st == 200 and payload["name"] == "用户0012", payload
    st, payload, _ = call(base, "/api/audit?limit=3")
    assert st == 200 and isinstance(payload, list) and len(payload) <= 3


def test_concurrent_requests(base):
    """并发请求同一/不同用户: 全部成功, 缓存条目数正确, 命中+未命中计数不丢失。"""
    from concurrent.futures import ThreadPoolExecutor

    _reset_state()
    uids = ["u0012", "u0010", "u0009", "u0008"]

    def task(i):
        uid = uids[i % len(uids)]
        st, payload, _ = call(base, f"/api/recommend?user_id={uid}&k=5")
        return st, (len(payload) if isinstance(payload, list) else -1)

    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(task, range(40)))
    assert all(st == 200 for st, _ in res), res
    assert len(APP.ENGINE["cache"]) == len(uids), list(APP.ENGINE["cache"])
    total = APP.ENGINE["cache_hits"] + APP.ENGINE["cache_misses"]
    assert total == 40, (APP.ENGINE["cache_hits"], APP.ENGINE["cache_misses"])


def test_stats_and_latency(base):
    """统计接口应返回缓存命中率与最近请求的耗时 P50/P95。"""
    _reset_state()
    st, s0, _ = call(base, "/api/stats")
    assert st == 200 and s0["req_count"] == 0 and s0["latency_ms_p95"] is None, s0
    sizes = (5, 6, 5, 7)
    for k in sizes:
        st, _, _ = call(base, f"/api/recommend?user_id=u0012&k={k}")
        assert st == 200
    st, s1, _ = call(base, "/api/stats")
    assert st == 200, s1
    assert s1["req_count"] == len(sizes) and s1["latency_samples"] == len(sizes), s1
    assert 0 <= s1["latency_ms_p50"] <= s1["latency_ms_p95"] <= 200, s1
    assert abs(s1["cache_hit_rate"] - 0.25) < 1e-6, s1
    assert s1["model_version"] == APP.MODEL_VERSION and s1["cache_size"] == 3, s1


def test_login_publish_audit_flow(base):
    """页面与主流程: 首页可访问、发布先审后发、审核记录含可回溯证据片段。"""
    _reset_state()
    st, html, _ = call(base, "/")
    assert st == 200 and "校园社群推荐与审核平台" in html
    st, me, _ = call(base, "/api/login", "POST", {"user_id": "u0001"})
    assert st == 200 and me["user_id"] == "u0001", me

    ad = "代写论文资料免费领，加微信"
    st, r, _ = call(base, "/api/publish", "POST", {"text": ad})
    assert st == 200 and r["published"] is False, r
    a = r["audit"]
    assert a["label"] == "ad" and a["evidence"] and a["evidence"] in ad, a
    p0 = ad.find(a["evidence"])
    assert a["evidence_span"] == [p0, p0 + len(a["evidence"])], a
    assert a["degraded"] is False and a["fallback"] is False, a

    normal = "今晚七点图书馆三楼自习，有人一起吗"
    st, r2, _ = call(base, "/api/publish", "POST", {"text": normal})
    assert st == 200 and r2["audit"]["label"] == "normal" and r2["published"] is True, r2

    st, logs, _ = call(base, "/api/audit?limit=2")
    assert st == 200 and len(logs) == 2, logs
    assert logs[-1]["text"] == normal and logs[-2]["text"] == ad, [x["text"] for x in logs]
    st, s, _ = call(base, "/api/stats")
    assert st == 200 and s["llm_calls"] >= 2, s


def main():
    with TestServer() as srv:
        for fn in [test_recommend_excludes_read_items, test_score_matrix_precomputed,
                   test_cache_hit_miss_and_version_key, test_batch_recommend,
                   test_validation_and_errors, test_concurrent_requests,
                   test_stats_and_latency, test_login_publish_audit_flow]:
            _reset_state()
            fn(srv.base)
            print("PASS", fn.__name__)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
