"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import threading
import time

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
import recommend as RC  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA = D.load_all(os.path.join(BASE, "data"))
N_U, N_I = len(DATA["users"]), len(DATA["items"])
R = D.build_matrix(DATA["inter"], N_U, N_I)
W = np.zeros((N_U, N_U), dtype=np.float32)
for a, b, w in D.social_edges(DATA["social"], N_U):
    W[a, b] = W[b, a] = w

app = FastAPI(title="Campus Rec & Moderation")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")
MODEL_NAME = "itemknn"
MODEL_TOPK = 30
MAX_K = 50
MAX_BATCH_USERS = 200
MAX_TEXT_LEN = 2000
MAX_AUDIT_LIMIT = 200
# 缓存键带上算法名/参数/逻辑版本: 算法或过滤口径变化时必须让旧缓存自然失效
MODEL_VERSION = f"{MODEL_NAME}-topk{MODEL_TOPK}-v2"
LATENCY_WINDOW = 500  # 仅保留最近 500 次请求耗时用于实时 P50/P95
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "S": None,
          "cache": {}, "audit": [], "cache_hits": 0, "cache_misses": 0,
          "model_version": MODEL_VERSION, "lock": threading.RLock(),
          "latencies_ms": [], "req_count": 0}


def _record_latency(ms):
    """记录一次推荐接口的耗时(毫秒), 滑动保留最近 LATENCY_WINDOW 条。"""
    with ENGINE["lock"]:
        buf = ENGINE["latencies_ms"]
        buf.append(float(ms))
        if len(buf) > LATENCY_WINDOW:
            del buf[:len(buf) - LATENCY_WINDOW]
        ENGINE["req_count"] += 1


@app.exception_handler(RequestValidationError)
async def _bad_request(request, exc):
    """统一参数错误返回: 结构固定为 {"detail": "..."} 且状态码 400(而不是 422)。"""
    return JSONResponse(status_code=400, content={"detail": "invalid request parameters"})


@app.exception_handler(Exception)
async def _server_error(request, exc):
    return JSONResponse(status_code=500, content={"detail": "internal server error"})


def cache_key(user_id, k):
    """缓存键 = 模型版本 + 用户 + TopK, 避免不同算法/参数共用同一份结果。"""
    return f"{ENGINE['model_version']}:{user_id}:{int(k)}"


def invalidate_cache():
    """清空推荐结果缓存并重置命中统计（重训模型 / 换算法后调用）。"""
    with ENGINE["lock"]:
        ENGINE["cache"].clear()
        ENGINE["cache_hits"] = 0
        ENGINE["cache_misses"] = 0


@app.on_event("startup")
def _warm():
    t0 = time.time()
    rec = RC.ItemKNN(topk=MODEL_TOPK).fit(R)
    ENGINE["rec"] = rec
    # 性能优化: 评分矩阵 S 只依赖静态交互矩阵, 启动时预计算一次,
    # 请求内直接复用, 避免每次请求重复做相似度传播 (原实现每次请求 score(R))
    ENGINE["S"] = rec.score(R)
    ENGINE["warm_sec"] = round(time.time() - t0, 2)


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = body.get("user_id")
    if not isinstance(uid, str) or not uid:
        raise HTTPException(400, "user_id must be a non-empty string")
    if uid not in USER_IDS:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    raw = body.get("text")
    if not isinstance(raw, str):
        raise HTTPException(400, "text must be a string")
    text = raw.strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    if len(text) > MAX_TEXT_LEN:
        raise HTTPException(400, f"text too long (max {MAX_TEXT_LEN})")
    res = ENGINE["llm"].moderate(text)
    with ENGINE["lock"]:
        ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


USER_IDS = {u["user_id"] for u in DATA["users"]}
ITEM_BY_ID = {it["item_id"]: it for it in DATA["items"]}
ITEM_INDEX = {it["item_id"]: j for j, it in enumerate(DATA["items"])}
CATEGORIES = [it["category"] for it in DATA["items"]]
TITLES = [it["title"] for it in DATA["items"]]


def _compute_recommendations(user_id, k):
    """计算 Top-K 推荐（不读缓存）：过滤已交互内容, 每条附可核验理由。"""
    i = int(user_id[1:]) - 1
    S = ENGINE.get("S")
    if S is None:  # 兜底: 未走 startup 事件时（如单测直接调用）现算一次
        S = ENGINE["rec"].score(R)
        ENGINE["S"] = S
    # 过滤掉该用户已经交互过的内容, 只保留未读候选
    cand = [j for j in np.argsort(S[i])[::-1] if R[i, j] == 0][:k]
    out = []
    for j in cand:
        it = DATA["items"][j]
        # 可解释性: 理由由 explain_recommendation 基于已读交互统计生成, 附带
        # reason_basis(已读总数/同类已读数/证据物品), 用户可逐条核对;
        # 不再对每个候选调用一次大模型改写理由(原实现每条候选一次 LLM 调用)
        exp = RC.explain_recommendation(i, int(j), R, CATEGORIES, TITLES)
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": exp["reason"], "reason_basis": exp["basis"]})
    return out


def _recommend_cached(user_id, k):
    """单用户推荐(带缓存): 返回 (list, 是否命中缓存)。

    整个读写过程由可重入锁保护: uvicorn 线程池并发处理请求时,
    避免同一键重复计算与命中计数丢失。
    """
    ck = cache_key(user_id, k)
    with ENGINE["lock"]:
        if ck in ENGINE["cache"]:
            ENGINE["cache_hits"] += 1
            return ENGINE["cache"][ck], True
        ENGINE["cache_misses"] += 1
        out = _compute_recommendations(user_id, k)
        ENGINE["cache"][ck] = out
        return out, False


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    if not (1 <= k <= MAX_K):
        raise HTTPException(400, f"k must be in [1, {MAX_K}]")
    t0 = time.perf_counter()
    out, hit = _recommend_cached(user_id, k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_latency(elapsed_ms)
    return JSONResponse(out, headers={"X-Cache": "HIT" if hit else "MISS",
                                      "X-Model-Version": ENGINE["model_version"],
                                      "X-Elapsed-Ms": f"{elapsed_ms:.3f}"})


@app.post("/api/recommend_batch")
def recommend_batch(body: dict):
    """批量推荐: 一次请求为多个用户返回 Top-K。

    复用单用户缓存与启动时预计算的评分矩阵; 无效用户进入 errors 而非整体失败;
    重复用户去重后只计算一次。
    """
    user_ids = body.get("user_ids")
    if not isinstance(user_ids, list) or not user_ids:
        raise HTTPException(400, "user_ids must be a non-empty list")
    if len(user_ids) > MAX_BATCH_USERS:
        raise HTTPException(400, f"too many user_ids (max {MAX_BATCH_USERS})")
    try:
        k = int(body.get("k", 10))
    except (TypeError, ValueError):
        raise HTTPException(400, "k must be an integer")
    if not (1 <= k <= MAX_K):
        raise HTTPException(400, f"k must be in [1, {MAX_K}]")
    t0 = time.perf_counter()
    results, errors, hits = {}, {}, 0
    for uid in dict.fromkeys(user_ids):  # 去重并保持输入顺序
        if not isinstance(uid, str) or uid not in USER_IDS:
            errors[str(uid)] = "user not found"
            continue
        out, hit = _recommend_cached(uid, k)
        results[uid] = out
        hits += int(hit)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _record_latency(elapsed_ms)
    return {"model_version": ENGINE["model_version"], "k": k,
            "count": len(results), "cache_hits": hits,
            "latency_ms": round(elapsed_ms, 3),
            "results": results, "errors": errors}


@app.get("/api/audit")
def audit(limit: int = 20):
    if not (1 <= limit <= MAX_AUDIT_LIMIT):
        raise HTTPException(400, f"limit must be in [1, {MAX_AUDIT_LIMIT}]")
    with ENGINE["lock"]:
        return list(ENGINE["audit"][-limit:])


@app.get("/api/stats")
def stats():
    llm = ENGINE["llm"]
    with ENGINE["lock"]:
        cache_size = len(ENGINE["cache"])
        hits, misses = ENGINE["cache_hits"], ENGINE["cache_misses"]
        lat = list(ENGINE["latencies_ms"])
        req_count = ENGINE["req_count"]
    total = hits + misses
    perf = {"req_count": req_count, "latency_samples": len(lat),
            "cache_hit_rate": round(hits / total, 4) if total else None,
            "latency_ms_avg": None, "latency_ms_p50": None, "latency_ms_p95": None}
    if lat:
        arr = np.asarray(lat, dtype=np.float64)
        perf.update({"latency_ms_avg": round(float(arr.mean()), 3),
                     "latency_ms_p50": round(float(np.percentile(arr, 50)), 3),
                     "latency_ms_p95": round(float(np.percentile(arr, 95)), 3)})
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": llm.backend, "llm_model": llm.model,
            "llm_calls": llm.calls, "llm_degraded_calls": llm.degraded_calls,
            "llm_fallback_calls": llm.fallback_calls,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": cache_size,
            "cache_hits": hits, "cache_misses": misses,
            "model_version": ENGINE["model_version"], **perf}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)