"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核反馈
"""
import json
import os
import sys
import time

import numpy as np
from fastapi import FastAPI, HTTPException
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
ENGINE = {"rec": None, "llm": llm_client.LLMClient(), "cache": {}, "audit": []}


@app.on_event("startup")
def _warm():
    t0 = time.time()
    rec = RC.ItemKNN(topk=30).fit(R)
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
    uid = body.get("user_id", "")
    if uid not in {u["user_id"] for u in DATA["users"]}:
        raise HTTPException(404, "user not found")
    return {"user_id": uid, "name": f"用户{uid[1:]}"}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, 通过后才进入推荐池。"""
    text = (body.get("text") or "").strip()
    if len(text) < 4:
        raise HTTPException(400, "text too short")
    res = ENGINE["llm"].moderate(text)
    ENGINE["audit"].append({"text": text, **res})
    return {"audit": res, "published": res["label"] == "normal"}


USER_IDS = {u["user_id"] for u in DATA["users"]}
ITEM_BY_ID = {it["item_id"]: it for it in DATA["items"]}
ITEM_INDEX = {it["item_id"]: j for j, it in enumerate(DATA["items"])}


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
        reason = f"与你关注方向相近的《{it['category']}》内容"
        out.append({"item_id": it["item_id"], "title": it["title"],
                    "category": it["category"], "score": round(float(S[i, j]), 4),
                    "reason": ENGINE["llm"].explain(user_id, it["title"], reason)})
    return out


@app.get("/api/recommend")
def recommend(user_id: str, k: int = 10):
    """给指定用户返回 Top-K 推荐, 并附可核验的理由。"""
    if user_id not in USER_IDS:
        raise HTTPException(404, "user not found")
    ck = f"{user_id}:{k}"
    if ck in ENGINE["cache"]:
        return JSONResponse(ENGINE["cache"][ck])
    out = _compute_recommendations(user_id, k)
    ENGINE["cache"][ck] = out
    return JSONResponse(out)


@app.get("/api/audit")
def audit(limit: int = 20):
    return ENGINE["audit"][-limit:]


@app.get("/api/stats")
def stats():
    llm = ENGINE["llm"]
    return {"users": N_U, "items": N_I, "interactions": len(DATA["inter"]),
            "llm_backend": llm.backend, "llm_model": llm.model,
            "llm_calls": llm.calls, "llm_degraded_calls": llm.degraded_calls,
            "llm_fallback_calls": llm.fallback_calls,
            "warm_sec": ENGINE.get("warm_sec"), "cache_size": len(ENGINE["cache"])}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)