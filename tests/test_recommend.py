"""推荐算法基础测试(仅标准库, 无需 pytest)。

运行: python tests/test_recommend.py

覆盖:
  1. Popularity / ItemKNN 输出形状与基本性质;
  2. P@K / R@K / 冷启动 P@K 口径的小矩阵手算核对;
  3. MF 训练后训练集误差下降(能学到低秩结构);
  4. SocialMF 社交正则项目标应随训练下降(见后续用例)。
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "ml"))

import data as D  # noqa: E402
import recommend as RC  # noqa: E402


def test_popularity_and_itemknn():
    R = np.array([
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
    ], dtype=np.float32)
    pop = RC.Popularity().fit(R)
    S = pop.score(R)
    assert S.shape == R.shape
    assert np.allclose(S, R.sum(axis=0)[None, :])

    knn = RC.ItemKNN(topk=2).fit(R)
    S = knn.score(R)
    assert S.shape == R.shape
    assert np.isfinite(S).all()
    assert np.allclose(np.diag(knn.S_), 0.0)
    # 前两个物品(0,1)共现过, 相似度应大于不相干的 0 和 3
    assert knn.S_[0, 1] > knn.S_[0, 3]
    print("ok  test_popularity_and_itemknn")


def test_metrics_tiny():
    Rtr = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    Rte = np.array([[0, 1, 0], [0, 0, 1]], dtype=np.float32)
    S = np.array([[0.1, 0.9, 0.5], [0.2, 0.1, 0.8]], dtype=np.float64)
    # u0 候选(排除已交互物品0)按分: 1(0.9), 2(0.5) -> 命中 test 的 {1}
    # u1 候选(排除已交互物品1)按分: 2(0.8), 0(0.2) -> 命中 test 的 {2}
    assert np.isclose(RC.precision_at_k(Rtr, Rte, S, k=2), 0.5)
    assert np.isclose(RC.recall_at_k(Rtr, Rte, S, k=2), 1.0)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, k=2, min_inter=2)
    assert nc == 2 and np.isclose(cp, 0.5)
    cp, nc = RC.cold_start_users(Rtr, Rte, S, k=2, min_inter=1)
    assert nc == 0 and cp == 0.0
    print("ok  test_metrics_tiny")


def test_mf_reduces_loss():
    R = np.array([
        [1, 1, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 1],
    ], dtype=np.float32)
    m = RC.MF(k=3, epochs=120, lr=0.02, lam=0.01, seed=0).fit(R)
    S = m.score(R)
    assert S.shape == R.shape and np.isfinite(S).all()
    mask = R > 0
    rmse_before = float(np.sqrt(np.mean((0.0 - R[mask]) ** 2)))
    rmse_after = float(np.sqrt(np.mean((S[mask] - R[mask]) ** 2)))
    assert rmse_after < rmse_before * 0.6, (rmse_before, rmse_after)
    print(f"ok  test_mf_reduces_loss  rmse {rmse_before:.3f} -> {rmse_after:.3f}")


def _social_objective(W, P):
    """社交正则项目标: sum_ij W_ij * ||P_i - P_j||^2 (W 对称, 计双向边)。"""
    n = P.shape[0]
    diff = P[:, None, :] - P[None, :, :]
    return float((W[:n, :n, None] * (diff ** 2).sum(axis=2)).sum())


def test_social_reg_objective_decreases():
    """社交正则项应把好友向量拉近: 无数据项时, 社交目标必须随训练下降。

    旧实现写成 P_i += lr*alpha*diff(梯度符号相反), 目标会指数发散; 修正为
    P_i -= lr*2*alpha*diff 后目标应显著下降并趋近 0。
    """
    n, m, k = 6, 3, 4
    R = np.zeros((n, m), dtype=np.float32)  # 无交互, 只留社交项
    W = np.zeros((n, n), dtype=np.float32)
    for a, b in [(0, 1), (1, 2), (3, 4), (4, 5), (2, 3)]:
        W[a, b] = W[b, a] = 1.0
    rng = np.random.default_rng(7)
    P0 = rng.normal(0, 0.1, (n, k))
    obj0 = _social_objective(W, P0)
    model = RC.SocialMF(k=k, epochs=200, lr=0.01, lam=0.05, alpha=0.5, seed=7).fit(R, W)
    obj1 = _social_objective(W, model.P_)
    assert np.isfinite(model.P_).all()
    assert obj1 < obj0 * 0.5, f"social objective did not decrease: {obj0:.6f} -> {obj1:.6f}"
    print(f"ok  test_social_reg_objective_decreases  {obj0:.6f} -> {obj1:.6f}")


def test_socialmf_disable_social_equals_mf():
    """use_social=False 时 SocialMF 应退化为 MF(同种子参数完全一致), 供消融对比。"""
    rng = np.random.default_rng(0)
    R = np.zeros((5, 4), dtype=np.float32)
    for _ in range(10):
        R[rng.integers(5), rng.integers(4)] = 1.0
    W = np.ones((5, 5), dtype=np.float32) - np.eye(5, dtype=np.float32)
    a = RC.MF(k=3, epochs=10, lr=0.01, lam=0.05, seed=5).fit(R)
    b = RC.SocialMF(k=3, epochs=10, lr=0.01, lam=0.05, alpha=0.6, seed=5,
                    use_social=False).fit(R, W)
    assert np.allclose(a.P_, b.P_) and np.allclose(a.Q_, b.Q_)
    c = RC.SocialMF(k=3, epochs=10, lr=0.01, lam=0.05, alpha=0.6, seed=5,
                    use_social=True).fit(R, W)
    assert not np.allclose(a.P_, c.P_)
    print("ok  test_socialmf_disable_social_equals_mf")


def test_socialmf_cold_init_social_mean():
    """冷启动策略 A: 冷启动用户(训练交互<min_inter)的初始隐向量应为邻居加权均值。"""
    n, m, k = 4, 3, 2
    R = np.zeros((n, m), dtype=np.float32)
    R[0, :] = 1.0   # 用户 0 正常用户(3 次交互)
    R[2, :] = 1.0   # 用户 2 正常用户
    R[3, :] = 1.0   # 用户 3 正常用户
    # 用户 1 无交互(冷启动), 与用户 0 边权 2.0、用户 2 边权 1.0
    W = np.zeros((n, n), dtype=np.float32)
    W[0, 1] = W[1, 0] = 2.0
    W[1, 2] = W[2, 1] = 1.0
    model = RC.SocialMF(k=k, epochs=0, lr=0.01, lam=0.05, alpha=0.6, seed=11,
                        cold_init=True, min_inter=3).fit(R, W)
    rng = np.random.default_rng(11)
    P0 = rng.normal(0, 0.1, (n, k))
    expect = (2.0 * P0[0] + 1.0 * P0[2]) / 3.0
    assert np.allclose(model.P_[1], expect, atol=1e-7), (model.P_[1], expect)
    assert np.allclose(model.P_[0], P0[0])  # 非冷启动用户不动
    plain = RC.SocialMF(k=k, epochs=0, lr=0.01, lam=0.05, alpha=0.6, seed=11,
                        cold_init=False).fit(R, W)
    assert np.allclose(plain.P_[1], P0[1])
    print("ok  test_socialmf_cold_init_social_mean")


def test_blend_cold_start():
    """冷启动策略 B: 仅冷启动用户按 beta 融合主模型分与回退分, 其余用户不变。"""
    Rtr = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]], dtype=np.float32)
    S = np.array([[0.1, 0.9, 0.5, 0.3],
                  [0.2, 0.4, 0.8, 0.1],
                  [1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    F = np.array([[0.5, 0.1, 0.2, 0.4],
                  [0.9, 0.7, 0.1, 0.2],
                  [0.1, 0.1, 0.1, 0.1]], dtype=np.float64)
    S_bak = S.copy()
    out = RC.blend_cold_start(S, F, Rtr, beta=0.8, min_inter=3)
    # 用户 0/1 交互 1 次 < 3 为冷启动, 用户 2 交互 4 次保持主模型分
    cold = [0, 1]
    expect = (0.2 * RC.normalize_rows(S[cold]) + 0.8 * RC.normalize_rows(F[cold]))
    assert np.allclose(out[cold], expect)
    assert np.allclose(out[2], S[2])
    assert np.array_equal(S, S_bak)  # 不修改入参
    # beta=0 等价于不做融合
    out0 = RC.blend_cold_start(S, F, Rtr, beta=0.0)
    assert np.allclose(out0, S)
    # beta=1 冷启动用户按回退模型排序
    out1 = RC.blend_cold_start(S, F, Rtr, beta=1.0)
    assert np.allclose(out1[cold], RC.normalize_rows(F[cold]))
    print("ok  test_blend_cold_start")


def test_explain_recommendation_verifiable():
    """推荐理由必须可核验: 证据物品均在已读集合内, 计数/占比与 R_train 一致。"""
    R = np.zeros((3, 6), dtype=np.float32)
    R[0, [0, 1, 2]] = 1.0      # 用户 0 已读 i0001(A), i0002(A), i0003(B)
    R[1, [5]] = 1.0            # 用户 1 已读 i0006(C)
    cats = ["A", "A", "B", "A", "C", "C"]
    titles = [f"内容{k}" for k in range(6)]
    # 1) 已读同类: 推荐 i0004(cat A), 证据应来自 {i0001, i0002}
    r = RC.explain_recommendation(0, 3, R, cats, titles)
    b = r["basis"]
    assert b["type"] == "category_history", b
    read_set = {f"i{j + 1:04d}" for j in np.where(R[0] > 0)[0]}
    assert set(b["evidence_item_ids"]) <= read_set and b["evidence_item_ids"], b
    assert b["read_total"] == 3 and b["same_category_read"] == 2, b
    assert abs(b["category_ratio"] - 2 / 3) < 1e-3, b
    assert "3" in r["reason"] and "2" in r["reason"] and "内容0" in r["reason"], r
    assert len(b["evidence_titles"]) == len(b["evidence_item_ids"])
    # 2) 有已读但无同类: 推荐 i0005(cat C), 回退热度并标注
    r2 = RC.explain_recommendation(0, 4, R, cats, titles)
    b2 = r2["basis"]
    assert b2["type"] == "category_popularity" and b2["same_category_read"] == 0, b2
    assert b2["support"] == int((R[:, 4] > 0).sum()) and "热门" in r2["reason"]
    # 3) 冷启动用户(无已读): 只能按全站热度
    r3 = RC.explain_recommendation(2, 4, R, cats, titles)
    b3 = r3["basis"]
    assert b3["type"] == "popularity_cold" and b3["evidence_item_ids"] == [], b3
    assert str(b3["support"]) in r3["reason"]
    # 4) 真实数据上抽 30 个(用户, 候选)组合复核
    d = D.load_all("data")
    Rr = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    c2 = [it["category"] for it in d["items"]]
    t2 = [it["title"] for it in d["items"]]
    checked = 0
    for i in range(0, len(d["users"]), 10):
        rec = np.where(Rr[i] > 0)[0]
        cand = [j for j in range(len(d["items"])) if j not in set(rec.tolist())][:2]
        for j in cand:
            out = RC.explain_recommendation(i, j, Rr, c2, t2)
            bs = out["basis"]
            assert bs["read_total"] == int((Rr[i] > 0).sum())
            assert bs["same_category_read"] == sum(1 for x in rec if c2[x] == c2[j])
            assert set(bs["evidence_item_ids"]).issubset(
                {f"i{x + 1:04d}" for x in rec})
            checked += 1
    assert checked >= 30, checked
    print("ok  test_explain_recommendation_verifiable")


def main():
    for fn in [test_popularity_and_itemknn, test_metrics_tiny, test_mf_reduces_loss,
               test_social_reg_objective_decreases, test_socialmf_disable_social_equals_mf,
               test_socialmf_cold_init_social_mean, test_blend_cold_start,
               test_explain_recommendation_verifiable]:
        fn()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
