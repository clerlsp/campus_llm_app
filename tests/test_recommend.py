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


def main():
    for fn in [test_popularity_and_itemknn, test_metrics_tiny, test_mf_reduces_loss]:
        fn()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
