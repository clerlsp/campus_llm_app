"""K-Means 与轮廓系数, 用于用户分群与分群数选择。"""
import numpy as np


def _kmeans_plusplus_init(X, k, rng):
    """k-means++ 初始化: 第一个质心均匀随机, 之后按到最近质心距离平方加权抽样。"""
    n = len(X)
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        total = d2.sum()
        if total <= 1e-12:
            idx = int(rng.integers(n))
        else:
            idx = int(rng.choice(n, p=d2 / total))
        centers.append(X[idx])
        d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(axis=1))
    return np.array(centers, dtype=np.float64).copy()


def _kmeans_once(X, k, rng, iters=100):
    """单次 K-Means(给定初始化方式), 返回 labels, C, inertia, 每轮迭代后的 inertia 轨迹。"""
    n = len(X)
    C = _kmeans_plusplus_init(X, k, rng)
    labels = np.full(n, -1, dtype=int)
    history = []
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        inertia = float(d[np.arange(n), new].sum())
        history.append(inertia)
        if np.array_equal(new, labels):
            break
        labels = new
        for j in range(k):
            if (labels == j).any():
                C[j] = X[labels == j].mean(axis=0)
    inertia = float(((X - C[labels]) ** 2).sum())
    if history:
        history[-1] = inertia
    return labels, C, inertia, history


def kmeans(X, k, seed=42, iters=100, n_init=10, return_history=False):
    """K-Means(k-means++ 初始化 + n_init 次重启取 inertia 最小的一次)。

    旧版用随机选点 + 单次运行, 受初始质心影响大且不输出迭代轨迹;
    这里保留原调用签名(位置参数 seed/iters 不变), 新增 n_init 与 return_history。
    """
    X = np.asarray(X, dtype=np.float64)
    if k <= 0 or k > len(X):
        raise ValueError("k must be in [1, n_samples]")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(max(1, int(n_init))):
        labels, C, inertia, history = _kmeans_once(X, k, rng, iters)
        if best is None or inertia < best[2]:
            best = (labels, C, inertia, history)
    labels, C, inertia, history = best
    if return_history:
        return labels, C, inertia, history
    return labels, C, inertia


def silhouette(X, labels):
    """轮廓系数, 取值 [-1, 1], 越大表示簇内越紧、簇间越远。"""
    X = np.asarray(X, dtype=np.float64)
    labels = np.asarray(labels)
    n = len(X)
    if len(set(labels)) < 2:
        return 0.0
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        same[i] = False
        if same.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, same].mean()
        b = min(D[i, labels == c].mean() for c in set(labels) if c != labels[i])
        s[i] = (b - a) / max(a, b) if max(a, b) > 0 else 0.0
    return float(s.mean())


def sweep_k(X, ks=(2, 3, 4, 5, 6, 8, 10), seed=42, n_init=10, iters=100):
    """遍历候选 k, 每个 k 只训练一次; 返回含轮廓系数、inertia、迭代轮数与轨迹的列表。"""
    out = []
    for k in ks:
        labels, C, inertia, history = kmeans(
            X, k, seed=seed, iters=iters, n_init=n_init, return_history=True)
        out.append({
            "k": int(k),
            "silhouette": round(silhouette(X, labels), 4),
            "inertia": round(inertia, 4),
            "iterations": len(history),
            "inertia_history": [round(v, 4) for v in history],
            "cluster_sizes": [int(v) for v in np.bincount(labels, minlength=k)],
        })
    return out


def choose_k(X, ks=(2, 3, 4, 5, 6, 8), seed=42, n_init=10):
    """遍历候选 k, 返回 [(k, silhouette, inertia), ...](兼容旧调用)。"""
    return [(r["k"], r["silhouette"], r["inertia"])
            for r in sweep_k(X, ks=ks, seed=seed, n_init=n_init)]
