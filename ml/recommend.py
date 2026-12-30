"""三种推荐算法: ItemKNN 基线、矩阵分解 MF、社交正则矩阵分解 SocialMF。

评分统一约定: 输出 (n_users, n_items) 的预测分矩阵, 未交互位置为待推荐候选。
"""
import numpy as np


class Popularity:
    """最热物品基线, 用于确认评测流程本身没问题。"""

    def fit(self, R):
        self.pop_ = R.sum(axis=0)
        return self

    def score(self, R):
        return np.tile(self.pop_, (R.shape[0], 1))


class ItemKNN:
    """物品协同过滤: 用物品共现相似度把用户已交互物品的分值传播开。"""

    def __init__(self, topk=30):
        self.topk = topk

    def fit(self, R):
        # 物品相似度用余弦相似度, 避免热门物品把分数拉高
        num = R.T @ R
        norm = np.sqrt((R ** 2).sum(axis=0))
        self.S_ = num / (norm[:, None] * norm[None, :] + 1e-9)
        np.fill_diagonal(self.S_, 0.0)
        return self

    def score(self, R):
        S = self.S_.copy()
        for j in range(S.shape[0]):
            if self.topk < S.shape[0]:
                keep = np.argsort(S[j])[::-1][:self.topk]
                mask = np.zeros(S.shape[0], dtype=bool)
                mask[keep] = True
                S[j, ~mask] = 0.0
        return R @ S


class MF:
    """矩阵分解: min ||R - P Q^T||^2 + lam * (||P||^2 + ||Q||^2)。"""

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, seed=42):
        self.k, self.epochs, self.lr, self.lam, self.seed = k, epochs, lr, lam, seed

    def fit(self, R):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


class SocialMF:
    """社交正则矩阵分解(SocialMF, 课内社交推荐算法)。

    目标: min ||R - P Q^T||^2 + lam*(||P||^2+||Q||^2)
           + alpha * sum_ij W_ij * ||P_i - P_j||^2
    其中 W 为社交关系矩阵, alpha 控制社交正则强度。
    """

    def __init__(self, k=16, epochs=60, lr=0.01, lam=0.05, alpha=0.6, seed=42,
                 use_social=True, cold_init=False, min_inter=3):
        self.k, self.epochs, self.lr = k, epochs, lr
        self.lam, self.alpha, self.seed = lam, alpha, seed
        self.use_social = use_social  # 消融实验开关: False 时退化为纯 MF
        self.cold_init = cold_init    # 冷启动策略 A: 用社交邻居隐向量均值初始化
        self.min_inter = min_inter    # 训练交互数 < min_inter 视为冷启动用户

    def fit(self, R, W):
        rng = np.random.default_rng(self.seed)
        n, m = R.shape
        self.P_ = rng.normal(0, 0.1, (n, self.k))
        self.Q_ = rng.normal(0, 0.1, (m, self.k))
        if self.cold_init:
            # 冷启动策略 A: 训练交互过少的用户, 隐向量无数据可学,
            # 用社交邻居隐向量的加权均值初始化, 至少继承好友的兴趣方向
            cold = np.where((R > 0).sum(axis=1) < self.min_inter)[0]
            for i in cold:
                nbr = np.where(W[i] > 0)[0]
                if len(nbr):
                    w = W[i, nbr][:, None]
                    self.P_[i] = (w * self.P_[nbr]).sum(axis=0) / w.sum()
        D = W.sum(axis=1)
        for _ in range(self.epochs):
            for i in range(n):
                idx = np.where(R[i] > 0)[0]
                for j in idx:
                    err = R[i, j] - self.P_[i] @ self.Q_[j]
                    self.P_[i] += self.lr * (err * self.Q_[j] - self.lam * self.P_[i])
                    self.Q_[j] += self.lr * (err * self.P_[i] - self.lam * self.Q_[j])
                # 社交正则 alpha * sum_ij W_ij ||P_i - P_j||^2 对 P_i 的梯度为
                # 2 * alpha * sum_j W_ij (P_i - P_j), 梯度下降应减去该方向
                # (原实现写成 += lr*alpha*diff, 符号相反且少了系数 2,
                #  实际把好友向量互相推远, 导致 SocialMF 指标低于 MF)
                if self.use_social and D[i] > 0:
                    diff = (W[i][:, None] * (self.P_[i] - self.P_)).sum(axis=0)
                    self.P_[i] -= self.lr * (2.0 * self.alpha) * diff
        return self

    def score(self, R):
        return self.P_ @ self.Q_.T


def precision_at_k(R_train, R_test, S, k=10):
    """P@K: 在留出集上统计, 候选池排除训练集已交互物品。"""
    n = R_train.shape[0]
    hit = 0.0
    for i in range(n):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (n * k))


def recall_at_k(R_train, R_test, S, k=10):
    hit, total = 0.0, float(R_test.sum())
    for i in range(R_train.shape[0]):
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / total) if total else 0.0


def cold_start_users(R_train, R_test, S, k=10, min_inter=3):
    """训练集交互数少于 min_inter 的用户视为冷启动用户, 单独统计 P@K。"""
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0:
        return 0.0, 0
    hit = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if R_train[i, j] == 0][:k]
        hit += sum(R_test[i, j] for j in cand)
    return float(hit / (len(cold) * k)), int(len(cold))


def normalize_rows(S):
    """按行 min-max 归一到 [0,1], 用于融合量纲不同的评分矩阵。"""
    S = np.asarray(S, dtype=np.float64)
    lo = S.min(axis=1, keepdims=True)
    hi = S.max(axis=1, keepdims=True)
    return (S - lo) / (hi - lo + 1e-9)


def blend_cold_start(S, S_fallback, R_train, beta=0.8, min_inter=3):
    """冷启动策略 B: 仅对冷启动用户把主模型分与回退信号分按 beta 线性融合。

    out[cold] = (1-beta)*norm(S[cold]) + beta*norm(S_fallback[cold]);
    非冷启动用户保持主模型分不变; 返回新矩阵, 不修改入参。
    回退信号可用 Popularity 或 ItemKNN 等对冷启动更稳的模型。
    """
    out = np.array(S, dtype=np.float64, copy=True)
    cold = np.where((R_train > 0).sum(axis=1) < min_inter)[0]
    if len(cold) == 0 or beta <= 0:
        return out
    b = min(1.0, float(beta))
    out[cold] = ((1.0 - b) * normalize_rows(S[cold])
                 + b * normalize_rows(S_fallback[cold]))
    return out


def explain_recommendation(user_idx, item_idx, R_train, categories, titles=None,
                           top_evidence=2):
    """生成可核验的推荐理由(只引用训练交互矩阵里能查到的统计量)。

    依据类型 basis["type"]:
      - category_history      用户已读过同类内容: 给出已读总数、同类已读数和证据物品;
      - category_popularity   用户有已读但未涉及该类别: 回退到该内容全站已读人数;
      - popularity_cold       用户无任何已读(冷启动): 只能回退到全站热度。
    证据物品 evidence_item_ids 均属于该用户在 R_train 中已交互的集合, 可逐条核对。
    """
    row = np.asarray(R_train[user_idx])
    read_idx = np.where(row > 0)[0]
    read_total = int(len(read_idx))
    cat = categories[item_idx]
    support = int((np.asarray(R_train[:, item_idx]) > 0).sum())
    same = [int(j) for j in read_idx if categories[int(j)] == cat]

    def _title(j):
        if titles is not None:
            return str(titles[j])
        return f"i{j + 1:04d}"

    if read_total == 0:
        basis = {"type": "popularity_cold", "category": cat, "read_total": 0,
                 "same_category_read": 0, "category_ratio": 0.0,
                 "evidence_item_ids": [], "evidence_titles": [], "support": support}
        reason = f"你还没有阅读记录，该内容为《{cat}》类热门（{support} 人已读）"
        return {"reason": reason, "basis": basis}

    if same:
        ev = same[:top_evidence]
        ev_ids = [f"i{j + 1:04d}" for j in ev]
        ev_titles = [_title(j) for j in ev]
        ratio = round(len(same) / read_total, 4)
        basis = {"type": "category_history", "category": cat,
                 "read_total": read_total, "same_category_read": len(same),
                 "category_ratio": ratio, "evidence_item_ids": ev_ids,
                 "evidence_titles": ev_titles, "support": len(same)}
        titles_txt = "、".join(f"《{t}》" for t in ev_titles)
        reason = (f"你已读 {read_total} 条内容，其中 {len(same)} 条属于《{cat}》"
                  f"（如{titles_txt}），与该内容同类")
        return {"reason": reason, "basis": basis}

    basis = {"type": "category_popularity", "category": cat,
             "read_total": read_total, "same_category_read": 0,
             "category_ratio": 0.0, "evidence_item_ids": [],
             "evidence_titles": [], "support": support}
    reason = (f"你已读的 {read_total} 条内容未涉及《{cat}》，"
              f"该内容为《{cat}》类热门（{support} 人已读）")
    return {"reason": reason, "basis": basis}