"""半監督 EM:對子句的語意向量配適對角共變異數的高斯混合模型。

成分分兩種:
    面向成分  每個現有面向(A01–A09)有 1 到 8 個子成分,平均與變異數只用錨點估計,
              EM 過程中固定不動,只更新比重。若讓它們跟著未標註資料更新,錨點少的面向
              (A01、A03、A09)會被數量龐大的未標註子句拉走,變成別的主題。
    自由成分  沒有任何限制,由未標註的子句自行形成,是新類別的候選。

保留一部分錨點不給模型標籤,事後看它們被分到哪一類,作為自動驗證。
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA

PRIOR_STRENGTH = 50.0   # 變異數向整體變異數收縮的強度,避免小成分的變異數塌陷
MAX_ITER, TOL = 300, 1e-6


def _sub_components(n_anchors):
    return int(np.clip(round(np.sqrt(n_anchors) / 15), 1, 8))


def load(work_dir):
    """回傳 (子句列, 不重複子句文字, 向量, 各向量的出現次數, 各向量的錨點面向或 None)。"""
    work_dir = Path(work_dir)
    texts = json.loads((work_dir / 'unique.json').read_text(encoding='utf-8'))
    vectors = np.load(work_dir / 'embeddings.npy').astype(np.float32)
    with (work_dir / 'clauses.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    weight = np.zeros(len(texts), dtype=np.float64)
    votes = defaultdict(Counter)
    for row in rows:
        row['vector'] = int(row['vector'])
        weight[row['vector']] += 1
        if row['role'] == 'anchor':
            votes[row['vector']][row['category_id']] += 1
    # 同一句話若在不同面向都當過錨點,取多數;它即使也出現在「其他」裡,仍視為已標註。
    label = [None] * len(texts)
    for vector, counter in votes.items():
        label[vector] = counter.most_common(1)[0][0]
    return rows, texts, vectors, weight, label


class Mixture:
    def __init__(self, X, weight, y_train, aspects, n_free, seed, log=print):
        """y_train: 各點的面向編號(訓練用錨點)或 -1。"""
        self.X, self.X2, self.w = X, X * X, weight
        self.y, self.aspects, self.log = y_train, aspects, log
        n, self.d = X.shape
        self.global_var = np.average((X - np.average(X, axis=0, weights=weight)) ** 2, axis=0, weights=weight)
        means, variances, owner, mass = [], [], [], []
        for a in range(len(aspects)):
            members = np.flatnonzero(y_train == a)
            k = _sub_components(len(members))
            centers = KMeans(k, n_init=4, random_state=seed).fit(X[members], sample_weight=weight[members])
            means.append(centers.cluster_centers_)
            for j in range(k):
                inside = members[centers.labels_ == j]
                spread = np.average((X[inside] - centers.cluster_centers_[j]) ** 2, axis=0, weights=weight[inside])
                size = weight[inside].sum()
                variances.append((size * spread + PRIOR_STRENGTH * self.global_var) / (size + PRIOR_STRENGTH))
            owner += [a] * k
            mass += list(np.bincount(centers.labels_, weights=weight[members], minlength=k))
        unlabeled = np.flatnonzero(y_train < 0)
        free = MiniBatchKMeans(n_free, n_init=3, batch_size=8192, random_state=seed).fit(
            X[unlabeled], sample_weight=weight[unlabeled])
        means.append(free.cluster_centers_)
        owner += [-1] * n_free
        mass += list(np.bincount(free.labels_, weights=weight[unlabeled], minlength=n_free))
        self.mu = np.vstack(means).astype(np.float64)
        self.owner = np.asarray(owner)
        self.K = len(owner)
        self.frozen = self.owner >= 0
        self.var = np.vstack(variances + [self.global_var] * n_free)
        self.pi = np.maximum(np.asarray(mass, dtype=np.float64), 1.0)
        self.pi /= self.pi.sum()
        # 訓練用錨點不可分給其他面向的成分,也不可分給自由成分。
        self.blocked = (y_train[:, None] >= 0) & (self.owner[None, :] != y_train[:, None])

    def log_joint(self, constrain=True):
        inv = 1.0 / self.var
        quad = self.X2 @ inv.T - 2.0 * (self.X @ (self.mu * inv).T) + (self.mu ** 2 * inv).sum(axis=1)
        out = -0.5 * (quad + np.log(self.var).sum(axis=1) + self.d * np.log(2 * np.pi)) + np.log(self.pi)
        if constrain:
            out[self.blocked] = -np.inf
        return out

    @staticmethod
    def _normalize(log_joint):
        top = log_joint.max(axis=1, keepdims=True)
        log_norm = top[:, 0] + np.log(np.exp(log_joint - top).sum(axis=1))
        return np.exp(log_joint - log_norm[:, None]), log_norm

    def fit(self):
        previous = -np.inf
        for iteration in range(1, MAX_ITER + 1):
            resp, log_norm = self._normalize(self.log_joint())
            self.loglik = float(self.w @ log_norm)
            resp *= self.w[:, None]
            nk = resp.sum(axis=0) + 1e-9
            mu = (resp.T @ self.X) / nk[:, None]
            var = (resp.T @ self.X2) / nk[:, None] - mu ** 2
            var = (nk[:, None] * np.maximum(var, 0) + PRIOR_STRENGTH * self.global_var) / (nk[:, None] + PRIOR_STRENGTH)
            self.mu = np.where(self.frozen[:, None], self.mu, mu)
            self.var = np.where(self.frozen[:, None], self.var, var)
            self.pi = nk / nk.sum()
            if self.loglik - previous < TOL * abs(self.loglik):
                break
            previous = self.loglik
        self.iterations = iteration
        n_params = int((~self.frozen).sum()) * 2 * self.d + self.K - 1
        self.bic = -2.0 * self.loglik + n_params * np.log(self.w.sum())
        return self

    def posterior(self):
        """不套用錨點限制的後驗機率,用於預測(含保留的錨點)。"""
        return self._normalize(self.log_joint(constrain=False))[0]


def fit(work_dir, out_dir, free_options, dims, holdout, seed, max_leak=0.15, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, texts, vectors, weight, label = load(work_dir)
    aspects = sorted({a for a in label if a})
    aspect_index = {a: i for i, a in enumerate(aspects)}
    y = np.asarray([aspect_index[a] if a else -1 for a in label])

    rng = np.random.default_rng(seed)
    held = np.zeros(len(y), dtype=bool)
    for a in range(len(aspects)):
        members = np.flatnonzero(y == a)
        held[rng.choice(members, size=int(round(len(members) * holdout)), replace=False)] = True
    y_train = np.where(held, -1, y)
    log(f'{len(texts)} 個不重複子句;錨點 {int((y >= 0).sum())} 個,其中保留驗證 {int(held.sum())} 個。')

    pca = PCA(dims, random_state=seed).fit(vectors)
    X = pca.transform(vectors).astype(np.float64)
    log(f'PCA 降到 {dims} 維,保留變異 {pca.explained_variance_ratio_.sum():.1%}。')

    models, table = {}, []
    for n_free in free_options:
        model = Mixture(X, weight, y_train, aspects, n_free, seed).fit()
        post = model.posterior()
        group = model.owner[post.argmax(axis=1)]
        accuracy = float((group[held] == y[held]).mean())
        models[n_free] = (model, post)
        table.append({'free_components': n_free, 'components': model.K, 'iterations': model.iterations,
                      'loglik': model.loglik, 'bic': model.bic, 'holdout_accuracy': accuracy,
                      'holdout_to_free': float((group[held] < 0).mean())})
        log(f'自由成分 {n_free:>3}:共 {model.K} 個成分,{model.iterations} 次疊代,'
            f'BIC {model.bic:,.0f},保留錨點準確率 {accuracy:.3f},落入自由成分 {table[-1]["holdout_to_free"]:.3f}')
    _write(out_dir / 'bic.csv', table)
    # BIC 在這份資料上隨成分數單調下降,選不出群數;改用保留錨點當準則:
    # 已知屬於九面向的錨點不應大量落入自由成分,在此前提下取自由成分最多的設定。
    acceptable = [r for r in table if r['holdout_to_free'] <= max_leak]
    best = (max(acceptable, key=lambda r: r['free_components']) if acceptable
            else min(table, key=lambda r: r['holdout_to_free']))['free_components']
    model, post = models[best]
    log(f'採用自由成分 {best} 個(保留錨點落入自由成分的比例上限 {max_leak:.0%})。')

    component = post.argmax(axis=1)
    confidence = post.max(axis=1)
    names = []
    counters = Counter()
    for owner in model.owner:
        prefix = aspects[owner] if owner >= 0 else 'F'
        counters[prefix] += 1
        names.append(f'{prefix}-{counters[prefix]}' if owner >= 0 else f'F{counters[prefix]:02d}')

    # 保留錨點的驗證:各面向的準確率與去向。
    validation = []
    for a, aspect in enumerate(aspects):
        members = np.flatnonzero(held & (y == a))
        went = Counter(aspects[o] if o >= 0 else '自由成分' for o in model.owner[component[members]])
        validation.append({'aspect': aspect, 'held_out': len(members),
                           'accuracy': went[aspect] / len(members) if len(members) else 0.0,
                           'to_free': went['自由成分'] / len(members) if len(members) else 0.0,
                           'destinations': '、'.join(f'{k}:{v}' for k, v in went.most_common())})
    _write(out_dir / 'holdout.csv', validation)

    # 各成分的摘要:只統計「其他」的子句(錨點另列),供人工判斷是新類、舊面向或無內容。
    other_count = np.zeros(len(texts))
    reviews = defaultdict(set)
    for row in rows:
        if row['role'] == 'other':
            other_count[row['vector']] += 1
            reviews[component[row['vector']]].add(row['label_id'])
    total_other = other_count.sum()
    summary = []
    for k, name in enumerate(names):
        members = np.flatnonzero(component == k)
        mass = other_count[members]
        frequent = members[np.argsort(-mass, kind='stable')][:15]
        longer = [i for i in members[np.argsort(-confidence[members], kind='stable')] if len(texts[i]) >= 8][:10]
        held_here = Counter(aspects[a] for a in y[members[held[members]]])
        summary.append({
            'component': name, 'type': '面向成分' if model.owner[k] >= 0 else '自由成分',
            'other_clauses': int(mass.sum()), 'share_of_other': mass.sum() / total_other,
            'other_reviews': len(reviews[k]),
            'held_out_anchors': '、'.join(f'{a}:{n}' for a, n in held_here.most_common()),
            'frequent_clauses': ' / '.join(f'{texts[i]}({int(other_count[i])})' for i in frequent if other_count[i]),
            'typical_clauses': ' / '.join(texts[i] for i in longer)})
    summary.sort(key=lambda r: (r['type'] == '面向成分', -r['other_clauses']))
    _write(out_dir / 'components.csv', summary)

    with (Path(work_dir) / 'assignments.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['label_id', 'position', 'role', 'category_id', 'component', 'probability', 'clause'])
        for row in rows:
            v = row['vector']
            writer.writerow([row['label_id'], row['position'], row['role'], row['category_id'],
                             names[component[v]], f'{confidence[v]:.4f}', row['clause']])

    to_aspect = sum(r['other_clauses'] for r in summary if r['type'] == '面向成分') / total_other
    log(f'\n「其他」的子句中,{to_aspect:.1%} 落在現有面向的成分,{1 - to_aspect:.1%} 落在自由成分。')
    log('\n保留錨點驗證:')
    for r in validation:
        log(f'  {r["aspect"]}  {r["held_out"]:>5} 個  準確率 {r["accuracy"]:.3f}  落入自由成分 {r["to_free"]:.3f}')
    log('\n自由成分(依「其他」子句數排序):')
    for r in summary:
        if r['type'] == '自由成分':
            log(f'  {r["component"]}  {r["other_clauses"]:>6} 句 {r["share_of_other"]:>6.1%}  '
                f'保留錨點[{r["held_out_anchors"]}]  {r["frequent_clauses"][:110]}')
    log(f'\n輸出:{out_dir}(bic.csv、holdout.csv、components.csv);逐句結果:{Path(work_dir) / "assignments.csv"}')


def _write(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k, v in row.items()})
