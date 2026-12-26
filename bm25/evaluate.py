"""以 hotel_reviews.csv 的大面向標註,為批次結果計算檢索指標。

相關性定義(三種口徑,分開報告):
    aspect    評論的大面向與查詢的大面向相同即相關(主要口徑)。
    polarity  另外要求星等與查詢極性一致:正向查詢 4 星以上,負面查詢 1 至 2 星。
              star_filter 的輸出先天符合星等條件,不能單看這個口徑比較兩組結果。
    reliable  同 aspect,但先把標為「需要複查」的評論從排名中拿掉,檢查結論是否受可疑標註影響。

標註只到大面向,查詢是子面向,所以量到的是「面向命中率」,比真正的相關性寬鬆。
相關評論數遠多於輸出深度,因此不計算 Recall 與 MAP。
"""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .corpus import compact

VARIANTS = {'aspect': '面向', 'polarity': '面向+星等', 'reliable': '面向(排除待複查)'}
METRICS = ['p@10', 'p@100', 'ndcg@10', 'mrr', 'evidence']
COLUMNS = [f'{variant}_{metric}' for variant in VARIANTS for metric in METRICS + ['chance']]
_DISCOUNT = 1.0 / np.log2(np.arange(2, 12))  # 名次 1 到 10 的折扣
BOOTSTRAP_SAMPLES = 10000


def load_labels(index, labels_path):
    """把標註對接到索引的文件編號。回傳 (各文件的大面向, 各文件是否待複查)。

    兩份資料的列號定義不同(標註檔為整理後列號,索引為原始列號),
    所以用「飯店識別碼 + 去除空白後的內文」對接。
    """
    labels = {}
    csv.field_size_limit(2 ** 31 - 1)
    with Path(labels_path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = (row['hotel_id'], compact(row['content']))
            needs_review = row['needs_review'] == '是'
            previous = labels.get(key)
            if previous is None:
                labels[key] = (row['category_id'], needs_review)
            elif previous[0] != row['category_id']:
                raise ValueError(f'同一則評論有不同的類別標註:{row["review_id"]}')
            elif needs_review and not previous[1]:
                labels[key] = (previous[0], True)
    category = np.empty(index.n_docs, dtype='U3')
    needs_review = np.zeros(index.n_docs, dtype=bool)
    missing = 0
    for doc, text in enumerate(index.texts):
        label = labels.get((index.hotels[index.hotel_of[doc]]['hotel_id'], compact(text[2])))
        if label is None:
            missing += 1
            category[doc] = ''
        else:
            category[doc], needs_review[doc] = label
    if missing:
        raise ValueError(f'索引中有 {missing} 則評論在標註檔找不到對應,請確認兩者來自同一批資料。')
    return category, needs_review


class Judge:
    """依查詢的大面向與極性,判斷文件是否相關。"""

    def __init__(self, index, category, needs_review):
        self.category, self.eligible = category, ~needs_review
        stars = index.stars
        self.star_ok = {'positive': stars >= 4, 'negative': (stars >= 1) & (stars <= 2)}
        self._cache = {}

    def masks(self, aspect, polarity):
        """回傳 {口徑: (相關遮罩, 可計入遮罩, 相關總數, 隨機基準)}。"""
        key = (aspect, polarity)
        if key not in self._cache:
            same = self.category == aspect
            everything = np.ones(len(same), dtype=bool)
            result = {}
            for variant, relevant, pool in [
                    ('aspect', same, everything),
                    ('polarity', same & self.star_ok[polarity], everything),
                    ('reliable', same & self.eligible, self.eligible)]:
                total = int(relevant.sum())
                result[variant] = (relevant, pool, total, total / int(pool.sum()))
            self._cache[key] = result
        return self._cache[key]


def rank_metrics(relevant, total_relevant, condensed):
    """relevant 為依名次排列的布林陣列。condensed 表示排名已先剔除部分文件,
    此時 P@k 的分母改用實際剩下的筆數,避免因剔除而機械性偏低。"""
    result = {}
    for k in (10, 100):
        size = min(k, len(relevant)) if condensed else k
        result[f'p@{k}'] = float(relevant[:k].sum()) / size if size else 0.0
    top = relevant[:10]
    ideal = _DISCOUNT[:min(10, total_relevant)].sum()
    result['ndcg@10'] = float((top * _DISCOUNT[:len(top)]).sum() / ideal) if ideal else 0.0
    hits = np.flatnonzero(relevant)
    result['mrr'] = 1.0 / (hits[0] + 1) if hits.size else 0.0
    return result


def _read_run(run_dir, doc_of):
    """回傳 (各查詢的評論排名, 各查詢所有上榜飯店的證據評論),內容皆為文件編號陣列。"""
    def to_doc(review_id):
        try:
            return doc_of[review_id]
        except KeyError:
            raise SystemExit(f'{run_dir} 內的評論 {review_id} 不在索引中;請用目前的索引重跑 batch。')

    ranking, evidence = defaultdict(list), defaultdict(list)
    with (run_dir / 'reviews.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            ranking[row['query_id']].append((int(row['rank']), to_doc(row['review_id'])))
    with (run_dir / 'hotels.csv').open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            for item in filter(None, row['evidence'].split(';')):
                evidence[row['query_id']].append(to_doc(item.rsplit('=', 1)[0]))
    ranking = {q: np.asarray([doc for _, doc in sorted(items)], dtype=np.int64) for q, items in ranking.items()}
    evidence = {q: np.asarray(docs, dtype=np.int64) for q, docs in evidence.items()}
    return ranking, evidence


def evaluate_run(run_dir, queries, judge, doc_of):
    """回傳每筆查詢的指標列(dict)。沒有任何輸出的查詢各項指標記為 0。"""
    ranking, evidence = _read_run(run_dir, doc_of)
    empty = np.zeros(0, dtype=np.int64)
    rows = []
    for query in queries:
        row = {name: query[name] for name in ['query_id', 'aspect', 'sub_aspect', 'polarity', 'split']}
        ranked = ranking.get(query['query_id'], empty)
        shown = evidence.get(query['query_id'], empty)
        for variant, (relevant, pool, total, chance) in judge.masks(query['aspect'], query['polarity']).items():
            condensed = variant == 'reliable'
            docs = ranked[pool[ranked]] if condensed else ranked
            values = rank_metrics(relevant[docs], total, condensed)
            counted = shown[pool[shown]]
            values['evidence'] = float(relevant[counted].mean()) if counted.size else 0.0
            values['chance'] = chance
            row.update({f'{variant}_{name}': value for name, value in values.items()})
        rows.append(row)
    return rows


def groups_of(rows):
    """回傳 [(範圍, 群組名稱, 列索引)]。面向與子面向只看 test,保留 dev 給調參。"""
    def pick(condition):
        return [i for i, row in enumerate(rows) if condition(row)]

    test = lambda row: row['split'] == 'test'
    groups = [('整體', 'test 全部', pick(test)),
              ('切分×極性', 'dev 正向', pick(lambda r: r['split'] == 'dev')),
              ('切分×極性', 'test 正向', pick(lambda r: test(r) and r['polarity'] == 'positive')),
              ('切分×極性', 'test 負面', pick(lambda r: test(r) and r['polarity'] == 'negative'))]
    for scope, field in [('大面向(test)', 'aspect'), ('子面向(test)', 'sub_aspect')]:
        for value in sorted({row[field] for row in rows}):
            groups.append((scope, value, pick(lambda r, f=field, v=value: test(r) and r[f] == v)))
    return [group for group in groups if group[2]]


def summarize(rows):
    matrix = np.asarray([[row[column] for column in COLUMNS] for row in rows], dtype=np.float64)
    summary = []
    for scope, name, members in groups_of(rows):
        means = matrix[members].mean(axis=0)
        for v, variant in enumerate(VARIANTS):
            block = means[v * (len(METRICS) + 1):(v + 1) * (len(METRICS) + 1)]
            summary.append({'scope': scope, 'group': name, 'n_queries': len(members), 'variant': variant,
                            **{metric: block[m] for m, metric in enumerate(METRICS)}, 'chance': block[-1]})
    return summary


def compare(rows_a, rows_b, seed=0):
    """成對 bootstrap:對每筆查詢取 b 減 a 的指標差,回傳平均差與 95% 信賴區間。"""
    rng = np.random.default_rng(seed)
    result = []
    for scope, name, members in groups_of(rows_a):
        if scope == '子面向(test)':  # 每組只有 30 筆且檢定次數多,不做
            continue
        samples = rng.integers(0, len(members), size=(BOOTSTRAP_SAMPLES, len(members)))
        for variant in VARIANTS:
            for metric in METRICS:
                column = f'{variant}_{metric}'
                a = np.asarray([rows_a[i][column] for i in members])
                b = np.asarray([rows_b[i][column] for i in members])
                low, high = np.percentile((b - a)[samples].mean(axis=1), [2.5, 97.5])
                result.append({'scope': scope, 'group': name, 'n_queries': len(members), 'variant': variant,
                               'metric': metric, 'mean_a': a.mean(), 'mean_b': b.mean(),
                               'diff': (b - a).mean(), 'ci_low': low, 'ci_high': high,
                               'significant': '是' if low > 0 or high < 0 else '否'})
    return result


def _write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k, v in row.items()})


def _pad(text, width):
    # 中日韓字元佔兩格,讓表格在終端機對齊。
    return text + ' ' * max(0, width - sum(2 if ord(c) > 0x2e7f else 1 for c in text))


def _print_summary(name, summary):
    print(f'\n=== {name} ===')
    for variant, title in VARIANTS.items():
        print(f'\n[{title}]')
        print(_pad('群組', 14) + f'{"查詢數":>5}' + ''.join(f'{m:>10}' for m in METRICS) + f'{"隨機基準":>8}')
        for row in summary:
            if row['variant'] != variant or row['scope'] == '子面向(test)':
                continue
            if variant != 'aspect' and row['scope'] == '大面向(test)':
                continue  # 其他口徑只印彙總,細項見 eval_summary.csv
            print(_pad(row['group'], 14) + f'{row["n_queries"]:>8}'
                  + ''.join(f'{row[m]:>10.3f}' for m in METRICS) + f'{row["chance"]:>12.4f}')


def _print_compare(name_a, name_b, result):
    print(f'\n=== {name_b} 減 {name_a}(test,成對 bootstrap 95% 信賴區間;* 表示區間不含 0)===')
    for variant, title in VARIANTS.items():
        print(f'\n[{title}]')
        print(_pad('群組', 14) + ''.join(f'{m:>26}' for m in ['p@10', 'ndcg@10', 'evidence']))
        for scope, group in dict.fromkeys((r['scope'], r['group']) for r in result):
            if group == 'dev 正向':
                continue
            cells = []
            for metric in ['p@10', 'ndcg@10', 'evidence']:
                r = next(x for x in result if (x['group'], x['variant'], x['metric']) == (group, variant, metric))
                mark = '*' if r['significant'] == '是' else ' '
                cells.append(f'{r["diff"]:+.3f} [{r["ci_low"]:+.3f},{r["ci_high"]:+.3f}]{mark}'.rjust(26))
            print(_pad(group, 14) + ''.join(cells))


def run(index, labels_path, queries_path, runs_dir, names, log=print):
    with Path(queries_path).open(encoding='utf-8-sig', newline='') as handle:
        queries = list(csv.DictReader(handle))
    for query in queries:
        query.setdefault('split', 'test')
        if query.get('polarity') not in ('positive', 'negative'):
            query['polarity'] = 'positive'
    log('對接標註…')
    category, needs_review = load_labels(index, labels_path)
    judge = Judge(index, category, needs_review)
    doc_of = {index.review_id(doc): doc for doc in range(index.n_docs)}
    results = {}
    for name in names:
        run_dir = Path(runs_dir) / name
        if not (run_dir / 'reviews.csv').is_file():
            raise SystemExit(f'找不到 {run_dir / "reviews.csv"}。請先執行 python -m bm25 batch --name {name}')
        rows = evaluate_run(run_dir, queries, judge, doc_of)
        summary = summarize(rows)
        _write(run_dir / 'eval_queries.csv', rows)
        _write(run_dir / 'eval_summary.csv', summary)
        _print_summary(name, summary)
        results[name] = rows
    for other in names[1:]:
        result = compare(results[names[0]], results[other])
        _write(Path(runs_dir) / f'compare_{names[0]}_vs_{other}.csv', result)
        _print_compare(names[0], other, result)
    log(f'\n每筆查詢的指標:{runs_dir}/<名稱>/eval_queries.csv;各群組彙總:eval_summary.csv')
    return results
