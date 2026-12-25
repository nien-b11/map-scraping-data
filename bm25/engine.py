"""倒排索引、BM25 計分、飯店層級聚合。"""
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from .text import tokenize

# 星等過濾模式:all 不過濾;recommend 只計 4 星以上;avoid 只計 2 星以下。
MODES = {'all': None, 'recommend': (4, 5), 'avoid': (1, 2)}
DEFAULT_K1, DEFAULT_B, DEFAULT_TOPK = 1.5, 0.75, 10


def build_index(hotels, reviews, stats, out_dir, log=print):
    """建立倒排索引並存檔。postings 依詞排列:indptr[t]:indptr[t+1] 為詞 t 的文件與詞頻。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 索引可由原始資料重建,不進版本控制。
    (out_dir / '.gitignore').write_text('*\n', encoding='utf-8')

    vocab = {}
    term_ids, doc_ids, tfs = [], [], []
    doc_len = np.zeros(len(reviews), dtype=np.int32)
    for doc, review in enumerate(reviews):
        tokens = tokenize(review['content'])
        doc_len[doc] = len(tokens)
        for term, tf in Counter(tokens).items():
            term_ids.append(vocab.setdefault(term, len(vocab)))
            doc_ids.append(doc)
            tfs.append(tf)
    term_ids = np.asarray(term_ids, dtype=np.int32)
    order = np.argsort(term_ids, kind='stable')  # 穩定排序,同一詞內文件編號遞增
    indptr = np.zeros(len(vocab) + 1, dtype=np.int64)
    np.cumsum(np.bincount(term_ids, minlength=len(vocab)), out=indptr[1:])

    np.savez(out_dir / 'index.npz',
             indptr=indptr,
             doc_ids=np.asarray(doc_ids, dtype=np.int32)[order],
             tfs=np.asarray(tfs, dtype=np.int32)[order],
             doc_len=doc_len,
             hotel_of=np.asarray([r['hotel'] for r in reviews], dtype=np.int32),
             stars=np.asarray([r['stars'] for r in reviews], dtype=np.int8),
             rows=np.asarray([r['row'] for r in reviews], dtype=np.int32))
    terms = sorted(vocab, key=vocab.get)
    (out_dir / 'vocab.json').write_text(json.dumps(terms, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'hotels.json').write_text(json.dumps(hotels, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'reviews.json').write_text(json.dumps(
        [[r['reviewer'], r['date'], r['content']] for r in reviews], ensure_ascii=False), encoding='utf-8')
    (out_dir / 'stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding='utf-8')

    # 人可讀的評論總表,供標註資料以 review_id 對接。
    with (out_dir / 'reviews.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['review_id', 'hotel_id', 'hotel_name', 'district', 'row', 'reviewer', 'stars', 'date', 'content'])
        for r in reviews:
            h = hotels[r['hotel']]
            writer.writerow([f'{h["hotel_id"]}:{r["row"]}', h['hotel_id'], h['name'], h['district'],
                             r['row'], r['reviewer'], r['stars'], r['date'], r['content']])
    log(f'索引完成:{len(hotels)} 間飯店、{len(reviews)} 則評論、{len(vocab)} 個詞、'
        f'平均長度 {doc_len.mean():.1f} 個 token。輸出:{out_dir}')


class Index:
    def __init__(self, index_dir):
        index_dir = Path(index_dir)
        if not (index_dir / 'index.npz').is_file():
            raise SystemExit(f'找不到索引:{index_dir}。請先執行 python -m bm25 build')
        data = np.load(index_dir / 'index.npz')
        self.indptr, self.doc_ids, self.tfs = data['indptr'], data['doc_ids'], data['tfs']
        self.doc_len = data['doc_len'].astype(np.float64)
        self.hotel_of, self.stars, self.rows = data['hotel_of'], data['stars'], data['rows']
        terms = json.loads((index_dir / 'vocab.json').read_text(encoding='utf-8'))
        self.vocab = {term: i for i, term in enumerate(terms)}
        self.hotels = json.loads((index_dir / 'hotels.json').read_text(encoding='utf-8'))
        self._texts_path = index_dir / 'reviews.json'
        self._texts = None
        self.n_docs = len(self.doc_len)
        self.avgdl = float(self.doc_len.mean())
        self.df = np.diff(self.indptr)

    @property
    def texts(self):
        """[reviewer, date, content] 串列;只有顯示評論時才載入。"""
        if self._texts is None:
            self._texts = json.loads(self._texts_path.read_text(encoding='utf-8'))
        return self._texts

    def review_id(self, doc):
        return f'{self.hotels[self.hotel_of[doc]]["hotel_id"]}:{self.rows[doc]}'

    def idf(self, term_id):
        # Lucene 式 IDF,恆為正。
        df = float(self.df[term_id])
        return math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score(self, query, k1=DEFAULT_K1, b=DEFAULT_B, mode='all'):
        """回傳每則評論的 BM25 分數;不符合星等模式的評論分數為 0。"""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        norm = k1 * (1.0 - b + b * self.doc_len / self.avgdl)
        for term, qtf in Counter(tokenize(query)).items():
            term_id = self.vocab.get(term)
            if term_id is None:
                continue
            start, end = self.indptr[term_id], self.indptr[term_id + 1]
            docs = self.doc_ids[start:end]
            tf = self.tfs[start:end]
            scores[docs] += qtf * self.idf(term_id) * tf * (k1 + 1.0) / (tf + norm[docs])
        star_range = MODES[mode]
        if star_range:
            scores[(self.stars < star_range[0]) | (self.stars > star_range[1])] = 0.0
        return scores

    def rank_reviews(self, scores, n):
        """分數最高的 n 則評論(分數相同時文件編號小者在前)。"""
        hits = np.flatnonzero(scores > 0)
        order = hits[np.lexsort((hits, -scores[hits]))][:n]
        return [(int(doc), float(scores[doc])) for doc in order]

    def rank_hotels(self, scores, n, topk=DEFAULT_TOPK):
        """每間飯店取分數最高的 topk 則評論加總。topk=0 表示全部加總,topk=1 等同取最大值。

        回傳 [(飯店索引, 飯店分數, 命中評論數, [(評論文件編號, 分數), ...證據評論])]。
        """
        hits = np.flatnonzero(scores > 0)
        if not hits.size:
            return []
        order = np.lexsort((hits, -scores[hits], self.hotel_of[hits]))
        hits = hits[order]
        hotel, score = self.hotel_of[hits], scores[hits]
        starts = np.flatnonzero(np.r_[True, hotel[1:] != hotel[:-1]])
        sizes = np.diff(np.r_[starts, len(hotel)])
        rank_in_hotel = np.arange(len(hotel)) - np.repeat(starts, sizes)
        keep = rank_in_hotel < topk if topk else np.ones(len(hotel), dtype=bool)
        hotel_ids = hotel[starts]
        totals = np.add.reduceat(np.where(keep, score, 0.0), starts)
        best = np.lexsort((hotel_ids, -totals))[:n]
        results = []
        for i in best:
            shown = min(sizes[i], topk or DEFAULT_TOPK)
            evidence = [(int(hits[j]), float(score[j])) for j in range(starts[i], starts[i] + shown)]
            results.append((int(hotel_ids[i]), float(totals[i]), int(sizes[i]), evidence))
        return results
