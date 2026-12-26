"""命令列入口。在專案根目錄執行:

    python -m bm25 build                      建立索引
    python -m bm25 query "希望房間隔音好"       單一查詢
    python -m bm25 batch --name baseline      批次跑整份查詢集
    python -m bm25 split                      為查詢集標上調參/測試切分
    python -m bm25 verify                     與 bm25s 套件比對分數
    python -m bm25 merge                      合併面向標註與索引編號成一份總表
    python -m bm25 eval --runs baseline star_filter   以面向標註為批次結果評分
    python -m bm25 serve                      啟動網頁介面
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from .corpus import load_corpus
from .engine import DEFAULT_B, DEFAULT_K1, DEFAULT_TOPK, MODES, Index, build_index
from .text import tokenize

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'data' / 'raw'                                  # 各行政區的評論 Excel
INDEX = ROOT / 'data' / 'index'                              # 建好的索引(不進版本控制)
LABELS = ROOT / 'data' / 'labels' / 'hotel_reviews.csv'      # 面向標註
MERGED = ROOT / 'data' / 'processed' / 'reviews_merged.csv'  # 標註與索引編號的總表(不進版本控制)
MODE_TITLES = {'all': '相關飯店(不分星等)',
               'recommend': '推薦飯店(只計 4 星以上評論)',
               'avoid': '避雷名單:以下是被提到這個問題的飯店(只計 2 星以下評論)'}


def add_scoring_options(parser):
    parser.add_argument('--index', type=Path, default=INDEX, help='索引資料夾')
    parser.add_argument('--k1', type=float, default=DEFAULT_K1)
    parser.add_argument('--b', type=float, default=DEFAULT_B)
    parser.add_argument('--topk', type=int, default=DEFAULT_TOPK,
                        help='每間飯店計入的評論數;0 為全部加總,1 等同取最大值')
    parser.add_argument('--hotels', type=int, default=10, help='回傳飯店數')


def cmd_build(args):
    started = time.time()
    hotels, reviews, stats = load_corpus(args.data)
    build_index(hotels, reviews, stats, args.index)
    print(f'耗時 {time.time() - started:.0f} 秒')


def cmd_query(args):
    index = Index(args.index)
    scores = index.score(args.text, args.k1, args.b, args.mode)
    results = index.rank_hotels(scores, args.hotels, args.topk)
    print(f'查詢:{args.text}\n{MODE_TITLES[args.mode]}\n')
    if not results:
        print('沒有命中任何評論。')
    for rank, (hotel, total, matched, evidence) in enumerate(results, 1):
        info = index.hotels[hotel]
        print(f'{rank}. {info["name"]}({info["district"]})  分數 {total:.2f}  命中 {matched} 則')
        for doc, score in evidence[:args.evidence]:
            content = ' '.join(index.texts[doc][2].split())
            if len(content) > args.width:
                content = content[:args.width] + '…'
            print(f'     [{score:.2f}|{index.stars[doc]}星|{index.review_id(doc)}] {content}')


def cmd_batch(args):
    index = Index(args.index)
    with args.queries.open(encoding='utf-8-sig', newline='') as handle:
        queries = list(csv.DictReader(handle))
    out = args.out / args.name
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (out / 'hotels.csv').open('w', encoding='utf-8-sig', newline='') as hotel_file, \
            (out / 'reviews.csv').open('w', encoding='utf-8-sig', newline='') as review_file:
        hotel_writer, review_writer = csv.writer(hotel_file), csv.writer(review_file)
        hotel_writer.writerow(['query_id', 'mode', 'rank', 'hotel_id', 'hotel_name', 'district',
                               'score', 'matched_reviews', 'evidence'])
        review_writer.writerow(['query_id', 'mode', 'rank', 'review_id', 'hotel_id', 'stars', 'score'])
        for query in queries:
            if args.star_filter == 'on':
                mode = 'avoid' if query.get('polarity') == 'negative' else 'recommend'
            else:
                mode = 'all'
            scores = index.score(query['query'], args.k1, args.b, mode)
            for rank, (hotel, total, matched, evidence) in enumerate(
                    index.rank_hotels(scores, args.hotels, args.topk), 1):
                info = index.hotels[hotel]
                hotel_writer.writerow([query['query_id'], mode, rank, info['hotel_id'], info['name'],
                                       info['district'], f'{total:.4f}', matched,
                                       ';'.join(f'{index.review_id(d)}={s:.4f}' for d, s in evidence)])
            for rank, (doc, score) in enumerate(index.rank_reviews(scores, args.reviews), 1):
                review_writer.writerow([query['query_id'], mode, rank, index.review_id(doc),
                                        index.hotels[index.hotel_of[doc]]['hotel_id'],
                                        index.stars[doc], f'{score:.4f}'])
    # 紀錄相對於專案根目錄的路徑,避免把本機的絕對路徑寫進輸出。
    try:
        queries_path = args.queries.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        queries_path = args.queries.name
    config = {'queries': queries_path, 'n_queries': len(queries), 'k1': args.k1, 'b': args.b,
              'topk': args.topk, 'star_filter': args.star_filter, 'hotels': args.hotels,
              'reviews': args.reviews, 'n_docs': index.n_docs}
    (out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成 {len(queries)} 筆查詢,耗時 {time.time() - started:.1f} 秒。輸出:{out}')


def cmd_split(args):
    with args.queries.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in rows:
        row['split'] = 'test'
        if row.get('polarity', 'positive') == 'positive':
            groups[row['sub_aspect']].append(row)
    rng = random.Random(args.seed)
    for sub_aspect in sorted(groups):
        for row in rng.sample(groups[sub_aspect], args.dev):
            row['split'] = 'dev'
    fields = [name for name in rows[0] if name != 'split']
    fields.insert(fields.index('query'), 'split')
    with args.queries.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'調參 {sum(r["split"] == "dev" for r in rows)} 筆,測試 {sum(r["split"] == "test" for r in rows)} 筆。')


def cmd_verify(args):
    try:
        import bm25s
    except ImportError:
        raise SystemExit('需要先安裝 bm25s:pip install bm25s')
    import numpy as np
    index = Index(args.index)
    with args.queries.open(encoding='utf-8-sig', newline='') as handle:
        queries = [row['query'] for row in csv.DictReader(handle)]
    queries = random.Random(0).sample(queries, min(args.n, len(queries)))
    print(f'以 bm25s 重建索引({index.n_docs} 則評論)…')
    retriever = bm25s.BM25(method='lucene', k1=args.k1, b=args.b)
    retriever.index([tokenize(text[2]) for text in index.texts], show_progress=False)
    worst, mismatched = 0.0, 0
    for query in queries:
        mine = index.score(query, args.k1, args.b)
        tokens = tokenize(query)
        theirs = np.zeros(index.n_docs)
        known = [t for t in tokens if t in retriever.vocab_dict]
        if known:
            theirs = np.asarray(retriever.get_scores(known), dtype=np.float64)
        # bm25s 的 lucene 變體省略分子的 (k1 + 1),排名不受影響;比對時乘回來。
        theirs = theirs * (args.k1 + 1.0)
        difference = float(np.abs(mine - theirs).max())
        worst = max(worst, difference)
        top_mine = [d for d, _ in index.rank_reviews(mine, 20)]
        top_theirs = [d for d, _ in index.rank_reviews(theirs, 20)]
        if top_mine != top_theirs:
            mismatched += 1
    print(f'比對 {len(queries)} 筆查詢:分數最大絕對差 {worst:.2e};前 20 名不一致的查詢 {mismatched} 筆。')


def cmd_merge(args):
    from .merge import merge
    merge(Index(args.index), args.labels, args.output)


def cmd_eval(args):
    from .evaluate import run
    run(Index(args.index), args.labels, args.queries, args.out, args.runs)


def cmd_serve(args):
    from .server import serve
    serve(args.index, args.web, args.queries, args.port, open_browser=not args.no_browser)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m bm25', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    build = commands.add_parser('build', help='讀取評論 Excel 並建立索引')
    build.add_argument('--data', type=Path, default=RAW, help='放各行政區資料夾的位置')
    build.add_argument('--index', type=Path, default=INDEX)
    build.set_defaults(run=cmd_build)

    query = commands.add_parser('query', help='單一查詢')
    query.add_argument('text')
    query.add_argument('--mode', choices=list(MODES), default='all')
    query.add_argument('--evidence', type=int, default=3, help='每間飯店顯示的證據評論數')
    query.add_argument('--width', type=int, default=90, help='評論顯示字數上限')
    add_scoring_options(query)
    query.set_defaults(run=cmd_query)

    batch = commands.add_parser('batch', help='批次跑查詢集')
    batch.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv')
    batch.add_argument('--out', type=Path, default=ROOT / 'runs')
    batch.add_argument('--name', required=True, help='本次執行的名稱,作為輸出子資料夾')
    batch.add_argument('--star-filter', choices=['on', 'off'], default='off',
                       help='on:正向查詢只計 4 星以上、負面查詢只計 2 星以下')
    batch.add_argument('--reviews', type=int, default=100, help='每筆查詢輸出的評論排名深度')
    add_scoring_options(batch)
    batch.set_defaults(run=cmd_batch)

    split = commands.add_parser('split', help='為查詢集加上 split 欄(dev/test)')
    split.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv')
    split.add_argument('--dev', type=int, default=5, help='每個子面向抽幾筆正向查詢調參')
    split.add_argument('--seed', type=int, default=42)
    split.set_defaults(run=cmd_split)

    verify = commands.add_parser('verify', help='與 bm25s 比對分數')
    verify.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv')
    verify.add_argument('--n', type=int, default=50, help='抽樣查詢數')
    add_scoring_options(verify)
    verify.set_defaults(run=cmd_verify)

    merged = commands.add_parser('merge', help='合併 hotel_reviews.csv 的標註與索引的評論編號')
    merged.add_argument('--labels', type=Path, default=LABELS)
    merged.add_argument('--output', type=Path, default=MERGED)
    merged.add_argument('--index', type=Path, default=INDEX)
    merged.set_defaults(run=cmd_merge)

    evaluate = commands.add_parser('eval', help='以 hotel_reviews.csv 的面向標註為批次結果評分')
    evaluate.add_argument('--runs', nargs='+', required=True,
                          help='要評分的批次名稱;給兩個以上時,其餘各組會與第一組做成對比較')
    evaluate.add_argument('--labels', type=Path, default=LABELS)
    evaluate.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv')
    evaluate.add_argument('--out', type=Path, default=ROOT / 'runs', help='批次結果所在的資料夾')
    evaluate.add_argument('--index', type=Path, default=INDEX)
    evaluate.set_defaults(run=cmd_eval)

    web = commands.add_parser('serve', help='啟動網頁介面')
    web.add_argument('--index', type=Path, default=INDEX)
    web.add_argument('--web', type=Path, default=ROOT / 'web', help='放 index.html 的資料夾')
    web.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv', help='隨機範例的來源')
    web.add_argument('--port', type=int, default=8000)
    web.add_argument('--no-browser', action='store_true', help='不要自動開啟瀏覽器')
    web.set_defaults(run=cmd_serve)

    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
