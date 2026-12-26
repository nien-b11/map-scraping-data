"""以 bge-m3 語意向量取代 BM25 的檢索。評論與飯店的排名方式、輸出格式都與 bm25 相同,
所以可以直接用 python -m bm25 eval 評分。需要在 .venv-cluster 環境執行:

    python -m dense build                               為索引裡每則評論計算向量
    python -m dense batch --name dense                  批次跑整份查詢集
    python -m dense batch --name dense_star_filter --star-filter on
    python -m bm25 eval --runs baseline dense           與 BM25 比較
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from bm25.batch import read_queries, relative, write_run
from bm25.engine import DEFAULT_TOPK, MODES, Index

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / 'data' / 'index'
VECTORS = ROOT / 'data' / 'processed' / 'dense' / 'reviews.npy'  # 不進版本控制
MODEL = 'BAAI/bge-m3'


def load_model(name, max_length):
    os.environ.setdefault('USE_TF', '0')  # 不載入 TensorFlow
    import torch
    from sentence_transformers import SentenceTransformer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(name, device=device)
    if device == 'cuda':
        model.half()
    model.max_seq_length = max_length
    return model


def encode(model, texts, batch_size):
    # 先依長度排序再分批,減少補齊造成的浪費;算完再排回原順序。
    order = np.argsort([len(t) for t in texts], kind='stable')
    vectors = model.encode([texts[i] for i in order], batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=len(texts) > 5000)
    out = np.empty(vectors.shape, dtype=np.float32)
    out[order] = vectors
    return out


def cmd_build(args):
    index = Index(args.index)
    started = time.time()
    model = load_model(args.model, args.max_length)
    vectors = encode(model, [text[2] for text in index.texts], args.batch_size)
    args.vectors.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.vectors, vectors.astype(np.float16))
    print(f'向量 {vectors.shape} 已存到 {args.vectors},耗時 {time.time() - started:.0f} 秒')


def cmd_batch(args):
    index = Index(args.index)
    if not args.vectors.is_file():
        raise SystemExit(f'找不到 {args.vectors}。請先執行 python -m dense build')
    reviews = np.load(args.vectors).astype(np.float32)
    if len(reviews) != index.n_docs:
        raise SystemExit('向量數與索引的評論數不同,請重新執行 python -m dense build')
    queries = read_queries(args.queries)
    started = time.time()
    model = load_model(args.model, args.max_length)
    vectors = dict(zip((q['query_id'] for q in queries),
                       encode(model, [q['query'] for q in queries], args.batch_size)))

    def score(query, mode):
        # 餘弦相似度;不符合星等模式的評論分數為 0,與 BM25 的處理相同。
        scores = (reviews @ vectors[query['query_id']]).astype(np.float64)
        star_range = MODES[mode]
        if star_range:
            scores[(index.stars < star_range[0]) | (index.stars > star_range[1])] = 0.0
        return scores

    out = args.out / args.name
    config = {'queries': relative(args.queries), 'n_queries': len(queries), 'scorer': 'dense',
              'model': args.model, 'max_length': args.max_length, 'topk': args.topk,
              'star_filter': args.star_filter, 'hotels': args.hotels, 'reviews': args.reviews,
              'n_docs': index.n_docs}
    write_run(index, queries, score, out, args.star_filter, args.hotels, args.reviews, args.topk, config)
    print(f'完成 {len(queries)} 筆查詢,耗時 {time.time() - started:.1f} 秒。輸出:{out}')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m dense', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    def common(sub):
        sub.add_argument('--index', type=Path, default=INDEX)
        sub.add_argument('--vectors', type=Path, default=VECTORS)
        sub.add_argument('--model', default=MODEL)
        sub.add_argument('--max-length', type=int, default=512, help='每段文字最多取幾個 token')
        sub.add_argument('--batch-size', type=int, default=64)

    build = commands.add_parser('build', help='為每則評論計算向量')
    common(build)
    build.set_defaults(run=cmd_build)

    batch = commands.add_parser('batch', help='批次跑查詢集')
    common(batch)
    batch.add_argument('--queries', type=Path, default=ROOT / 'queries' / 'queries.csv')
    batch.add_argument('--out', type=Path, default=ROOT / 'runs')
    batch.add_argument('--name', required=True)
    batch.add_argument('--star-filter', choices=['on', 'off'], default='off')
    batch.add_argument('--reviews', type=int, default=100, help='每筆查詢輸出的評論排名深度')
    batch.add_argument('--topk', type=int, default=DEFAULT_TOPK, help='每間飯店計入的評論數')
    batch.add_argument('--hotels', type=int, default=10, help='回傳飯店數')
    batch.set_defaults(run=cmd_batch)

    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
