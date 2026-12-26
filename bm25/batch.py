"""把一整份查詢集的排名寫成批次結果。計分方式由呼叫端提供,BM25 與語意向量檢索共用同一種輸出格式。"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def mode_of(query, star_filter):
    if star_filter != 'on':
        return 'all'
    return 'avoid' if query.get('polarity') == 'negative' else 'recommend'


def read_queries(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def write_run(index, queries, score, out, star_filter, n_hotels, n_reviews, topk, config):
    """score(查詢列, 星等模式) 回傳每則評論的分數;0 分以下的評論不列入排名。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'hotels.csv').open('w', encoding='utf-8-sig', newline='') as hotel_file, \
            (out / 'reviews.csv').open('w', encoding='utf-8-sig', newline='') as review_file:
        hotel_writer, review_writer = csv.writer(hotel_file), csv.writer(review_file)
        hotel_writer.writerow(['query_id', 'mode', 'rank', 'hotel_id', 'hotel_name', 'district',
                               'score', 'matched_reviews', 'evidence'])
        review_writer.writerow(['query_id', 'mode', 'rank', 'review_id', 'hotel_id', 'stars', 'score'])
        for query in queries:
            mode = mode_of(query, star_filter)
            scores = score(query, mode)
            for rank, (hotel, total, matched, evidence) in enumerate(
                    index.rank_hotels(scores, n_hotels, topk), 1):
                info = index.hotels[hotel]
                hotel_writer.writerow([query['query_id'], mode, rank, info['hotel_id'], info['name'],
                                       info['district'], f'{total:.4f}', matched,
                                       ';'.join(f'{index.review_id(d)}={s:.4f}' for d, s in evidence)])
            for rank, (doc, value) in enumerate(index.rank_reviews(scores, n_reviews), 1):
                review_writer.writerow([query['query_id'], mode, rank, index.review_id(doc),
                                        index.hotels[index.hotel_of[doc]]['hotel_id'],
                                        index.stars[doc], f'{value:.4f}'])
    (out / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')


def relative(path):
    """相對於專案根目錄的路徑,避免把本機的絕對路徑寫進輸出。"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name
