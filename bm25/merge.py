"""把 hotel_reviews.csv 的面向標註與索引的評論編號合併成一份總表。

兩份資料的列號定義不同:標註檔的 source_row 是整理後檔案的列號,
索引的 row 是原始 Excel 的列號。這裡用「飯店識別碼 + 去除空白後的內文」對接;
同一飯店內文相同的多則評論,優先配對星等與日期相同者,其餘依列號順序配對。
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .corpus import compact

FIELDS = ['review_id', 'label_id', 'district', 'hotel_id', 'hotel_name', 'source_file',
          'original_row', 'cleaned_row', 'date', 'stars', 'content',
          'category_id', 'category_name', 'label_basis', 'matched_terms', 'needs_review', 'in_index']


def merge(index, labels_path, out_path, log=print):
    """每則標註一列,依標註檔順序輸出。回傳統計(Counter)。

    review_id 為索引與批次結果使用的編號(飯店識別碼:原始列號)。
    索引建立時會去掉同一評論者的重複內文,這些評論的 in_index 為「否」、review_id 留空。
    """
    docs_of = defaultdict(list)
    for doc, text in enumerate(index.texts):
        docs_of[(index.hotels[index.hotel_of[doc]]['hotel_id'], compact(text[2]))].append(doc)

    csv.field_size_limit(2 ** 31 - 1)
    with Path(labels_path).open(encoding='utf-8-sig', newline='') as handle:
        labels = list(csv.DictReader(handle))
    rows_of = defaultdict(list)
    for position, row in enumerate(labels):
        rows_of[(row['hotel_id'], compact(row['content']))].append(position)

    doc_for = {}
    counts = Counter()
    for key, positions in rows_of.items():
        free = list(docs_of.get(key, []))
        positions = sorted(positions, key=lambda p: int(labels[p]['source_row']))
        for exact in (True, False):
            for position in positions:
                if position in doc_for or not free:
                    continue
                row = labels[position]
                for doc in free:
                    same = str(index.stars[doc]) == row['stars'] and index.texts[doc][1] == row['date']
                    if same or not exact:
                        doc_for[position] = doc
                        free.remove(doc)
                        counts['星等或日期不同'] += not same
                        break
        counts['索引有、標註沒有'] += len(free)
    counts['索引有、標註沒有'] += sum(len(docs) for key, docs in docs_of.items() if key not in rows_of)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(out_path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for position, row in enumerate(labels):
            doc = doc_for.get(position)
            counts['總筆數'] += 1
            counts['已對接索引' if doc is not None else '不在索引(重複評論)'] += 1
            writer.writerow({
                'review_id': index.review_id(doc) if doc is not None else '',
                'label_id': row['review_id'], 'district': row['district'], 'hotel_id': row['hotel_id'],
                'hotel_name': row['hotel_name'], 'source_file': row['source_file'],
                'original_row': int(index.rows[doc]) if doc is not None else '',
                'cleaned_row': row['source_row'], 'date': row['date'], 'stars': row['stars'],
                'content': row['content'], 'category_id': row['category_id'],
                'category_name': row['category_name'], 'label_basis': row['label_basis'],
                'matched_terms': row['matched_terms'], 'needs_review': row['needs_review'],
                'in_index': '是' if doc is not None else '否'})
    log(f'輸出 {counts["總筆數"]} 筆:已對接索引 {counts["已對接索引"]}、'
        f'不在索引(重複評論){counts["不在索引(重複評論)"]}、索引有而標註沒有 {counts["索引有、標註沒有"]}、'
        f'對接後星等或日期不同 {counts["星等或日期不同"]}。輸出:{out_path}')
    return counts
