"""讀取各行政區的評論 Excel,套用過濾規則,產生評論與飯店清單。"""
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

FILE_PATTERN = re.compile(r'^(?P<name>.+)__(?P<id>[0-9a-f]{12})(?P<partial>_未完成)?_reviews\.xlsx$')


def compact(value):
    # 與 整理評論.py 的 compact 相同。
    return ''.join(c for c in unicodedata.normalize('NFKC', str(value or ''))
                   if not c.isspace() and not unicodedata.category(c).startswith('C'))


def exclusion(content, raw):
    # 與 整理評論.py 的 exclusion 相同,確保保留筆數能和 README 對上。
    text = compact(content)
    if not text:
        return '空白正文'
    marker = compact(raw)
    if re.search(r'由Google提供翻譯[・·•‧.｜|]*查看原文', marker):
        return 'Google翻譯標記'
    letters = [c for c in text if unicodedata.category(c)[0] in 'LN']
    if len(letters) <= 1:
        return '單字或僅符號'
    return None


def _stars(value):
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        return 0
    return number if 1 <= number <= 5 else 0


def read_hotel(path):
    """讀一個飯店檔,回傳 (保留的評論串列, 各類計數)。

    評論的 row 是原始 Excel 的列號(表頭為第 1 列),過濾後不重新編號。
    """
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        sheet = book['評論'] if '評論' in book.sheetnames else book.active
        rows = sheet.iter_rows(values_only=True)
        headers = list(next(rows))
        if 'content' not in headers:
            raise ValueError(f'{path.name} 缺少 content 欄')
        col = {name: headers.index(name) if name in headers else None
               for name in ['reviewer', 'date', 'stars', 'content', 'raw_card_text']}

        def get(values, name):
            index = col[name]
            return values[index] if index is not None and index < len(values) else None

        counts, kept, seen = Counter(), [], set()
        for row_number, values in enumerate(rows, 2):
            counts['原始筆數'] += 1
            content = get(values, 'content')
            reason = exclusion(content, get(values, 'raw_card_text'))
            if reason:
                counts[reason] += 1
                continue
            counts['整理後筆數'] += 1
            reviewer = str(get(values, 'reviewer') or '')
            # 同一飯店內,同一位評論者的相同內容視為爬蟲重複抓取。
            key = (reviewer, compact(content))
            if key in seen:
                counts['重複評論'] += 1
                continue
            seen.add(key)
            kept.append({'row': row_number, 'reviewer': reviewer,
                         'date': str(get(values, 'date') or ''),
                         'stars': _stars(get(values, 'stars')),
                         'content': str(content)})
            counts['保留筆數'] += 1
        return kept, counts
    finally:
        book.close()


def load_corpus(root, log=print):
    """掃描 root 下每個行政區資料夾。回傳 (hotels, reviews, 各區統計)。"""
    root = Path(root)
    hotels, reviews, stats = [], [], {}
    seen_ids, skipped = {}, []
    for district in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(p for p in district.glob('*_reviews.xlsx') if not p.name.startswith('~$'))
        if not files:
            continue
        totals = Counter()
        for path in files:
            match = FILE_PATTERN.match(path.name)
            if not match:
                raise ValueError(f'檔名缺少旅宿識別碼:{path}')
            if not zipfile.is_zipfile(path):
                # 例如誤上傳的 macOS 替身檔;略過並在最後列出,不讓整批中斷。
                skipped.append(f'{district.name}/{path.name}')
                continue
            hotel_id = match['id']
            if hotel_id in seen_ids:
                raise ValueError(f'旅宿識別碼重複:{path} 與 {seen_ids[hotel_id]}')
            seen_ids[hotel_id] = path
            kept, counts = read_hotel(path)
            totals.update(counts)
            totals['檔案數'] += 1
            hotel_index = len(hotels)
            hotels.append({'hotel_id': hotel_id, 'name': match['name'], 'district': district.name,
                           'partial': bool(match['partial']), 'n_reviews': len(kept)})
            for review in kept:
                review['hotel'] = hotel_index
                reviews.append(review)
        stats[district.name] = dict(totals)
        log(f'{district.name}:{totals["檔案數"]} 個檔案;原始 {totals["原始筆數"]} → '
            f'整理後 {totals["整理後筆數"]} → 去重後 {totals["保留筆數"]}')
    if skipped:
        stats['略過的無效檔案'] = skipped
        log('以下檔案不是有效的 Excel,已略過:\n  ' + '\n  '.join(skipped))
    return hotels, reviews, stats
