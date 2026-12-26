"""在 PyCharm 直接執行。請先修改下方 DEFAULT_SOURCE 的資料夾路徑。
原始檔不會更動，結果另存於來源資料夾內的「已整理版」。
需要安裝 openpyxl；raw_card_text 僅用於篩選，不輸出。
"""
import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from copy import copy
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment

# 【需要自行修改】把引號內改成自己電腦上「原始評論資料夾」的完整路徑。
# 這個資料夾內應放各飯店 Excel、名冊及 _批次狀態.json。
DEFAULT_SOURCE = Path('/Users/naomie/PycharmProjects/pythonProject/scraper/maps_results_中正區')

# 【檔名不同才需要修改】名冊須放在上方資料夾內；這裡只填檔名。
MASTER = '臺北市旅宿名冊_GoogleMaps補充_中正區爬取進度.xlsx'

# 以下是名冊欄位名稱，通常不需要修改。
COUNT = '爬取的3年內評論數'
FINAL_COUNT = '最終保留評論數'


def compact(value):
    return ''.join(c for c in unicodedata.normalize('NFKC', str(value or ''))
                   if not c.isspace() and not unicodedata.category(c).startswith('C'))


def exclusion(content, raw):
    text = compact(content)
    if not text:
        return '空白正文'
    # 忽略標記中的空白、換行及分隔點差異，不會只因一般「Google」字樣誤刪。
    marker = compact(raw)
    if re.search(r'由Google提供翻譯[・·•‧.｜|]*查看原文', marker):
        return 'Google翻譯標記'
    letters = [c for c in text if unicodedata.category(c)[0] in 'LN']
    if len(letters) <= 1:
        return '單字或僅符號'
    return None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_file(source, target):
    book = load_workbook(source, read_only=True, data_only=False)
    try:
        # 「待檢查」可能重複主表或包含外站，不可當作新增評論合併。
        # 輸出只含正式評論，舊執行摘要亦留在原檔供查閱。
        sheet = book['評論'] if '評論' in book.sheetnames else book.active
        rows = iter(sheet.iter_rows())
        header_cells = next(rows)
        headers = [c.value for c in header_cells]
        if 'content' not in headers or 'raw_card_text' not in headers:
            raise ValueError(f'{source.name} 缺少 content 或 raw_card_text，停止以免誤刪。')
        ci, ri = headers.index('content'), headers.index('raw_card_text')
        output_indices = [i for i, name in enumerate(headers) if name != 'raw_card_text']
        out = Workbook(write_only=True)
        dest = out.create_sheet(sheet.title)
        dest.freeze_panes = 'A2'
        for col, width in [('A', 24), ('B', 20), ('C', 22), ('D', 10), ('E', 85)]:
            dest.column_dimensions[col].width = width
        dest.append([headers[i] for i in output_indices])
        counts = Counter()
        for cells in rows:
            counts['原始筆數'] += 1
            values = [c.value for c in cells]
            reason = exclusion(values[ci], values[ri])
            if reason:
                counts[reason] += 1
                continue
            # 保留字串型別，避免以 = 開頭的旅客文字被當成公式。
            from openpyxl.cell import WriteOnlyCell
            result = []
            for i in output_indices:
                cell = cells[i]
                new = WriteOnlyCell(dest, value=cell.value)
                new.data_type = cell.data_type
                result.append(new)
            dest.append(result)
            counts['保留筆數'] += 1
        out.save(target)
        return counts
    finally:
        book.close()


def update_roster(source, target, by_id, records):
    book = load_workbook(source)
    sheet = book['旅宿業者資料']
    headers = [c.value for c in sheet[1]]
    if headers.count(FINAL_COUNT) > 1:
        raise ValueError('名冊有重複的最終保留評論數欄位，請先確認。')
    insert_column = FINAL_COUNT not in headers
    index = headers.index(COUNT) + 2 if insert_column else headers.index(FINAL_COUNT) + 1
    from openpyxl.utils import get_column_letter, column_index_from_string
    # 已有欄位就直接更新；只有新增欄位時才移動格式及 Excel 表格結構。
    if insert_column:
        old_dimensions = [(key, copy(value)) for key, value in sheet.column_dimensions.items()]
        sheet.insert_cols(index)
        for key, value in reversed(old_dimensions):
            n = column_index_from_string(key)
            if n >= index:
                new_key = get_column_letter(n + 1)
                value.index = new_key
                value.min = n + 1
                value.max = n + 1
                sheet.column_dimensions[new_key] = value
        for row in sheet:
            row[index - 1]._style = copy(row[index - 2]._style)
        sheet.cell(1, index, FINAL_COUNT)
    # insert_cols 不會同步 Excel Table 的範圍與欄位定義，必須明確更新。
    from openpyxl.worksheet.table import TableColumn
    from openpyxl.utils.cell import range_boundaries
    for table in list(sheet.tables.values()) if insert_column else []:
        left, top, right, bottom = range_boundaries(table.ref)
        if left < index <= right:
            table.tableColumns.insert(index - left, TableColumn(id=index - left + 1, name=FINAL_COUNT))
            right += 1
            for number, column in enumerate(table.tableColumns, 1):
                column.id = number
            table.ref = f'{get_column_letter(left)}{top}:{get_column_letter(right)}{bottom}'
            if table.autoFilter is not None:
                table.autoFilter.ref = table.ref
                for column in table.autoFilter.filterColumn:
                    if column.colId >= index - left:
                        column.colId += 1
            # 舊排序位置可能因插欄失效，清除排序狀態不改變任何資料順序。
            table.sortState = None
            if table.autoFilter is not None:
                table.autoFilter.sortState = None
    from openpyxl.utils import get_column_letter
    sheet.column_dimensions[get_column_letter(index)].width = 23
    sheet.cell(1, index).alignment = Alignment(wrap_text=True, vertical='center')
    headers = [c.value for c in sheet[1]]
    positions = {name: headers.index(name) for name in ['旅宿名稱', '縣市旅宿登記證號']}
    matches = 0
    matched_ids = set()
    ids_by_cid = {}
    for job_id in by_id:
        cid = str(records.get(job_id, {}).get('key') or '')
        if cid:
            ids_by_cid.setdefault(cid, []).append(job_id)
    for row in sheet.iter_rows(min_row=2):
        # 不限制行政區；只更新能與本次來源評論檔明確對應的飯店。
        identity = str(row[positions['縣市旅宿登記證號']].value or '') + '|' + str(row[positions['旅宿名稱']].value)
        job_id = hashlib.sha256(identity.encode()).hexdigest()[:12]
        if job_id not in by_id:
            # 名冊名稱可能經手動修改；以批次紀錄與名冊的同一 Google CID 核對。
            url = str(row[headers.index('Google Maps連結')].value or '')
            cid_match = re.search(r'[?&]cid=(\d+)', url)
            candidates = ids_by_cid.get(cid_match[1], []) if cid_match else []
            if len(candidates) == 1:
                job_id = candidates[0]
        if job_id in by_id:
            row[index - 1].value = by_id[job_id]
            row[index - 1].number_format = '#,##0'
            matched_ids.add(job_id)
            matches += 1
    unmatched = set(by_id) - matched_ids
    if unmatched:
        raise ValueError(f'有評論檔無法對應名冊，未輸出名冊：{sorted(unmatched)}')
    if sheet.auto_filter.ref:
        sheet.auto_filter.ref = f'A1:{get_column_letter(sheet.max_column)}{sheet.max_row}'
    book.save(target)
    book.close()
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_SOURCE,
                        help='原始資料夾；預設使用程式上方的 DEFAULT_SOURCE')
    parser.add_argument('--output-dir', type=Path, help='預設為來源資料夾/已整理版/執行時間；必須為新資料夾')
    args = parser.parse_args()
    source = args.source_dir.resolve()
    # 只讀取此層，避免重複處理「已整理版」及 _批次紀錄 內的檔案。
    files = sorted(p for p in source.glob('*_reviews.xlsx') if not p.name.startswith('~$'))
    if not files or not (source / MASTER).is_file():
        raise SystemExit('找不到評論 Excel 或名冊，請檢查來源資料夾。')
    # 【不用自行填輸出路徑】自動在原始資料夾內建立「已整理版／執行時間」。
    output = args.output_dir or source / '已整理版' / datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    output = output.resolve()
    if output == source or output.exists():
        raise SystemExit('輸出必須是新的獨立資料夾，避免覆寫既有資料。')
    inputs = files + [source / MASTER]
    before = {p.name: digest(p) for p in inputs}
    output.mkdir(parents=True)
    reports, by_id = [], {}
    for n, path in enumerate(files, 1):
        # 識別碼必須沿用原批次輸出，不能只改成「飯店名稱.xlsx」。
        match = re.search(r'__([0-9a-f]{12})(?:_未完成)?_reviews\.xlsx$', path.name)
        if not match:
            raise ValueError(f'檔名缺少旅宿識別碼，無法安全回填：{path.name}')
        job_id = match[1]
        if job_id in by_id:
            raise ValueError(f'同一旅宿有多個來源檔，請先確認：{job_id}')
        counts = clean_file(path, output / path.name)
        by_id[job_id] = counts['保留筆數']
        reports.append({'飯店檔案': path.name, '資料範圍': '原始標示未完成' if '_未完成_' in path.name else '依原始檔案',
                        **{key: counts[key] for key in ['原始筆數', '空白正文', 'Google翻譯標記', '單字或僅符號', '保留筆數']}})
        print(f'[{n}/{len(files)}] {path.stem}：{counts["原始筆數"]} → {counts["保留筆數"]}', flush=True)
    state_path = source / '_批次狀態.json'
    records = json.loads(state_path.read_text(encoding='utf-8')).get('records', {}) if state_path.exists() else {}
    matches = update_roster(source / MASTER, output / MASTER, by_id, records)
    with (output / '整理統計.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    after = {p.name: digest(p) for p in inputs}
    if after != before:
        raise RuntimeError('來源檔案在整理期間發生變動，請確認沒有其他程式更新來源後重跑。')
    totals = {key: sum(r[key] for r in reports) for key in ['原始筆數', '空白正文', 'Google翻譯標記', '單字或僅符號', '保留筆數']}
    summary = {'來源': str(source), '輸出': str(output), '檔案數': len(files), '回填名冊列數': matches, '統計': totals,
               '原始檔SHA256': before,
               '規則說明': '依序互斥計數；保留正式評論表原文及其餘欄位，raw_card_text 僅用於篩選、不輸出，不帶入原始待檢查與執行摘要表；有效字計數為 Unicode 字母與數字。不是語言辨識器；未完成檔仍未完成。共用地點未跨檔去重，合計不代表獨立Google評論總數。'}
    (output / '整理摘要.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n整理完成：{len(files)} 個檔案；原始 {totals["原始筆數"]} 筆 → 保留 {totals["保留筆數"]} 筆。\n原始檔案雜湊核對一致。\n輸出：{output}', flush=True)


if __name__ == '__main__':
    main()
