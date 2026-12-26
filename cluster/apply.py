"""套用「成分 → 類別」對應表,把子句層級的結果彙整回評論層級。

對應表 runs/cluster/mapping.csv 由人工確認:每個成分歸到現有面向(A01–A09)、
新類別(A10 以後)或留在「其他」(A00)。
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path


MIN_HELD_OUT = 30  # 保留錨點少於此數的面向,準確率不穩定,另外列一個排除它們的 macro


def _read(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def apply(work_dir, out_dir, log=print):
    work_dir, out_dir = Path(work_dir), Path(out_dir)
    mapping = {row['component']: row for row in _read(out_dir / 'mapping.csv')}
    category_of = {name: row['category_id'] for name, row in mapping.items()}
    names = {row['category_id']: row['category_name'] for row in mapping.values()}

    # 保留錨點在套用對應表之後的準確率:錨點落入的成分所對應的類別,是否等於它原本的面向。
    correct, total = Counter(), Counter()
    for row in _read(out_dir / 'components.csv'):
        for item in filter(None, row['held_out_anchors'].split('、')):
            aspect, count = item.split(':')
            total[aspect] += int(count)
            correct[aspect] += int(count) * (category_of[row['component']] == aspect)
    log('保留錨點在套用對應表後的準確率:')
    for aspect in sorted(total):
        log(f'  {aspect}  {total[aspect]:>5} 個  {correct[aspect] / total[aspect]:.3f}')
    # micro:所有錨點合併計算,錨點多的面向影響大;macro:各面向準確率直接平均,每個面向同等重要。
    micro = sum(correct.values()) / sum(total.values())
    per_aspect = {aspect: correct[aspect] / total[aspect] for aspect in total}
    macro = sum(per_aspect.values()) / len(per_aspect)
    sizable = [value for aspect, value in per_aspect.items() if total[aspect] >= MIN_HELD_OUT]
    log(f'  micro(全部 {sum(total.values())} 個錨點合併)  {micro:.3f}')
    log(f'  macro({len(per_aspect)} 個面向平均)  {macro:.3f}')
    if sizable and len(sizable) < len(per_aspect):
        log(f'  macro(只計保留錨點達 {MIN_HELD_OUT} 個的 {len(sizable)} 個面向)  {sum(sizable) / len(sizable):.3f}')
    rows = [{'aspect': aspect, 'held_out': total[aspect], 'accuracy': per_aspect[aspect]} for aspect in sorted(total)]
    rows.append({'aspect': 'micro', 'held_out': sum(total.values()), 'accuracy': micro})
    rows.append({'aspect': 'macro', 'held_out': sum(total.values()), 'accuracy': macro})
    if sizable and len(sizable) < len(per_aspect):
        rows.append({'aspect': f'macro(保留錨點>={MIN_HELD_OUT})',
                     'held_out': sum(n for n in total.values() if n >= MIN_HELD_OUT),
                     'accuracy': sum(sizable) / len(sizable)})
    with (out_dir / 'holdout_mapped.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['aspect', 'held_out', 'accuracy'])
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'accuracy': f'{row["accuracy"]:.4f}'})

    # 每則「其他」評論:各類別的字數;主類別取字數最多者(不計留在「其他」的子句)。
    chars = defaultdict(Counter)
    clause_count = Counter()
    for row in _read(work_dir / 'assignments.csv'):
        if row['role'] != 'other':
            continue
        category = category_of[row['component']]
        chars[row['label_id']][category] += len(row['clause'])
        clause_count[category] += 1
    main_count, any_count = Counter(), Counter()
    with (work_dir / 'review_categories.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['label_id', 'cluster_category', 'cluster_categories'])
        for label_id, counter in chars.items():
            found = sorted((c for c in counter if c != 'A00'), key=lambda c: (-counter[c], c))
            main = found[0] if found else 'A00'
            main_count[main] += 1
            any_count.update(found)
            writer.writerow([label_id, main, '、'.join(sorted(found))])
    reviews = len(chars)
    clauses = sum(clause_count.values())
    summary = [{'category_id': c, 'category_name': names.get(c, ''), 'clauses': clause_count[c],
                'clause_share': clause_count[c] / clauses, 'reviews_main': main_count[c],
                'review_share_main': main_count[c] / reviews, 'reviews_mentioning': any_count[c] if c != 'A00' else ''}
               for c in sorted(set(clause_count) | set(main_count))]
    with (out_dir / 'reassigned.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        for row in summary:
            writer.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k, v in row.items()})
    log(f'\n原本標為「其他」且有子句的評論 {reviews} 則,重新分類後的主類別:')
    for row in summary:
        log(f'  {row["category_id"]} {row["category_name"]:<12} 主類別 {row["reviews_main"]:>6} 則 '
            f'{row["review_share_main"]:>6.1%}   有提到 {row["reviews_mentioning"]!s:>6} 則   子句 {row["clauses"]:>6}')
    log(f'\n輸出:{out_dir / "reassigned.csv"};逐則結果:{work_dir / "review_categories.csv"}')
