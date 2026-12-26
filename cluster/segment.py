"""把評論切成子句,並挑出要分群的資料:「其他」的子句,以及當錨點的已標註子句。"""
import csv
import re
import unicodedata

# 句讀與換行一律斷開;空白只在兩側都是漢字時斷開,避免把 "check in" 這類英文拆散。
# 數字之間的 . : / 不斷開(4.5 星、12:00、10/12)。
_PUNCT = re.compile(r'(?:[，,。｡!！?？;；~～…\n\r\t()（）「」『』【】\[\]|｜]|(?<!\d)[.:/]|[.:/](?!\d))+')
_CJK_SPACE = re.compile(r'(?<=[㐀-䶿一-鿿])\s+(?=[㐀-䶿一-鿿])')
_EDGE = re.compile(r'^[^0-9A-Za-z㐀-䶿一-鿿]+|[^0-9A-Za-z㐀-䶿一-鿿]+$')
_KEEP = re.compile(r'[A-Za-z㐀-䶿一-鿿]')
MAX_CHARS = 60  # 沒有標點的超長片段截斷,避免單一子句混入太多主題

ANCHOR_BASIS = '單一面向'


def clauses(text):
    """回傳子句串列。子句兩端的符號與表情會去掉,文字(不含數字)少於 2 個的片段捨棄。"""
    text = unicodedata.normalize('NFKC', str(text or ''))
    # 表情與其他符號也當作斷句點。
    text = ''.join('\n' if unicodedata.category(c) in ('So', 'Sk', 'Cs', 'Cn', 'Co') else c for c in text)
    result = []
    for part in _PUNCT.split(text):
        for piece in _CJK_SPACE.split(part):
            piece = _EDGE.sub('', ' '.join(piece.split()))
            if len(_KEEP.findall(piece)) >= 2:
                result.append(piece[:MAX_CHARS])
    return result


def load_clauses(merged_path):
    """讀總表,回傳子句列(dict)的串列。

    role 為 other(「其他」的子句)或 anchor(錨點)。
    錨點取自標註依據為「單一面向」的評論,且只留含有命中關鍵詞的子句;
    同一則評論裡沒提到該面向的子句(例如順帶一句「下次再來」)不當錨點。
    """
    rows = []
    csv.field_size_limit(2 ** 31 - 1)
    with open(merged_path, encoding='utf-8-sig', newline='') as handle:
        for review in csv.DictReader(handle):
            if review['category_id'] == 'A00':
                role, terms = 'other', None
            elif review['label_basis'] == ANCHOR_BASIS:
                role = 'anchor'
                terms = [t.lower() for t in review['matched_terms'].split('、') if t]
            else:
                continue
            for position, clause in enumerate(clauses(review['content'])):
                if terms is not None and not any(t in clause.lower() for t in terms):
                    continue
                rows.append({'label_id': review['label_id'], 'position': position, 'role': role,
                             'category_id': review['category_id'], 'clause': clause})
    return rows
