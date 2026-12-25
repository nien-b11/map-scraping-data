"""斷詞:中文取字元 bigram,英文與數字整詞保留。文件與查詢共用同一套。"""
import re
import unicodedata

# 連續漢字為一段,連續英數為一段;其餘字元(標點、空白、表情符號)皆為分隔。
_RUN = re.compile(r'[㐀-䶿一-鿿]+|[a-z0-9]+')


def tokenize(text):
    """回傳 token 串列。

    漢字段長度為 1 時保留該字,長度 n >= 2 時取 n-1 個 bigram,不跨標點。
    英數先經 NFKC(全形轉半形)並轉小寫,整段視為一個 token。
    """
    text = unicodedata.normalize('NFKC', str(text or '')).lower()
    tokens = []
    for run in _RUN.findall(text):
        if run[0] <= 'z':  # 英數段
            tokens.append(run)
        elif len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens
