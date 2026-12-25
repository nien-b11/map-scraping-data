"""網頁介面的後端:提供搜尋 API,並送出 web/ 內的靜態檔案。只用標準函式庫。"""
import csv
import json
import mimetypes
import random
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .engine import DEFAULT_B, DEFAULT_K1, DEFAULT_TOPK, MODES, Index
from .text import tokenize

MAX_BODY = 64 * 1024
MAX_QUERY_CHARS = 500


def _clamp(value, low, high, default, cast=float):
    try:
        return max(low, min(high, cast(value)))
    except (TypeError, ValueError):
        return default


class App:
    def __init__(self, index_dir, web_dir, queries_path):
        self.index = Index(index_dir)
        _ = self.index.texts  # 啟動時先載入評論內文
        self.web_dir = Path(web_dir).resolve()
        self.districts = sorted({hotel['district'] for hotel in self.index.hotels})
        self.hotel_district = np.array([hotel['district'] for hotel in self.index.hotels])
        self.examples = {'positive': [], 'negative': []}
        if Path(queries_path).is_file():
            with Path(queries_path).open(encoding='utf-8-sig', newline='') as handle:
                for row in csv.DictReader(handle):
                    self.examples.setdefault(row.get('polarity', 'positive'), []).append(row['query'])

    def meta(self):
        return {'hotels': len(self.index.hotels), 'reviews': self.index.n_docs, 'districts': self.districts,
                'defaults': {'k1': DEFAULT_K1, 'b': DEFAULT_B, 'topk': DEFAULT_TOPK, 'hotels': 10, 'evidence': 3}}

    def example(self, polarity):
        pool = self.examples.get(polarity) or self.examples['positive']
        return {'query': random.choice(pool) if pool else ''}

    def search(self, body):
        index = self.index
        query = str(body.get('query', '')).strip()[:MAX_QUERY_CHARS]
        mode = body.get('mode') if body.get('mode') in MODES else 'all'
        k1 = _clamp(body.get('k1'), 0.0, 3.0, DEFAULT_K1)
        b = _clamp(body.get('b'), 0.0, 1.0, DEFAULT_B)
        topk = _clamp(body.get('topk'), 1, 50, DEFAULT_TOPK, int)
        n_hotels = _clamp(body.get('hotels'), 1, 30, 10, int)
        n_evidence = _clamp(body.get('evidence'), 1, 10, 3, int)
        districts = [d for d in body.get('districts') or [] if d in self.districts]

        scores = index.score(query, k1, b, mode)
        if districts:
            scores[~np.isin(self.hotel_district, districts)[index.hotel_of]] = 0.0

        terms = []
        for term, qtf in Counter(tokenize(query)).items():
            term_id = index.vocab.get(term)
            df = int(index.df[term_id]) if term_id is not None else 0
            terms.append({'term': term, 'qtf': qtf, 'df': df, 'ratio': df / index.n_docs,
                          'idf': round(index.idf(term_id), 3) if term_id is not None else None})
        terms.sort(key=lambda item: -(item['idf'] or 0))

        hotels = []
        for rank, (hotel, total, matched, evidence) in enumerate(index.rank_hotels(scores, n_hotels, topk), 1):
            info = index.hotels[hotel]
            hotels.append({
                'rank': rank, 'hotel_id': info['hotel_id'], 'name': info['name'], 'district': info['district'],
                'n_reviews': info['n_reviews'], 'partial': info.get('partial', False),
                'score': round(total, 2), 'matched': matched,
                'evidence': [{'review_id': index.review_id(doc), 'stars': int(index.stars[doc]),
                              'date': index.texts[doc][1], 'score': round(score, 2),
                              'content': index.texts[doc][2]} for doc, score in evidence[:n_evidence]]})
        return {'query': query, 'mode': mode, 'terms': terms, 'hotels': hotels}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = 'bm25'

        def log_message(self, format, *args):
            pass

        def send_json(self, payload, status=HTTPStatus.OK):
            data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == '/api/meta':
                return self.send_json(app.meta())
            if url.path == '/api/example':
                return self.send_json(app.example(parse_qs(url.query).get('polarity', ['positive'])[0]))
            relative = 'index.html' if url.path == '/' else url.path.lstrip('/')
            target = (app.web_dir / relative).resolve()
            # 只送出 web/ 內的檔案。
            if app.web_dir not in target.parents or not target.is_file():
                return self.send_error(HTTPStatus.NOT_FOUND)
            data = target.read_bytes()
            content_type = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
            if target.suffix == '.js':
                content_type = 'text/javascript'
            if content_type.startswith('text/'):
                content_type += '; charset=utf-8'
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if urlparse(self.path).path != '/api/search':
                return self.send_error(HTTPStatus.NOT_FOUND)
            try:
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= MAX_BODY:
                    raise ValueError('請求內容長度不合')
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError('請求必須是 JSON 物件')
            except (ValueError, json.JSONDecodeError) as error:
                return self.send_json({'error': str(error)}, HTTPStatus.BAD_REQUEST)
            self.send_json(app.search(body))

    return Handler


def serve(index_dir, web_dir, queries_path, port, open_browser=True):
    web_dir = Path(web_dir)
    if not (web_dir / 'dist' / 'main.js').is_file():
        raise SystemExit(f'找不到 {web_dir / "dist" / "main.js"}。請先在 web 資料夾執行 npm install 與 npm run build。')
    app = App(index_dir, web_dir, queries_path)
    server = ThreadingHTTPServer(('127.0.0.1', port), make_handler(app))
    url = f'http://localhost:{port}'
    print(f'網頁介面:{url}(按 Ctrl+C 結束)', flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
