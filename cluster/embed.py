"""切子句並計算語意向量。相同的子句只算一次。

輸出到 data/processed/cluster/:
    clauses.csv      每個子句一列(所屬評論、位置、角色、類別、對應的向量編號)
    unique.json      不重複的子句文字,順序即向量編號
    embeddings.npy   各不重複子句的向量(已正規化為單位長度,float16)
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

from .segment import load_clauses

MODEL = 'BAAI/bge-m3'


def prepare(merged_path, out_dir, model_name=MODEL, batch_size=512, log=print):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_clauses(merged_path)
    unique = {}
    for row in rows:
        row['vector'] = unique.setdefault(row['clause'], len(unique))
    texts = list(unique)
    log(f'{len(rows)} 個子句,不重複 {len(texts)} 個。載入模型 {model_name}…')

    os.environ.setdefault('USE_TF', '0')  # 不載入 TensorFlow
    import torch
    from sentence_transformers import SentenceTransformer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SentenceTransformer(model_name, device=device)
    if device == 'cuda':
        model.half()
    model.max_seq_length = 64
    # 先依長度排序再分批,減少補齊造成的浪費;算完再排回原順序。
    order = np.argsort([len(t) for t in texts], kind='stable')
    vectors = model.encode([texts[i] for i in order], batch_size=batch_size, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True)
    embeddings = np.empty(vectors.shape, dtype=np.float16)
    embeddings[order] = vectors

    np.save(out_dir / 'embeddings.npy', embeddings)
    (out_dir / 'unique.json').write_text(json.dumps(texts, ensure_ascii=False), encoding='utf-8')
    with (out_dir / 'clauses.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['label_id', 'position', 'role', 'category_id', 'vector', 'clause'])
        writer.writeheader()
        writer.writerows(rows)
    log(f'向量 {embeddings.shape} 已存到 {out_dir}(模型 {model_name},裝置 {device})')
