"""「其他」類評論的分群。需用含 sentence-transformers 的虛擬環境執行:

    .venv-cluster/Scripts/python -m cluster prepare    切子句並計算語意向量
    .venv-cluster/Scripts/python -m cluster fit        半監督 EM 混合模型
    .venv-cluster/Scripts/python -m cluster apply      套用人工確認的對應表,彙整回評論層級
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MERGED = ROOT / 'data' / 'processed' / 'reviews_merged.csv'
WORK = ROOT / 'data' / 'processed' / 'cluster'   # 向量等大型中間檔(不進版本控制)
OUT = ROOT / 'runs' / 'cluster'                  # 各成分的摘要與驗證結果


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m cluster', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    prepare = commands.add_parser('prepare', help='切子句並計算語意向量')
    prepare.add_argument('--merged', type=Path, default=MERGED)
    prepare.add_argument('--work', type=Path, default=WORK)

    fit = commands.add_parser('fit', help='半監督 EM 混合模型')
    fit.add_argument('--work', type=Path, default=WORK)
    fit.add_argument('--out', type=Path, default=OUT)
    fit.add_argument('--free', type=int, nargs='+', default=[20, 40, 60],
                     help='要嘗試的自由成分數')
    fit.add_argument('--dims', type=int, default=50, help='PCA 降維後的維度')
    fit.add_argument('--holdout', type=float, default=0.2, help='保留作驗證的錨點比例')
    fit.add_argument('--max-leak', type=float, default=0.15,
                     help='保留錨點落入自由成分的比例上限,用來選自由成分數')
    fit.add_argument('--seed', type=int, default=0)

    applied = commands.add_parser('apply', help='套用 runs/cluster/mapping.csv,彙整回評論層級')
    applied.add_argument('--work', type=Path, default=WORK)
    applied.add_argument('--out', type=Path, default=OUT)

    args = parser.parse_args()
    if args.command == 'prepare':
        from .embed import prepare as run
        run(args.merged, args.work)
    elif args.command == 'apply':
        from .apply import apply as run
        run(args.work, args.out)
    else:
        from .model import fit as run
        run(args.work, args.out, args.free, args.dims, args.holdout, args.seed, args.max_leak)


if __name__ == '__main__':
    main()
