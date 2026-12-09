"""本番モデルで TTA の枚数ごとの精度と推論時間を測るスクリプト。

使い方:
    python eval_tta.py --data-dir data/UECFOOD100

途中で止めたいときは --time-budget 秒数 を付ける。推論の途中経過を
data/results/tta_probs_partial.npz に保存して終了し、次回はその続きから再開する。
結果は data/results/tta_comparison.csv に保存する。

train.py と同じ分割（元画像単位、SEED=123、検証 2 割）の検証側を、
bb_info.txt の矩形（外側 8% の余白）で切り出して評価する。
切り出した画像は backend/ai_logic.py と同じ手順（長辺 640px に縮小 →
中央ズーム → 224px に BILINEAR で縮小 → 0〜1 に正規化）で推論する。

比較する設定（中央ズームの倍率 × 水平反転の有無）:
    1枚: 1.0
    2枚: 1.0 × 反転
    4枚: 1.0 / 0.9 × 反転（本番）
    6枚: 1.0 / 0.9 / 0.8 × 反転
    8枚: 1.0 / 0.9 / 0.8 / 0.7 × 反転
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from PIL import Image

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_BASE_DIR, "backend"))
from ai_logic import FoodAI, _TTA_MAX_SIDE, _TTA_BATCH  # noqa: E402
from train import load_samples, split_samples  # noqa: E402

ZOOMS = (1.0, 0.9, 0.8, 0.7)
# 変種の並び: [z1.0, z1.0反転, z0.9, z0.9反転, ...]
CONFIGS = {1: [0], 2: [0, 1], 4: [0, 1, 2, 3], 6: [0, 1, 2, 3, 4, 5], 8: list(range(8))}


def crop_box(img, box, margin=0.08):
    """train.py の decode_and_crop と同じ計算で矩形を切り出す。"""
    w, h = img.size
    x1, y1, x2, y2 = box
    mx, my = int((x2 - x1) * margin), int((y2 - y1) * margin)
    cx1, cy1 = max(x1 - mx, 0), max(y1 - my, 0)
    cx2, cy2 = min(x2 + mx, w), min(y2 + my, h)
    return img.crop((cx1, cy1, max(cx2, cx1 + 1), max(cy2, cy1 + 1)))


def variants(ai, pil):
    """ai_logic.py の _tta_augmentations と同じ手順で 8 変種を作る。"""
    src = pil
    if max(src.size) > _TTA_MAX_SIDE:
        s = _TTA_MAX_SIDE / max(src.size)
        src = src.resize((max(int(src.width * s), 1), max(int(src.height * s), 1)), Image.BILINEAR)
    w, h = src.size
    out = []
    for z in ZOOMS:
        cw, ch = int(w * z), int(h * z)
        l, t = (w - cw) // 2, (h - ch) // 2
        img = src.crop((l, t, l + cw, t + ch))
        out += [ai._preprocess(img), ai._preprocess(img.transpose(Image.FLIP_LEFT_RIGHT))]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default=os.path.join(_BASE_DIR, "data", "results"))
    p.add_argument("--timing-images", type=int, default=100, help="推論時間を測る枚数")
    p.add_argument("--time-budget", type=float, default=None,
                   help="指定した秒数で途中経過を保存して終了する（次回はその続きから再開）")
    args = p.parse_args()

    ai = FoodAI(os.path.join(_BASE_DIR, "backend", "food_model.keras"),
                os.path.join(_BASE_DIR, "backend", "food_calories.csv"))
    with open(os.path.join(_BASE_DIR, "backend", "class_ids.txt")) as f:
        class_ids = [l.strip() for l in f if l.strip()]
    _, val = split_samples(load_samples(args.data_dir, class_ids, True), 0.2)
    print(f"検証 {len(val)} 件", flush=True)

    # 精度: 全変種をまとめて推論し、設定ごとに必要な変種だけ平均する
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = os.path.join(args.out_dir, "tta_probs_partial.npz")
    probs = np.zeros((len(val), 8, ai.model.output_shape[-1]), dtype=np.float32)
    start = 0
    if os.path.exists(ckpt):
        saved = np.load(ckpt)
        probs, start = saved["probs"], int(saved["done"])
        print(f"{start} 件目から再開します", flush=True)
    labels = np.array([s[2] for s in val])
    t_begin = time.perf_counter()
    buf, idx = [], []
    for i in range(start, len(val)):
        path, box, _, _ = val[i]
        img = crop_box(Image.open(path).convert("RGB"), box)
        buf += variants(ai, img)
        idx.append(i)
        if len(idx) == 8 or i == len(val) - 1:
            pr = ai.model.predict(np.stack(buf), verbose=0).reshape(len(idx), 8, -1)
            probs[idx] = pr
            buf, idx = [], []
            if args.time_budget and time.perf_counter() - t_begin > args.time_budget and i < len(val) - 1:
                np.savez(ckpt, probs=probs, done=i + 1)
                print(f"途中経過を保存しました（{i + 1}/{len(val)}）", flush=True)
                return
        if i % 200 == 0:
            print(f"{i}/{len(val)}", flush=True)

    rows = []
    for n, cols in CONFIGS.items():
        pred = ai._mask_unused_classes(probs[:, cols].mean(axis=1)) * 100
        order = np.argsort(pred, axis=1)[:, ::-1]
        top1 = np.mean(order[:, 0] == labels) * 100
        top3 = np.mean((order[:, :3] == labels[:, None]).any(axis=1)) * 100
        conf = pred[np.arange(len(pred)), order[:, 0]]
        second = pred[np.arange(len(pred)), order[:, 1]]
        undet = np.mean((conf < ai.CONFIDENCE_THRESHOLD) | (conf - second < ai.MARGIN_THRESHOLD)) * 100
        rows.append({"枚数": n, "Top-1": round(top1, 2), "Top-3": round(top3, 2), "判定不能率": round(undet, 2)})

    # 推論時間: 本番と同じく _TTA_BATCH 枚ずつ predict を呼び、1枚あたりの時間を測る
    sample = val[: args.timing_images]
    imgs = [crop_box(Image.open(p).convert("RGB"), b) for p, b, _, _ in sample]
    ai.model.predict(np.zeros((2, 224, 224, 3), np.float32), verbose=0)  # 初回の準備時間を除く
    for row in rows:
        cols = CONFIGS[row["枚数"]]
        t0 = time.perf_counter()
        for img in imgs:
            v = variants(ai, img)
            v = [v[c] for c in cols]
            for k in range(0, len(v), _TTA_BATCH):
                ai.model.predict(np.stack(v[k:k + _TTA_BATCH]), verbose=0)
        row["時間/枚(ms)"] = round((time.perf_counter() - t0) / len(imgs) * 1000)

    out = os.path.join(args.out_dir, "tta_comparison.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"保存しました: {out}")


if __name__ == "__main__":
    main()
