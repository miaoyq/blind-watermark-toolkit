#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_maskgen.py —— 生成保护掩码（人脸 / 文字区像素零改动）

为什么需要它：
盲水印的失真是全图均匀分布的，库本身没有任何办法避开人脸或文字区。
身份证照片的用途恰恰是实名认证（人脸活体比对）与 OCR（姓名/号码识别），
这两处被改动就可能压低比对分数或造成字符误识。
所以嵌入时用掩码把这些区域锁住，让它们像素级零改动。

掩码约定（与 bwm_common.load_protect_mask 一致）：
    黑色 (<=128) = 保护区，嵌入时完全跳过
    白色         = 可嵌入区

用法：
    # 自动检测人脸 + 手工加文字区
    python bwm_maskgen.py --in id.jpg --out mask.png \
        --face --rect 40,60,530,155

    # 只手工指定矩形（可重复）
    python bwm_maskgen.py --in id.jpg --out mask.png \
        --rect 180,180,240,240 --rect 40,60,530,155

    # 预览叠加效果，确认框的位置对不对
    python bwm_maskgen.py --in id.jpg --out mask.png --face --preview preview.png

注意：
- 掩码图必须与原图同尺寸，bwm_embed.py 会校验。
- 掩码会降低水印冗余（每个 bit 的载体块变少），保护区面积别超过 30%~40%，
  否则抗压缩能力明显下降。脚本会打印实际锁定比例并给出警告。
- 掩码按 8x8 像素块生效：块内有任一保护像素，整块都跳过。所以 --rect 默认会
  向外对齐到 8 的倍数（--snap 8），避免边缘半个块被白白多锁；--snap 0 可关闭。
- 掩码图要和水印图、.bwm.json 一起保存 —— 提取时必须用同一张掩码，
  否则被保护的块会参与投票，结果必然出错（脚本会用 sha256 校验）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from bwm_common import build_block_mask


def parse_rect(s: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise ValueError(f"--rect 需要 'x,y,w,h' 四个整数，收到 {s!r}")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError(f"--rect 的宽高必须为正：{s!r}")
    return x, y, w, h


def snap_rect(x: int, y: int, w: int, h: int, snap: int) -> tuple[int, int, int, int]:
    """把矩形向外对齐到 snap 的倍数（掩码按 8x8 块生效，不对齐会多锁边缘）。"""
    if snap <= 1:
        return x, y, w, h
    x0 = (x // snap) * snap
    y0 = (y // snap) * snap
    x1 = -(-(x + w) // snap) * snap
    y1 = -(-(y + h) // snap) * snap
    return x0, y0, x1 - x0, y1 - y0


def _detect_yunet(img_bgr: np.ndarray, pad: int, model_path: str) -> list[tuple[int, int, int, int]]:
    """用 YuNet（cv2.FaceDetectorYN）检测人脸，需要外部 ONNX 模型文件。

    OpenCV 5.x 移除了 objdetect / Haar 级联，但保留了 FaceDetectorYN。
    模型可从 OpenCV Zoo 获取：face_detection_yunet_2023mar.onnx
    """
    if not Path(model_path).exists():
        raise RuntimeError(f"找不到人脸检测模型：{model_path}")
    h, w = img_bgr.shape[:2]
    try:
        det = cv2.FaceDetectorYN.create(model_path, "", (w, h), 0.6, 0.3, 50)
    except Exception as e:
        raise RuntimeError(f"加载 YuNet 模型失败（{model_path}）：{type(e).__name__}: {e}") from e
    _, faces = det.detect(img_bgr)
    if faces is None:
        return []
    out = []
    for f in faces:
        x, y, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
        out.append((max(0, x - pad), max(0, y - pad), fw + 2 * pad, fh + 2 * pad))
    return out


def detect_faces(img_bgr: np.ndarray, pad: int,
                 model_path: str | None = None) -> list[tuple[int, int, int, int]]:
    """检测人脸，返回 (x, y, w, h) 列表。

    两条路径：
    - 给了 model_path → 用 YuNet（cv2.FaceDetectorYN），OpenCV 4.x / 5.x 都可用
    - 没给 → 用 Haar 级联，仅 OpenCV 4.x 可用（5.x 已移除 objdetect 模块）

    实测：本项目依赖的 opencv-python 5.1 没有 CascadeClassifier，
    haarcascades 数据目录也是空的，所以不传 --face-model 时会自动报错并给出办法，
    而不是静默返回空结果。
    """
    if model_path:
        return _detect_yunet(img_bgr, pad, model_path)

    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None:
        raise RuntimeError(
            f"当前 OpenCV {cv2.__version__} 没有 CascadeClassifier"
            f"（OpenCV 5.x 已移除 objdetect 模块），无法自动检测人脸。\n"
            f"       三个办法，任选其一：\n"
            f"         ① 用 --rect 手工指定人脸区域（最省事，证件照位置固定）\n"
            f"         ② 用 --face-model 传入 YuNet ONNX 模型（OpenCV Zoo 可下载）\n"
            f"         ③ pip install 'opencv-python<5' 换回带 Haar 级联的版本"
        )
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not Path(cascade_path).exists():
        raise RuntimeError(f"Haar 级联文件缺失：{cascade_path}\n"
                           f"       请改用 --rect 手工指定，或用 --face-model 传 YuNet 模型。")
    cascade = cascade_cls(cascade_path)
    if cascade.empty():
        raise RuntimeError(f"加载人脸级联失败：{cascade_path}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                     minSize=(max(30, img_bgr.shape[1] // 12),) * 2)
    return [(max(0, x - pad), max(0, y - pad), w + 2 * pad, h + 2 * pad)
            for (x, y, w, h) in faces]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="生成盲水印保护掩码（黑色=保护区，嵌入时像素零改动）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", required=True, help="原图路径")
    p.add_argument("--out", dest="dst", required=True, help="掩码图输出路径，建议 .png")
    p.add_argument("--face", action="store_true", help="自动检测人脸并保护")
    p.add_argument("--face-model", help="YuNet ONNX 人脸检测模型路径（OpenCV 5.x 必需）")
    p.add_argument("--face-pad", type=int, default=12,
                   help="人脸框向外扩的像素数（默认 12，给检测误差留余量）")
    p.add_argument("--rect", action="append", default=[],
                   help="手工保护矩形 'x,y,w,h'，可重复指定（如文字区、证件号区）")
    p.add_argument("--snap", type=int, default=8,
                   help="把保护矩形向外对齐到该像素数的倍数（默认 8，与水印分块网格一致；"
                        "0 表示不对齐）")
    p.add_argument("--preview", help="输出叠加预览图，便于确认框的位置")
    p.add_argument("--warn-ratio", type=float, default=0.35,
                   help="保护区面积占比超过该值时警告（默认 0.35）")
    return p


def main() -> int:
    args = build_parser().parse_args()

    img = cv2.imread(args.src, flags=cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"[错误] 读不到图片：{args.src}", file=sys.stderr)
        return 2
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    h, w = img.shape[:2]

    mask = np.full((h, w), 255, dtype=np.uint8)
    boxes: list[tuple[str, tuple[int, int, int, int]]] = []

    if args.face:
        try:
            faces = detect_faces(img, args.face_pad, args.face_model)
        except RuntimeError as e:
            print(f"[错误] {e}", file=sys.stderr)
            return 2
        if not faces:
            print("[警告] 未检测到人脸。若这是证件照，请用 --rect 手工指定人脸区域，"
                  "否则人脸像素会被水印改动。", file=sys.stderr)
        for i, f in enumerate(faces, 1):
            boxes.append((f"人脸{i}", f))

    try:
        for i, r in enumerate(args.rect, 1):
            boxes.append((f"矩形{i}", parse_rect(r)))
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2

    if not boxes:
        print("[错误] 没有指定任何保护区：至少给一个 --rect 或加 --face。\n"
              "       不加掩码等于全图均匀失真，人脸与文字区同样会被改动。",
              file=sys.stderr)
        return 2

    if args.snap < 0:
        print("[错误] --snap 不能为负", file=sys.stderr)
        return 2

    # 掩码按 8x8 块生效：块内有任一保护像素则整块跳过。把矩形向外对齐到块边界，
    # 掩码图就与「实际被锁定的块」完全一致，不会出现半个块被涂黑的误导画面。
    snapped: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for tag, (x, y, bw, bh) in boxes:
        sx, sy, sw, sh = snap_rect(x, y, bw, bh, args.snap)
        snapped.append((tag, (x, y, bw, bh), (sx, sy, sw, sh)))
        x0, y0 = max(0, sx), max(0, sy)
        x1, y1 = min(w, sx + sw), min(h, sy + sh)
        if x1 <= x0 or y1 <= y0:
            print(f"[警告] 矩形 ({x},{y},{bw},{bh}) 完全落在图片外，已忽略", file=sys.stderr)
            continue
        mask[y0:y1, x0:x1] = 0

    ratio = float((mask <= 128).mean())
    print(f"原图        : {args.src}  {w}x{h}")
    for tag, (x, y, bw, bh), (sx, sy, sw, sh) in snapped:
        aligned = "" if (sx, sy, sw, sh) == (x, y, bw, bh) else \
            f"  -> 对齐后 x={sx} y={sy} w={sw} h={sh}"
        print(f"保护区      : {tag:<8} x={x} y={y} w={bw} h={bh}{aligned}")
    print(f"锁定面积    : {ratio * 100:.1f}%")

    # 掩码按 8x8 分块生效，任一像素被保护则整块跳过，所以实际锁定面积会更大
    allow = build_block_mask(h, w, mask <= 128)
    locked = int((~allow).sum())
    total = int(allow.size)
    print(f"锁定分块    : {locked}/{total}（{locked / max(total, 1) * 100:.1f}%）"
          f" —— 掩码按 8x8 块生效，实际锁定面积大于像素占比")

    if ratio > args.warn_ratio:
        print(f"[警告] 保护区占比 {ratio * 100:.1f}% 超过 {args.warn_ratio * 100:.0f}%，"
              f"水印冗余会明显下降、抗压缩能力变弱。\n"
              f"         建议缩小保护区，或缩短水印文本（bit 数越少越好覆盖）。",
              file=sys.stderr)

    if not cv2.imwrite(args.dst, mask):
        print(f"[错误] 写不出掩码图：{args.dst}", file=sys.stderr)
        return 2
    print(f"输出        : {args.dst}")

    if args.preview:
        vis = img.copy()
        for _, _, (sx, sy, sw, sh) in snapped:
            cv2.rectangle(vis, (sx, sy), (sx + sw, sy + sh), (0, 0, 255), 2)
        overlay = vis.copy()
        overlay[mask <= 128] = (overlay[mask <= 128] * 0.45 +
                                np.array([0, 0, 255]) * 0.55).astype(np.uint8)
        if not cv2.imwrite(args.preview, overlay):
            print(f"[错误] 写不出预览图：{args.preview}", file=sys.stderr)
            return 2
        print(f"预览        : {args.preview}（红框=实际保护区，已按 {args.snap}px 对齐）")

    print("\n下一步：把掩码传给 bwm_embed.py 的 --protect-mask，"
          "并与水印图、.bwm.json 一起保存。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
