#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_embed.py —— 向图片嵌入盲水印（文本或图片水印）

用法示例：
    # 文本水印（溯源标识），推荐输出 PNG 无损
    python bwm_embed.py --in id.jpg --out id_wm.png \
        --text "仅供XX业务实名认证 | uin=1000123456 | 2026-12-06"

    # 图片水印
    python bwm_embed.py --in id.jpg --out id_wm.png --wm-image logo.png

    # 目标平台只收 JPG：直接输出 JPEG，并接受水印鲁棒性下降
    python bwm_embed.py --in id.jpg --out id_wm.jpg --jpg-quality 92 --text "trace-id-001"

    # 压低强度以进一步降低对人脸/OCR 的影响（需同步用同一组 d1/d2 提取）
    python bwm_embed.py --in id.jpg --out id_wm.png --text "trace" --d1 24 --d2 12

重要：
- 默认输出无损格式（PNG/BMP）。JPEG 会二次量化 DCT 系数，盲水印主要靠冗余幸存，
  质量越低越可能解不出。必须出 JPG 时先用 bwm_selftest.py 验证。
- 参数（密码、d1/d2、水印 bit 数）写入 <输出文件>.bwm.json，提取时自动读取。
  请把 sidecar 与水印图一起保存，否则提取要手工补齐参数。
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from bwm_common import (build_block_mask, capacity_bits, check_capacity,
                        load_image, load_protect_mask, make_bwm, mask_stats, pack_text,
                        psnr, sha256_of_file, validate_strength, write_sidecar)
from bwm_geom import GeomEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="向图片嵌入盲水印（blind-watermark）",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", required=True, help="原图路径（会保持不变，不会被覆写）")
    p.add_argument("--out", dest="dst", required=True, help="水印图输出路径，建议 .png")

    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="文本水印内容，如溯源标识")
    g.add_argument("--wm-image", help="图片水印路径（自动转灰度并二值化）")

    p.add_argument("--password-wm", type=int, default=20261206, help="水印打乱密码（默认 20261206）")
    p.add_argument("--password-img", type=int, default=20261206, help="嵌入位置打乱密码（默认 20261206）")
    p.add_argument("--d1", type=int, default=36, help="奇异值量化步长 s[0]（默认 36，越大越鲁棒越失真）")
    p.add_argument("--d2", type=int, default=20, help="奇异值量化步长 s[1]（默认 20，0 表示不启用）")
    p.add_argument("--protect-mask", help="保护掩码图（与原图同尺寸，黑色区域像素零改动，"
                                         "用于避开人脸/文字区）")
    p.add_argument("--luma-only", action="store_true",
                   help="只在 Y 通道嵌入：转灰度后水印仍可提取"
                        "（默认 3 通道嵌入，转灰度即失效）")
    p.add_argument("--engine", choices=["library", "geom"], default="library",
                   help="library=原库路径（默认）；geom=几何感知引擎，支持局部提取/裁剪恢复")
    p.add_argument("--jpg-quality", type=int, default=95,
                   help="输出为 .jpg 时使用的质量（默认 95）")
    p.add_argument("--no-sidecar", action="store_true", help="不写 .bwm.json 参数文件")
    p.add_argument("--force", action="store_true", help="容量不足时仍然尝试（不建议）")
    return p


def main() -> int:
    args = build_parser().parse_args()

    try:
        validate_strength(args.d1, args.d2)
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2

    img = load_image(args.src)
    if img.ndim == 2:  # 灰度图补成 3 通道，库要求 3/4 通道
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    cap = capacity_bits(h, w)

    if args.text is not None:
        wm_kind = "text"
        wm_bit = pack_text(args.text)
        wm_shape = int(wm_bit.size)
        wm_desc = f"文本 {len(args.text.encode('utf-8'))} 字节 -> {wm_shape} bit"
    else:
        wm_kind = "img"
        wm = cv2.imread(args.wm_image, flags=cv2.IMREAD_GRAYSCALE)
        if wm is None:
            print(f"[错误] 读不到水印图片：{args.wm_image}", file=sys.stderr)
            return 2
        wm_bit = (wm.flatten() > 128)
        wm_shape = (wm.shape[0], wm.shape[1])
        wm_desc = f"图片水印 {wm.shape[1]}x{wm.shape[0]} -> {wm_bit.size} bit"

    print(f"原图        : {args.src}  {w}x{h}")
    print(f"水印        : {wm_desc}")
    print(f"可嵌容量    : {cap} bit（冗余倍数 {cap / max(wm_bit.size, 1):.1f}x）")

    try:
        check_capacity(h, w, wm_bit.size)
    except ValueError as e:
        if not args.force:
            print(f"[错误] {e}", file=sys.stderr)
            return 3
        print(f"[警告] {e}", file=sys.stderr)

    allow_blocks = None
    mask_meta = None
    if args.protect_mask:
        protect = load_protect_mask(args.protect_mask, h, w)
        allow_blocks = build_block_mask(h, w, protect)
        st = mask_stats(allow_blocks, int(wm_bit.size))
        print(f"保护掩码    : {args.protect_mask}，锁定 {st['protected_blocks']} 个分块")
        print(f"              每 bit 载体块 最小 {st['min_carriers']} / 中位 {st['median_carriers']}"
              f"（无掩码时 {st['full_carriers']}）")
        if st["dead_bits"]:
            print(f"[错误] 有 {st['dead_bits']} 个水印 bit 的载体块被掩码全部覆盖，"
                  f"这些 bit 必然丢失。请缩小保护区或缩短水印。", file=sys.stderr)
            return 3
        if st["weak_bits"]:
            print(f"[警告] {st['weak_bits']} 个 bit 的载体块不足一半，"
                  f"抗压缩能力会明显下降，请跑 bwm_selftest.py 确认。", file=sys.stderr)
        mask_meta = {"protect_mask": str(args.protect_mask),
                     "protect_mask_sha256": sha256_of_file(args.protect_mask)}

    is_jpeg = args.dst.lower().endswith((".jpg", ".jpeg"))
    if is_jpeg:
        print(f"[提醒] 输出 JPEG（质量 {args.jpg_quality}）：盲水印靠冗余幸存，"
              f"请务必用 bwm_selftest.py 验证可提取性。")

    engine = "geom" if args.luma_only else args.engine
    if args.luma_only and args.engine == "library":
        print("[提醒] --luma-only 只有几何感知引擎支持，已自动切到 geom 引擎。")
    if engine == "geom" and args.no_sidecar:
        print("[警告] geom 引擎的裁剪/局部恢复依赖 sidecar 里的 embed_size，"
              "--no-sidecar 会让 bwm_recover.py 无法工作。", file=sys.stderr)
    if engine == "geom":
        # 几何感知引擎：支持只写 Y 通道（转灰度后水印存活）
        eng = GeomEngine(embed_h=h, embed_w=w, password_wm=args.password_wm,
                         password_img=args.password_img, d1=args.d1, d2=args.d2,
                         wm_bits=int(wm_bit.size), allow=allow_blocks,
                         luma_only=args.luma_only)
        embedded = eng.embed(img[:, :, :3], np.asarray(wm_bit, dtype=bool))
    else:
        bwm = make_bwm(password_wm=args.password_wm, password_img=args.password_img,
                       d1=args.d1, d2=args.d2, allow_blocks=allow_blocks)
        bwm.read_img(img=img)
        bwm.read_wm(wm_bit, mode="bit")
        # core.embed() 返回 float32，交给 cv2.imwrite 会触发隐式深度转换并告警，
        # 这里显式取整转 uint8，保证写出结果确定可复现。
        embedded = bwm.embed()
        embedded = np.clip(np.rint(embedded), 0, 255).astype(np.uint8)

    if is_jpeg:
        cv2.imwrite(args.dst, embedded, [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])
    else:
        cv2.imwrite(args.dst, embedded)

    out = load_image(args.dst)
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    score = psnr(img[:, :, :3], out[:, :, :3])
    print(f"输出        : {args.dst}  PSNR {score:.2f} dB")
    print(f"强度        : d1={args.d1} d2={args.d2}  引擎 {engine}"
          f"{'（仅 Y 通道，灰度可存活）' if args.luma_only else ''}")

    if not args.no_sidecar:
        meta = {
            "source": str(args.src),
            "source_sha256": sha256_of_file(args.src),
            "output": str(args.dst),
            "wm_kind": wm_kind,
            "wm_shape": wm_shape,
            "wm_bits": int(wm_bit.size),
            "embed_size": [int(h), int(w)],
            "password_wm": args.password_wm,
            "password_img": args.password_img,
            "d1": args.d1,
            "d2": args.d2,
            "psnr": round(score, 3),
            "tool": "blind-watermark 0.4.4",
            "engine": engine,
            "luma_only": bool(args.luma_only),
        }
        if mask_meta:
            meta.update(mask_meta)
        side = write_sidecar(args.dst, meta)
        print(f"参数文件    : {side}（提取时需要，请与水印图一同保存）")

    print("\n下一步：用 bwm_extract.py 提取验证；用 bwm_selftest.py 跑压缩/缩放/裁剪攻击测试。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
