#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_embed.py —— 向图片嵌入盲水印（文本或图片水印）

用法示例：
    # 文本水印（溯源标识），推荐输出 PNG 无损
    export BWM_PASSWORD_WM=123456789012
    export BWM_PASSWORD_IMG=987654321098
    python bwm_embed.py --in id.jpg --out id_wm.png --text "uin=1000123456|2026-12-06"

    # 图片水印
    python bwm_embed.py --in id.jpg --out id_wm.png --wm-image logo.png

    # 目标平台只收 JPG：直接输出 JPEG，并接受水印鲁棒性下降
    python bwm_embed.py --in id.jpg --out id_wm.jpg --jpg-quality 92 --text "trace-id-001"

重要：
- 默认输出无损格式（PNG/BMP）。JPEG 会二次量化 DCT 系数，盲水印主要靠冗余幸存，
  质量越低越可能解不出。必须出 JPG 时先用 bwm_selftest.py 验证。
- 参数（强度、bit 数、嵌入尺寸、掩码哈希、密钥指纹）写入 <输出文件>.bwm.json。
  请把 sidecar 与水印图一起保存；**密钥不在 sidecar 里**，需单独保管。
- 密钥只从环境变量 BWM_PASSWORD_WM / BWM_PASSWORD_IMG 或命令行读取，
  且必须 >= 9 位（过小的密钥空间可被离线暴力枚举）。

退出码：0 成功；2 参数错误；3 容量不足或嵌入失败。
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from bwm_common import (BwmError, build_block_mask, capacity_bits, check_capacity,
                        imwrite_checked, load_image, load_protect_mask, make_bwm, mask_stats,
                        new_password_salt, pack_text, password_fingerprint, psnr,
                        resolve_passwords, sha256_of_file, validate_strength, write_sidecar)
from bwm_geom import GeomEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="向图片嵌入盲水印（blind-watermark）",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", required=True, help="原图路径（会保持不变，不会被覆写）")
    p.add_argument("--out", dest="dst", required=True, help="水印图输出路径，建议 .png")

    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="文本水印内容，如溯源标识")
    g.add_argument("--wm-image", help="图片水印路径（自动转灰度并二值化）")

    p.add_argument("--password-wm", type=int,
                   help="水印打乱密码（建议改用环境变量 BWM_PASSWORD_WM，命令行会进 shell 历史）")
    p.add_argument("--password-img", type=int,
                   help="嵌入位置打乱密码（建议改用环境变量 BWM_PASSWORD_IMG）")
    p.add_argument("--allow-weak-password", action="store_true",
                   help="允许使用低于 9 位的弱密码（不建议：密钥空间过小可被暴力枚举）")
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
    p.add_argument("--force", action="store_true",
                   help="容量预检不通过时仍继续（geom 引擎有硬上限，溢出时依然会失败）")
    return p


def _embed_library(img, wm_bit, pw_wm, pw_img, d1, d2, allow_blocks):
    bwm = make_bwm(password_wm=pw_wm, password_img=pw_img, d1=d1, d2=d2, allow_blocks=allow_blocks)
    bwm.read_img(img=img)
    bwm.read_wm(wm_bit, mode="bit")
    # core.embed() 返回 float32，交给 cv2.imwrite 会触发隐式深度转换并告警，
    # 这里显式取整转 uint8，保证写出结果确定可复现。
    embedded = bwm.embed()
    return np.clip(np.rint(embedded), 0, 255).astype(np.uint8)


def main() -> int:
    args = build_parser().parse_args()
    try:
        return _run(args)
    except BwmError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2


def _run(args) -> int:
    try:
        validate_strength(args.d1, args.d2)
        pw_wm, pw_img, pw_sources, pw_notes = resolve_passwords(
            args.password_wm, args.password_img, {}, strict=not args.allow_weak_password)
    except BwmError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2
    for note in pw_notes:
        print(f"[警告] {note}", file=sys.stderr)

    raw = load_image(args.src)
    alpha = None
    if raw.ndim == 2:  # 灰度图补成 3 通道，库要求 3/4 通道
        img = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        # alpha 单独留存，嵌入后原样贴回（4 通道进 -> 4 通道出）
        alpha = raw[:, :, 3].copy()
        img = np.ascontiguousarray(raw[:, :, :3])
    else:
        img = raw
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
    print(f"密钥来源    : password_wm={pw_sources['wm']}，password_img={pw_sources['img']}")

    try:
        check_capacity(h, w, wm_bit.size)
    except BwmError as e:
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
        if alpha is not None:
            print("[提醒] JPEG 不支持透明通道，alpha 将被丢弃。")

    engine = "geom" if args.luma_only else args.engine
    if args.luma_only and args.engine == "library":
        print("[提醒] --luma-only 只有几何感知引擎支持，已自动切到 geom 引擎。")
    if engine == "geom" and args.no_sidecar:
        print("[警告] geom 引擎的裁剪/局部恢复依赖 sidecar 里的 embed_size，"
              "--no-sidecar 会让 bwm_recover.py 无法工作。", file=sys.stderr)

    try:
        if engine == "geom":
            eng = GeomEngine(embed_h=h, embed_w=w, password_wm=pw_wm,
                             password_img=pw_img, d1=args.d1, d2=args.d2,
                             wm_bits=int(wm_bit.size), allow=allow_blocks,
                             luma_only=args.luma_only)
            embedded = eng.embed(img, np.asarray(wm_bit, dtype=bool))
        else:
            embedded = _embed_library(img, wm_bit, pw_wm, pw_img, args.d1, args.d2, allow_blocks)
    except BwmError as e:
        print(f"[错误] 嵌入失败：{e}", file=sys.stderr)
        return 3

    # alpha 贴回：4 通道进 -> 4 通道出（library 路径在 alpha 全不透明时会自己丢掉，这里补回）
    if alpha is not None and embedded.ndim == 3 and embedded.shape[2] == 3:
        embedded = np.dstack([embedded, alpha])

    if is_jpeg:
        imwrite_checked(args.dst, embedded[:, :, :3] if embedded.ndim == 3 else embedded,
                        [cv2.IMWRITE_JPEG_QUALITY, args.jpg_quality])
    else:
        imwrite_checked(args.dst, embedded)

    out = load_image(args.dst)
    out3 = out if out.ndim == 2 else out[:, :, :3]
    if out3.ndim == 2:
        out3 = cv2.cvtColor(out3, cv2.COLOR_GRAY2BGR)
    score = psnr(img, out3)
    print(f"输出        : {args.dst}  PSNR {score:.2f} dB")
    print(f"强度        : d1={args.d1} d2={args.d2}  引擎 {engine}"
          f"{'（仅 Y 通道，灰度可存活）' if args.luma_only else ''}")

    if not args.no_sidecar:
        salt = new_password_salt()
        meta = {
            "source": str(args.src),
            "source_sha256": sha256_of_file(args.src),
            "output": str(args.dst),
            "wm_kind": wm_kind,
            "wm_shape": wm_shape,
            "wm_bits": int(wm_bit.size),
            "embed_size": [int(h), int(w)],
            # 密钥只存加盐指纹，用于提取时快速判定「密钥是否给错」；明文绝不落盘
            "password_salt": salt,
            "password_fingerprint": {
                "wm": password_fingerprint(pw_wm, salt),
                "img": password_fingerprint(pw_img, salt),
            },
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
        print("密钥提醒    : sidecar 不含明文密码，请把 BWM_PASSWORD_WM / BWM_PASSWORD_IMG "
              "单独记录；丢失密钥则水印不可提取。")

    print("\n下一步：用 bwm_extract.py 提取验证；用 bwm_selftest.py 跑压缩/缩放/裁剪攻击测试。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
