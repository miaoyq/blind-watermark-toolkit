#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_extract.py —— 从图片提取盲水印

用法示例：
    # 自动读取同目录的 <图片>.bwm.json 参数文件
    python bwm_extract.py --in id_wm.png

    # 无 sidecar 时手工指定（必须与嵌入时完全一致）
    python bwm_extract.py --in id_wm.png --wm-shape 208 \
        --password-wm 20261206 --password-img 20261206 --d1 36 --d2 20

    # 图片水印：把水印图另存出来
    python bwm_extract.py --in id_wm.png --out-wm recovered_logo.png

退出码：0 提取成功；4 提取失败（帧头/CRC 不匹配或密码不一致）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bwm_common import (build_block_mask, load_image, load_protect_mask, make_bwm,
                        read_sidecar, resolve_sidecar_path, sha256_of_file,
                        sidecar_path, unpack_text)
from bwm_geom import GeomEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从图片提取盲水印（blind-watermark）")
    p.add_argument("--in", dest="src", required=True, help="待检测的图片路径")
    p.add_argument("--sidecar", help="参数文件路径，默认 <图片>.bwm.json")
    p.add_argument("--wm-shape", type=int, help="文本水印 bit 数（无 sidecar 时必填）")
    p.add_argument("--wm-shape-2d", help="图片水印尺寸 'HxW'（无 sidecar 且为图片水印时必填）")
    p.add_argument("--wm-kind", choices=["text", "img"], default="text")
    p.add_argument("--password-wm", type=int)
    p.add_argument("--password-img", type=int)
    p.add_argument("--d1", type=int)
    p.add_argument("--d2", type=int)
    p.add_argument("--out-wm", help="图片水印模式下的输出路径")
    p.add_argument("--protect-mask", help="保护掩码图（默认从 sidecar 读取；必须与嵌入时同一张）")
    p.add_argument("--restore-size", action="store_true",
                   help="图片尺寸与嵌入时不一致时，先缩放回 embed_size 再提取"
                        "（实测缩放后还原可正常提取）")
    p.add_argument("--try-channel-swap", action="store_true",
                   help="提取失败时额外尝试 BGR/RGB 通道互换（平台换通道序会导致提取失败）")
    p.add_argument("--json", action="store_true", help="以 JSON 输出结果，便于脚本消费")
    return p


def main() -> int:
    args = build_parser().parse_args()

    meta: dict = {}
    side = args.sidecar or sidecar_path(args.src)
    try:
        meta = read_sidecar(side)
        print(f"参数文件    : {side}")
    except FileNotFoundError:
        print(f"参数文件    : 未找到 {side}，使用命令行参数")

    wm_kind = args.wm_kind if not meta else meta.get("wm_kind", args.wm_kind)
    password_wm = args.password_wm if args.password_wm is not None else meta.get("password_wm")
    password_img = args.password_img if args.password_img is not None else meta.get("password_img")
    d1 = args.d1 if args.d1 is not None else meta.get("d1", 36)
    d2 = args.d2 if args.d2 is not None else meta.get("d2", 20)

    if meta and args.wm_shape is None and args.wm_shape_2d is None:
        wm_shape = meta["wm_shape"]
    elif args.wm_shape_2d:
        hh, ww = args.wm_shape_2d.lower().split("x")
        wm_shape = (int(hh), int(ww))
    elif args.wm_shape is not None:
        wm_shape = args.wm_shape
    else:
        print("[错误] 缺少水印长度：--wm-shape 或 --wm-shape-2d", file=sys.stderr)
        return 2

    if password_wm is None or password_img is None:
        print("[错误] 缺少密码：--password-wm / --password-img", file=sys.stderr)
        return 2

    n_bits = int(np.array(wm_shape).prod())
    print(f"待检图片    : {args.src}")
    print(f"水印长度    : {n_bits} bit（类型 {wm_kind}）")
    print(f"强度        : d1={d1} d2={d2}")

    img = load_image(args.src)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    h, w = img.shape[:2]

    # ---- 尺寸守卫：分块网格与尺寸强绑定，尺寸变了必须先还原 ----
    embed_size = meta.get("embed_size")
    if embed_size and [h, w] != list(embed_size):
        eh, ew = embed_size
        if not args.restore_size:
            print(f"[错误] 尺寸与嵌入时不一致：当前 {w}x{h}，嵌入时 {ew}x{eh}。\n"
                  f"       盲水印的分块位置由尺寸决定，尺寸不同则分块网格错位，无法提取。\n"
                  f"       处理方式：加 --restore-size 让脚本先缩放回 {ew}x{eh} 再提取。\n"
                  f"       注意：只能还原「纯缩放」；若图片被裁剪或平移过，"
                  f"内容与分块不再对齐，水印不可恢复。", file=sys.stderr)
            return 5
        interp = cv2.INTER_AREA if (w > ew and h > eh) else cv2.INTER_CUBIC
        print(f"尺寸还原    : {w}x{h} -> {ew}x{eh}（--restore-size）")
        img = cv2.resize(img, (ew, eh), interpolation=interp)
        h, w = img.shape[:2]

    mask_path = args.protect_mask or resolve_sidecar_path(side, meta.get("protect_mask"))
    allow_blocks = None
    if mask_path:
        if not Path(mask_path).exists():
            print(f"[错误] 找不到保护掩码：{mask_path}\n"
                  f"       sidecar 里记录的是相对路径，请确认掩码图与参数文件在同一目录，"
                  f"或用 --protect-mask 显式指定。", file=sys.stderr)
            return 2
        if meta.get("protect_mask_sha256") and args.protect_mask is None:
            got = sha256_of_file(mask_path)
            if got != meta["protect_mask_sha256"]:
                print(f"[错误] 掩码图与嵌入时不一致：{mask_path}\n"
                      f"       期望 {meta['protect_mask_sha256']}\n       实际 {got}\n"
                      f"       掩码不同会导致被保护的块参与平均，提取结果必然出错。",
                      file=sys.stderr)
                return 2
        allow_blocks = build_block_mask(h, w, load_protect_mask(mask_path, h, w))
        print(f"保护掩码    : {mask_path}，锁定 {int((~allow_blocks).sum())} 个分块")

    # ---- 引擎选择：sidecar 记录了 engine / luma_only，必须照做 ----
    # 实测：luma-only 嵌入的图若按原库三通道提取会 71/168 误码、必然失败，
    # 所以这里不能只看 d1/d2，必须把 luma_only / engine 一起读出来。
    luma_only = bool(meta.get("luma_only", False))
    use_geom = luma_only or meta.get("engine") == "geom"
    geom = None
    if use_geom:
        eh, ew = meta.get("embed_size") or [h, w]
        try:
            geom = GeomEngine(embed_h=eh, embed_w=ew, password_wm=password_wm,
                              password_img=password_img, d1=d1, d2=d2, wm_bits=n_bits,
                              allow=allow_blocks, luma_only=luma_only)
        except ValueError as e:
            print(f"[错误] {e}", file=sys.stderr)
            return 2
        print(f"引擎        : geom（{'仅 Y 通道' if luma_only else 'YUV 三通道'}），"
              f"原始网格 {ew}x{eh}")
    else:
        print("引擎        : library（blind-watermark 原库路径）")

    def run(image: np.ndarray):
        if use_geom:
            # geom 引擎：全图提取与原库等价，但额外支持 luma-only（转灰度存活）
            bits, _, info, avg = geom.extract(image, offset_px=(0, 0), return_avg=True)
            return bits, np.abs(avg - 0.5), info
        bwm = make_bwm(password_wm=password_wm, password_img=password_img, d1=d1, d2=d2,
                       allow_blocks=allow_blocks)
        # 走 core.extract 拿原始平均置信度（不先做 kmeans 二值化），
        # 这样既能判 0/1，也能看出哪些 bit 处在临界区。
        avg = bwm.bwm_core.extract(img=image, wm_shape=wm_shape)
        bwm.wm_size = n_bits
        wm = np.asarray(bwm.extract_decrypt(wm_avg=avg))
        return (wm >= 0.5).astype(np.uint8), np.abs(wm - 0.5), None

    try:
        bits, margin, geom_info = run(img)
        variant = "原图通道序"
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 5

    if args.try_channel_swap and wm_kind == "text":
        try:
            unpack_text(bits)
        except ValueError:
            swapped = img[:, :, ::-1].copy()
            bits2, margin2, geom_info2 = run(swapped)
            try:
                unpack_text(bits2)
                print("通道互换    : 检测到 BGR/RGB 通道序被平台调换，已换回后成功提取")
                bits, margin, variant = bits2, margin2, "通道互换后"
                geom_info = geom_info2
            except ValueError:
                pass
    conf = {
        "min_margin": float(margin.min()),
        "mean_margin": float(margin.mean()),
        "ambiguous_bits": int((margin < 0.1).sum()),
    }

    result = {"image": str(args.src), "wm_bits": n_bits, "variant": variant,
              "engine": "geom" if use_geom else "library",
              "image_size": [int(h), int(w)],
              "confidence": conf, "ok": False, "text": None, "error": None}
    if geom_info:
        result["coverage"] = geom_info

    if wm_kind == "img":
        out_wm = args.out_wm or "recovered_wm.png"
        wm_img = (255 * bits.reshape(wm_shape)).astype(np.uint8)
        cv2.imwrite(out_wm, wm_img)
        result.update(ok=True, wm_image=out_wm)
        print(f"图片水印    : 已写出 {out_wm}")
    else:
        try:
            text = unpack_text(bits)
            result.update(ok=True, text=text)
            print(f"\n提取成功    : {text}")
        except ValueError as e:
            result.update(error=str(e))
            print(f"\n提取失败    : {e}", file=sys.stderr)
            if not args.try_channel_swap:
                print("             若平台调换过 BGR/RGB 通道序，可加 --try-channel-swap 重试。",
                      file=sys.stderr)

    print(f"置信度      : 最小间隔 {conf['min_margin']:.3f}，平均 {conf['mean_margin']:.3f}，"
          f"临界 bit {conf['ambiguous_bits']}/{n_bits}")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 4


if __name__ == "__main__":
    sys.exit(main())
