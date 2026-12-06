#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_recover.py —— 鲁棒恢复：处理裁剪 / 缩放 / 灰度 / 局部图片的水印提取

与 bwm_extract.py 的区别：
  bwm_extract.py 假设图片几何未变（尺寸、通道、位置都对得上）。
  bwm_recover.py 用「几何感知引擎」，打乱表按嵌入时的原始尺寸生成，
  因此可以处理裁剪、局部截图、缩放、转灰度。

三种定位方式（按可靠度排序）：
  1. --ref  参考图配准（推荐）：给出原图或原水印图，用 ORB+RANSAC 求变换并反变换回去，
            可应对裁剪、缩放、平移、小角度旋转。
  2. --offset x,y  已知偏移：局部图片左上角在原图中的像素坐标（须 8 的倍数）。
  3. --search  盲搜：无参考图时遍历 8 对齐的块偏移，用 CRC 当判据（慢，但能兜底）。

用法：
    # 平台返回了裁剪/缩放后的图，配准回原图再提取
    python bwm_recover.py --in platform_return.jpg --ref examples/demo_id.png

    # 只有一张局部截图，已知它在原图左上角 (152,160)
    python bwm_recover.py --in crop.png --offset 152,160

    # 什么都不确定，盲搜
    python bwm_recover.py --in crop.png --search

退出码：0 成功；4 提取失败；5 几何/覆盖不足。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from bwm_common import (build_block_mask, load_image, load_protect_mask, read_sidecar,
                        resolve_sidecar_path, sha256_of_file, sidecar_path, unpack_text)
from bwm_geom import GeomEngine, register_to_reference


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="鲁棒水印恢复（裁剪/缩放/灰度/局部）",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="src", required=True, help="待恢复的图片（可被裁剪/缩放/转灰度）")
    p.add_argument("--sidecar", help="参数文件，默认 <图片>.bwm.json；"
                                     "若图片已改名，用 --sidecar 指向原参数文件")
    p.add_argument("--ref", help="参考图（原图或原水印图），用于配准定位")
    p.add_argument("--offset", help="局部图左上角在原图中的像素坐标 'x,y'（须 8 的倍数）")
    p.add_argument("--region", help="只用原图坐标 'x,y,w,h' 内的块做提取")
    p.add_argument("--search", action="store_true", help="盲搜 8 对齐的块偏移（无参考图时）")
    p.add_argument("--search-step", type=int, default=8,
                   help="盲搜步长（像素，默认 8；调大更快但可能漏掉正确位置）")
    p.add_argument("--password-wm", type=int)
    p.add_argument("--password-img", type=int)
    p.add_argument("--d1", type=int)
    p.add_argument("--d2", type=int)
    p.add_argument("--luma-only", action="store_true", help="按仅 Y 通道提取（默认读 sidecar）")
    p.add_argument("--json", action="store_true")
    return p


def to_bgr3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[:, :, :3]
    return img


def parse_xy(s: str) -> tuple[int, int]:
    a, b = s.replace(" ", "").split(",")
    return int(a), int(b)


def parse_region(s: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise ValueError("--region 需要 'x,y,w,h' 四个整数")
    return tuple(parts)  # type: ignore


def main() -> int:
    args = build_parser().parse_args()

    side = args.sidecar or sidecar_path(args.src)
    meta: dict = {}
    try:
        meta = read_sidecar(side)
        print(f"参数文件    : {side}")
    except FileNotFoundError:
        print(f"参数文件    : 未找到 {side}，使用命令行参数")

    embed_size = meta.get("embed_size")
    if not embed_size:
        print("[错误] sidecar 缺少 embed_size，无法建立原始分块网格。\n"
              "       请用新版 bwm_embed.py 重新嵌入，或手工指定 --sidecar。", file=sys.stderr)
        return 5
    eh, ew = embed_size
    n_bits = int(meta.get("wm_bits") or np.array(meta["wm_shape"]).prod())

    password_wm = args.password_wm if args.password_wm is not None else meta.get("password_wm")
    password_img = args.password_img if args.password_img is not None else meta.get("password_img")
    d1 = args.d1 if args.d1 is not None else meta.get("d1", 36)
    d2 = args.d2 if args.d2 is not None else meta.get("d2", 20)
    luma_only = args.luma_only or bool(meta.get("luma_only", False))
    wm_kind = meta.get("wm_kind", "text")

    allow = None
    mp = resolve_sidecar_path(side, meta.get("protect_mask"))
    if mp:
        if not Path(mp).exists():
            # 不能静默降级：掩码缺失时若按「全部块可嵌」提取，
            # 那些从未嵌入水印的保护块会投噪声票，结果不可信。
            print(f"[错误] sidecar 记录了保护掩码但文件不存在：{mp}\n"
                  f"       掩码缺失会让被保护的块参与投票，提取结果不可信。\n"
                  f"       请把掩码图与参数文件放在同一目录，或用 --sidecar 指向正确位置。",
                  file=sys.stderr)
            return 5
        if meta.get("protect_mask_sha256"):
            got = sha256_of_file(mp)
            if got != meta["protect_mask_sha256"]:
                print(f"[错误] 掩码图与嵌入时不一致：{mp}\n"
                      f"       期望 {meta['protect_mask_sha256']}\n       实际 {got}",
                      file=sys.stderr)
                return 5
        allow = build_block_mask(eh, ew, load_protect_mask(mp, eh, ew))
        print(f"保护掩码    : {mp}，锁定 {int((~allow).sum())} 个分块")

    try:
        eng = GeomEngine(embed_h=eh, embed_w=ew, password_wm=password_wm,
                         password_img=password_img, d1=d1, d2=d2, wm_bits=n_bits,
                         allow=allow, luma_only=luma_only)
    except ValueError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2
    print(f"原始网格    : {ew}x{eh} -> {eng.gw}x{eng.gh}={eng.block_num} 块，"
          f"水印 {n_bits} bit，周期 {eng.block_num / n_bits:.1f}x")
    print(f"通道        : {'仅 Y（灰度可存活）' if luma_only else 'YUV 三通道'}")

    img = to_bgr3(load_image(args.src))
    print(f"待检图片    : {args.src}  {img.shape[1]}x{img.shape[0]}")

    # ---- 定位 ----
    offset = (0, 0)
    how = "原样（未做几何处理）"
    candidates: list[tuple[str, np.ndarray, dict]] = []
    if args.ref and args.search:
        print("[错误] --ref 与 --search 互斥：配准已经确定了几何关系，无需再盲搜。",
              file=sys.stderr)
        return 2
    if args.ref:
        ref = to_bgr3(load_image(args.ref))
        try:
            candidates = register_to_reference(img, ref)
            how = "参考图配准"
            for name, _, info in candidates:
                aniso = "（各向异性缩放）" if info["anisotropic"] else ""
                print(f"配准候选    : {name:<11} 匹配 {info['matches']} 内点 {info['inliers']} "
                      f"缩放 x={info['scale_x']} y={info['scale_y']}{aniso} "
                      f"旋转 {info['rotation_deg']}° 平移 {info['translation']}")
        except ValueError as e:
            print(f"[错误] 配准失败：{e}", file=sys.stderr)
            return 5
    elif args.offset:
        offset = parse_xy(args.offset)
        if offset[0] % 8 or offset[1] % 8:
            print(f"[错误] --offset {offset} 必须是 8 的倍数：盲水印按 8x8 像素块定位，"
                  f"偏移不是 8 的倍数时块相位无法对齐。\n"
                  f"       偏移不确定时改用 --ref 配准（可处理任意偏移）。", file=sys.stderr)
            return 5
        how = f"手工偏移 {offset}"
    elif args.search:
        how = "盲搜"
    elif img.shape[:2] != (eh, ew):
        print(f"[错误] 尺寸与嵌入时不一致（{img.shape[1]}x{img.shape[0]} vs {ew}x{eh}），"
              f"且未提供 --ref / --offset / --search。", file=sys.stderr)
        return 5

    region = parse_region(args.region) if args.region else None

    def attempt(image, off, reg=None):
        bits, cnt, info = eng.extract(image, offset_px=off, region=reg)
        if wm_kind != "text":
            return bits, info, None
        try:
            return bits, info, unpack_text(bits)
        except ValueError:
            return bits, info, None

    result = {"image": str(args.src), "locate": how, "wm_bits": n_bits,
              "luma_only": luma_only, "ok": False, "text": None, "error": None}

    # ---- 配准候选：逐个用 CRC 验证，取第一个能解出的 ----
    if candidates:
        picked = None
        for name, warped, info in candidates:
            bits, info2, text = attempt(warped, (0, 0), region)
            if text is not None or wm_kind != "text":
                picked = (name, warped, info, bits, info2, text)
                print(f"配准选用    : {name}（CRC 校验通过）")
                break
            print(f"              {name} 未能解出，继续尝试下一个模型")
        if picked is None:
            print("[失败] 所有配准模型都未能解出水印。\n"
                  "       可能原因：缩放/旋转估计有亚像素误差导致 4x4 块错位、"
                  "图片被转灰度而嵌入时未加 --luma-only、或区域太小未覆盖全部比特。",
                  file=sys.stderr)
            result["error"] = "all registration models failed"
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 4
        name, img, reg_info, bits, info, text = picked
        result["registration"] = reg_info
        how = f"参考图配准（{name}）"
        offset = (0, 0)

    # ---- 盲搜 ----
    if args.search:
        step = max(8, (args.search_step // 8) * 8)
        ih, iw = img.shape[:2]
        if ih > eh or iw > ew:
            print(f"[错误] 待检图 {iw}x{ih} 比嵌入尺寸 {ew}x{eh} 还大，不可能是原图的局部，"
                  f"盲搜不适用。\n"
                  f"       若它是被放大过的整图，请改用 bwm_extract.py --restore-size，"
                  f"或用 --ref 配准。", file=sys.stderr)
            return 5
        cands = []
        for oy in range(0, eh - ih + 1, step):
            for ox in range(0, ew - iw + 1, step):
                cands.append((ox, oy))
        print(f"盲搜        : {len(cands)} 个候选偏移（步长 {step}px）")
        for k, (ox, oy) in enumerate(cands, 1):
            bits, info, text = attempt(img, (ox, oy), region)
            if text is not None:
                print(f"命中        : 偏移 ({ox},{oy})，第 {k}/{len(cands)} 个候选")
                offset, how = (ox, oy), f"盲搜命中 ({ox},{oy})"
                break
        else:
            print("[失败] 盲搜未命中。可能原因：偏移不是 8 的倍数（块相位不对齐）、"
                  "区域太小未覆盖全部水印比特、或图片被转灰度而嵌入时未用 --luma-only。",
                  file=sys.stderr)
            result["error"] = "search exhausted"
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            return 4

    if not candidates:
        bits, info, text = attempt(img, offset, region)
    result["info"] = info
    result["locate"] = how
    print(f"覆盖        : {info['covered_bits']}/{n_bits} bit，"
          f"载体块 min {info['min_carriers']} / 中位 {info['median_carriers']}，"
          f"共用 {info['blocks_used']} 块")

    if info["covered_bits"] < n_bits:
        miss = n_bits - info["covered_bits"]
        print(f"[错误] 有 {miss} 个水印 bit 在该区域内没有任何载体块，无法解码。\n"
              f"       局部提取的硬约束：区域必须覆盖全部 {n_bits} 个 bit 至少一次。\n"
              f"       办法：扩大区域、缩短水印载荷（bit 数越少越好覆盖）、"
              f"或减小保护掩码面积。", file=sys.stderr)
        result["error"] = f"{miss} bits uncovered"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 5

    if wm_kind == "text":
        if text is None:
            try:
                unpack_text(bits)
            except ValueError as e:
                result["error"] = str(e)
                print(f"\n提取失败    : {e}", file=sys.stderr)
                if args.json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                return 4
        result.update(ok=True, text=text)
        print(f"\n提取成功    : {text}")
    else:
        out_wm = "recovered_wm.png"
        cv2.imwrite(out_wm, (255 * bits.reshape(meta["wm_shape"])).astype(np.uint8))
        result.update(ok=True, wm_image=out_wm)
        print(f"图片水印    : 已写出 {out_wm}")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
