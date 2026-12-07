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
            可应对裁剪、缩放、平移、小角度旋转。配准后补边的块会被剔除，不参与投票。
  2. --offset x,y  已知偏移：局部图片左上角在原图中的像素坐标（须 8 的倍数）。
  3. --search  盲搜：无参考图时遍历 8 对齐的块偏移，用 CRC 当判据（仅文本水印）。

用法：
    export BWM_PASSWORD_WM=...  BWM_PASSWORD_IMG=...
    # 平台返回了裁剪/缩放后的图，配准回原图再提取
    python bwm_recover.py --in platform_return.jpg --ref examples/demo_id.png

    # 只有一张局部截图，已知它在原图左上角 (152,160)
    python bwm_recover.py --in crop.png --offset 152,160

    # 什么都不确定，盲搜
    python bwm_recover.py --in crop.png --search

退出码：0 成功；2 参数错误；4 提取失败；5 几何/覆盖不足。
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from bwm_common import (BwmError, imwrite_checked, load_context, load_image,
                        read_sidecar_or_none, sidecar_path, to_bgr3, unpack_text)
from bwm_geom import GeomEngine, register_to_reference


class Logger:
    """人读日志；--json 模式下改走 stderr，保证 stdout 只有 JSON。"""

    def __init__(self, json_mode: bool):
        self.json_mode = json_mode

    def __call__(self, msg: str = "") -> None:
        print(msg, file=sys.stderr if self.json_mode else sys.stdout)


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
    p.add_argument("--password-wm", type=int, help="建议改用环境变量 BWM_PASSWORD_WM")
    p.add_argument("--password-img", type=int, help="建议改用环境变量 BWM_PASSWORD_IMG")
    p.add_argument("--d1", type=int)
    p.add_argument("--d2", type=int)
    p.add_argument("--luma-only", action="store_true", help="按仅 Y 通道提取（默认读 sidecar）")
    p.add_argument("--protect-mask", help="保护掩码图（默认从 sidecar 读取；"
                                          "显式指定会跳过 sha256 校验）")
    p.add_argument("--out-wm", help="图片水印模式下的输出路径（默认 recovered_wm.png）")
    p.add_argument("--json", action="store_true", help="stdout 只输出 JSON，人读日志走 stderr")
    return p


def parse_xy(s: str) -> tuple[int, int]:
    a, b = s.replace(" ", "").split(",")
    return int(a), int(b)


def parse_region(s: str) -> tuple[int, int, int, int]:
    parts = [int(v) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise BwmError("--region 需要 'x,y,w,h' 四个整数")
    return tuple(parts)  # type: ignore


def main() -> int:
    args = build_parser().parse_args()
    log = Logger(args.json)
    result = {"image": str(args.src), "ok": False, "text": None, "error": None}
    try:
        code = _run(args, log, result)
    except BwmError as e:
        log(f"[错误] {e}")
        result["error"] = str(e)
        code = 2
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return code


def _run(args, log: Logger, result: dict) -> int:
    side = args.sidecar or sidecar_path(args.src)
    meta = read_sidecar_or_none(side)
    if meta:
        log(f"参数文件    : {side}")
    else:
        log(f"参数文件    : 未找到或无法解析 {side}，使用命令行参数")

    ctx = load_context(side, meta=meta,
                       password_wm=args.password_wm, password_img=args.password_img,
                       d1=args.d1, d2=args.d2,
                       luma_only=True if args.luma_only else None,
                       mask_override=args.protect_mask,
                       require_embed_size=True)
    eh, ew = ctx.embed_size
    n_bits = ctx.n_bits

    if ctx.mask_path:
        log(f"保护掩码    : {ctx.mask_path}，锁定 {int((~ctx.allow).sum())} 个分块")
        if ctx.mask_check_skipped:
            log("[警告] 用了 --protect-mask 显式指定掩码，已跳过 sha256 校验；"
                "掩码与嵌入时不一致会导致提取结果出错。")
    log(f"密钥来源    : password_wm={ctx.password_sources['wm']}，"
        f"password_img={ctx.password_sources['img']}")
    for note in ctx.password_notes:
        log(f"[警告] {note}")

    eng = GeomEngine(embed_h=eh, embed_w=ew, password_wm=ctx.password_wm,
                     password_img=ctx.password_img, d1=ctx.d1, d2=ctx.d2,
                     wm_bits=n_bits, allow=ctx.allow, luma_only=ctx.luma_only)
    log(f"原始网格    : {ew}x{eh} -> {eng.gw}x{eng.gh}={eng.block_num} 块，"
        f"水印 {n_bits} bit，周期 {eng.block_num / n_bits:.1f}x")
    log(f"通道        : {'仅 Y（灰度可存活）' if ctx.luma_only else 'YUV 三通道'}")

    img = to_bgr3(load_image(args.src))
    log(f"待检图片    : {args.src}  {img.shape[1]}x{img.shape[0]}")
    result.update(wm_bits=n_bits, luma_only=ctx.luma_only, engine="geom")

    # ---- 定位 ----
    offset = (0, 0)
    how = "原样（未做几何处理）"
    candidates: list[tuple[str, np.ndarray, dict, np.ndarray]] = []
    if args.ref and args.search:
        msg = "--ref 与 --search 互斥：配准已经确定了几何关系，无需再盲搜。"
        log(f"[错误] {msg}")
        result["error"] = msg
        return 2
    if args.ref:
        ref = to_bgr3(load_image(args.ref))
        candidates = register_to_reference(img, ref)
        how = "参考图配准"
        for name, _, info, _ in candidates:
            aniso = "（各向异性缩放）" if info["anisotropic"] else ""
            log(f"配准候选    : {name:<11} 匹配 {info['matches']} 内点 {info['inliers']} "
                f"缩放 x={info['scale_x']} y={info['scale_y']}{aniso} "
                f"旋转 {info['rotation_deg']}° 平移 {info['translation']} "
                f"有效块 {info['valid_blocks']}（{info['valid_ratio'] * 100:.1f}%）")
    elif args.offset:
        try:
            offset = parse_xy(args.offset)
        except ValueError:
            msg = f"--offset 格式应为 'x,y'，收到 {args.offset!r}"
            log(f"[错误] {msg}")
            result["error"] = msg
            return 2
        if offset[0] % 8 or offset[1] % 8:
            msg = (f"--offset {offset} 必须是 8 的倍数：盲水印按 8x8 像素块定位，"
                   f"偏移不是 8 的倍数时块相位无法对齐。\n"
                   f"       偏移不确定时改用 --ref 配准（可处理任意偏移）。")
            log(f"[错误] {msg}")
            result["error"] = msg
            return 5
        how = f"手工偏移 {offset}"
    elif args.search:
        how = "盲搜"
        if ctx.wm_kind != "text":
            msg = ("--search 需要 CRC 作命中判据，图片水印没有 CRC，无法盲搜。\n"
                   "       请改用 --ref 配准或 --offset 指定偏移。")
            log(f"[错误] {msg}")
            result["error"] = msg
            return 2
    elif img.shape[:2] != (eh, ew):
        msg = (f"尺寸与嵌入时不一致（{img.shape[1]}x{img.shape[0]} vs {ew}x{eh}），"
               f"且未提供 --ref / --offset / --search。")
        log(f"[错误] {msg}")
        result["error"] = msg
        return 5

    region = parse_region(args.region) if args.region else None

    def attempt(image, off, reg=None, prep=None, block_filter=None):
        if prep is None:
            prep = eng.prepare(image)
        bits, cnt, info = eng.extract_prepared(prep, offset_px=off, region=reg,
                                               block_filter=block_filter)
        if ctx.wm_kind != "text":
            return bits, info, None
        try:
            return bits, info, unpack_text(bits)
        except ValueError:
            return bits, info, None

    # ---- 配准候选：逐个用 CRC 验证，取第一个能解出的 ----
    bits = info = text = None
    if candidates:
        picked = None
        for name, warped, reg_info, valid in candidates:
            b, i, t = attempt(warped, (0, 0), region, block_filter=valid)
            if t is not None or ctx.wm_kind != "text":
                picked = (name, reg_info, b, i, t)
                log(f"配准选用    : {name}（CRC 校验通过）")
                break
            log(f"              {name} 未能解出，继续尝试下一个模型")
        if picked is None:
            msg = ("所有配准模型都未能解出水印。\n"
                   "       可能原因：缩放/旋转估计有亚像素误差导致 4x4 块错位、"
                   "图片被转灰度而嵌入时未加 --luma-only、或区域太小未覆盖全部比特。")
            log(f"[失败] {msg}")
            result["error"] = msg
            return 4
        name, reg_info, bits, info, text = picked
        result["registration"] = reg_info
        how = f"参考图配准（{name}）"
        offset = (0, 0)

    # ---- 盲搜 ----
    elif args.search:
        step = max(8, (args.search_step // 8) * 8)
        ih, iw = img.shape[:2]
        if ih > eh or iw > ew:
            msg = (f"待检图 {iw}x{ih} 比嵌入尺寸 {ew}x{eh} 还大，不可能是原图的局部，"
                   f"盲搜不适用。\n"
                   f"       若它是被放大过的整图，请改用 bwm_extract.py --restore-size，"
                   f"或用 --ref 配准。")
            log(f"[错误] {msg}")
            result["error"] = msg
            return 5
        cands = [(ox, oy) for oy in range(0, eh - ih + 1, step)
                 for ox in range(0, ew - iw + 1, step)]
        log(f"盲搜        : {len(cands)} 个候选偏移（步长 {step}px）")
        # DCT 系数与偏移无关，只算一次；每个候选只重做 gather + SVD
        prep = eng.prepare(img)
        hit = None
        for k, (ox, oy) in enumerate(cands, 1):
            b, i, t = attempt(img, (ox, oy), region, prep=prep)
            if t is not None:
                hit = (ox, oy, k, b, i, t)
                break
        if hit is None:
            msg = ("盲搜未命中。可能原因：偏移不是 8 的倍数（块相位不对齐）、"
                   "区域太小未覆盖全部水印比特、或图片被转灰度而嵌入时未用 --luma-only。")
            log(f"[失败] {msg}")
            result["error"] = msg
            return 4
        ox, oy, k, bits, info, text = hit
        log(f"命中        : 偏移 ({ox},{oy})，第 {k}/{len(cands)} 个候选")
        offset, how = (ox, oy), f"盲搜命中 ({ox},{oy})"

    else:
        bits, info, text = attempt(img, offset, region)

    result["info"] = info
    result["locate"] = how
    log(f"覆盖        : {info['covered_bits']}/{n_bits} bit，"
        f"载体块 min {info['min_carriers']} / 中位 {info['median_carriers']}，"
        f"共用 {info['blocks_used']} 块")

    if info["covered_bits"] < n_bits:
        miss = n_bits - info["covered_bits"]
        msg = (f"有 {miss} 个水印 bit 在该区域内没有任何载体块，无法解码。\n"
               f"       局部提取的硬约束：区域必须覆盖全部 {n_bits} 个 bit 至少一次。\n"
               f"       办法：扩大区域、缩短水印载荷（bit 数越少越好覆盖）、"
               f"或减小保护掩码面积。")
        log(f"[错误] {msg}")
        result["error"] = f"{miss} bits uncovered"
        return 5

    if ctx.wm_kind == "text":
        if text is None:
            try:
                text = unpack_text(bits)
            except ValueError as e:
                result["error"] = str(e)
                log(f"\n提取失败    : {e}")
                return 4
        result.update(ok=True, text=text)
        log(f"\n提取成功    : {text}")
    else:
        out_wm = args.out_wm or "recovered_wm.png"
        imwrite_checked(out_wm, (255 * bits.reshape(ctx.wm_shape)).astype(np.uint8))
        result.update(ok=True, wm_image=out_wm)
        log(f"图片水印    : 已写出 {out_wm}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
