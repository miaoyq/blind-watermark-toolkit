#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_extract.py —— 从图片提取盲水印

用法示例：
    # 自动读取同目录的 <图片>.bwm.json 参数文件；密钥从环境变量取
    export BWM_PASSWORD_WM=...  BWM_PASSWORD_IMG=...
    python bwm_extract.py --in id_wm.png

    # 无 sidecar 时手工指定（必须与嵌入时完全一致）
    python bwm_extract.py --in id_wm.png --wm-shape 168 --d1 60 --d2 30 --luma-only

    # 图片水印：把水印图另存出来
    python bwm_extract.py --in id_wm.png --out-wm recovered_logo.png

    # 脚本消费：stdout 只有 JSON，人读日志走 stderr
    python bwm_extract.py --in id_wm.png --json

退出码：0 提取成功；2 参数错误；4 提取失败（帧头/CRC 不匹配或密码不一致）；
        5 几何或尺寸不匹配。
"""
from __future__ import annotations

import argparse
import json
import sys

import cv2
import numpy as np

from bwm_common import (BwmError, imwrite_checked, load_context, load_image, make_bwm,
                        read_sidecar_or_none, sidecar_path, to_bgr3, unpack_text)
from bwm_geom import GeomEngine

CONFIDENCE_NOTE = ("软判决只有 0/0.25/0.5/0.75/1 五档，margin 是判决间隔而非概率，"
                   "只能用于横向比较，不宜当作可信度数值。")


class Logger:
    """人读日志；--json 模式下改走 stderr，保证 stdout 只有 JSON。"""

    def __init__(self, json_mode: bool):
        self.json_mode = json_mode

    def __call__(self, msg: str = "") -> None:
        print(msg, file=sys.stderr if self.json_mode else sys.stdout)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="从图片提取盲水印（blind-watermark）")
    p.add_argument("--in", dest="src", required=True, help="待检测的图片路径")
    p.add_argument("--sidecar", help="参数文件路径，默认 <图片>.bwm.json")
    p.add_argument("--wm-shape", type=int, help="文本水印 bit 数（无 sidecar 时必填）")
    p.add_argument("--wm-shape-2d", help="图片水印尺寸 'HxW'（无 sidecar 且为图片水印时必填）")
    p.add_argument("--wm-kind", choices=["text", "img"], help="水印类型（默认读 sidecar）")
    p.add_argument("--password-wm", type=int, help="建议改用环境变量 BWM_PASSWORD_WM")
    p.add_argument("--password-img", type=int, help="建议改用环境变量 BWM_PASSWORD_IMG")
    p.add_argument("--d1", type=int)
    p.add_argument("--d2", type=int)
    p.add_argument("--luma-only", action="store_true",
                   help="按仅 Y 通道提取（默认读 sidecar；sidecar 丢失时用这个）")
    p.add_argument("--engine", choices=["library", "geom"],
                   help="提取引擎（默认读 sidecar；luma-only 会强制 geom）")
    p.add_argument("--out-wm", help="图片水印模式下的输出路径（默认 recovered_wm.png）")
    p.add_argument("--protect-mask", help="保护掩码图（默认从 sidecar 读取；必须与嵌入时同一张，"
                                         "显式指定会跳过 sha256 校验）")
    p.add_argument("--restore-size", action="store_true",
                   help="图片尺寸与嵌入时不一致时，先缩放回 embed_size 再提取"
                        "（实测缩放后还原可正常提取）")
    p.add_argument("--try-channel-swap", action="store_true",
                   help="提取失败时额外尝试 BGR/RGB 通道互换（平台换通道序会导致提取失败）")
    p.add_argument("--json", action="store_true", help="stdout 只输出 JSON，人读日志走 stderr")
    return p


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

    img = to_bgr3(load_image(args.src))
    h, w = img.shape[:2]

    ctx = load_context(side, meta=meta, image_size=(h, w),
                       password_wm=args.password_wm, password_img=args.password_img,
                       d1=args.d1, d2=args.d2,
                       luma_only=True if args.luma_only else None,
                       engine=args.engine,
                       wm_shape=args.wm_shape_2d or args.wm_shape,
                       wm_kind=args.wm_kind,
                       mask_override=args.protect_mask)

    n_bits = ctx.n_bits
    log(f"待检图片    : {args.src}")
    log(f"水印长度    : {n_bits} bit（类型 {ctx.wm_kind}）")
    log(f"强度        : d1={ctx.d1} d2={ctx.d2}")
    log(f"密钥来源    : password_wm={ctx.password_sources['wm']}，"
        f"password_img={ctx.password_sources['img']}")
    for note in ctx.password_notes:
        log(f"[警告] {note}")

    # ---- 尺寸守卫：分块网格与尺寸强绑定，尺寸变了必须先还原 ----
    eh, ew = ctx.embed_size
    if (h, w) != (eh, ew):
        if not args.restore_size:
            msg = (f"尺寸与嵌入时不一致：当前 {w}x{h}，嵌入时 {ew}x{eh}。\n"
                   f"       盲水印的分块位置由尺寸决定，尺寸不同则分块网格错位，无法提取。\n"
                   f"       处理方式：加 --restore-size 让脚本先缩放回 {ew}x{eh} 再提取。\n"
                   f"       注意：只能还原「纯缩放」；若图片被裁剪或平移过，"
                   f"内容与分块不再对齐，请改用 bwm_recover.py。")
            log(f"[错误] {msg}")
            result["error"] = msg
            return 5
        interp = cv2.INTER_AREA if (w > ew and h > eh) else cv2.INTER_CUBIC
        log(f"尺寸还原    : {w}x{h} -> {ew}x{eh}（--restore-size）")
        img = cv2.resize(img, (ew, eh), interpolation=interp)
        h, w = img.shape[:2]

    if ctx.mask_path:
        log(f"保护掩码    : {ctx.mask_path}，锁定 {int((~ctx.allow).sum())} 个分块")
        if ctx.mask_check_skipped:
            log("[警告] 用了 --protect-mask 显式指定掩码，已跳过 sha256 校验；"
                "掩码与嵌入时不一致会导致提取结果出错。")
    result.update(wm_bits=n_bits, engine=ctx.engine, image_size=[int(h), int(w)],
                  luma_only=ctx.luma_only)

    geom = None
    if ctx.use_geom:
        geom = GeomEngine(embed_h=eh, embed_w=ew, password_wm=ctx.password_wm,
                          password_img=ctx.password_img, d1=ctx.d1, d2=ctx.d2,
                          wm_bits=n_bits, allow=ctx.allow, luma_only=ctx.luma_only)
        log(f"引擎        : geom（{'仅 Y 通道' if ctx.luma_only else 'YUV 三通道'}），"
            f"原始网格 {ew}x{eh}")
    else:
        log("引擎        : library（blind-watermark 原库路径）")

    def run(image: np.ndarray):
        if ctx.use_geom:
            # geom 引擎：全图提取与原库等价，但额外支持 luma-only（转灰度存活）
            bits, _, info, avg = geom.extract(image, offset_px=(0, 0), return_avg=True)
            return bits, np.abs(avg - 0.5), info
        bwm = make_bwm(password_wm=ctx.password_wm, password_img=ctx.password_img,
                       d1=ctx.d1, d2=ctx.d2, allow_blocks=ctx.allow)
        # 走 core.extract 拿原始平均置信度（不先做 kmeans 二值化），
        # 这样既能判 0/1，也能看出哪些 bit 处在临界区。
        avg = bwm.bwm_core.extract(img=image, wm_shape=ctx.wm_shape)
        bwm.wm_size = n_bits
        wm = np.asarray(bwm.extract_decrypt(wm_avg=avg))
        return (wm >= 0.5).astype(np.uint8), np.abs(wm - 0.5), None

    try:
        bits, margin, geom_info = run(img)
        variant = "原图通道序"
    except BwmError as e:
        log(f"[错误] {e}")
        result["error"] = str(e)
        return 5

    if args.try_channel_swap and ctx.wm_kind == "text":
        try:
            unpack_text(bits)
        except ValueError:
            swapped = np.ascontiguousarray(img[:, :, ::-1])
            try:
                bits2, margin2, geom_info2 = run(swapped)
            except BwmError:
                bits2 = None
            if bits2 is not None:
                try:
                    unpack_text(bits2)
                    log("通道互换    : 检测到 BGR/RGB 通道序被平台调换，已换回后成功提取")
                    bits, margin, variant = bits2, margin2, "通道互换后"
                    geom_info = geom_info2
                except ValueError:
                    pass
    elif args.try_channel_swap:
        log("[提醒] --try-channel-swap 只对文本水印生效（图片水印没有 CRC 可作判据）。")

    conf = {
        "min_margin": float(margin.min()),
        "mean_margin": float(margin.mean()),
        "ambiguous_bits": int((margin < 0.1).sum()),
        "note": CONFIDENCE_NOTE,
    }
    result["confidence"] = conf
    result["variant"] = variant
    if geom_info:
        result["coverage"] = geom_info

    if ctx.wm_kind == "img":
        out_wm = args.out_wm or "recovered_wm.png"
        wm_img = (255 * bits.reshape(ctx.wm_shape)).astype(np.uint8)
        imwrite_checked(out_wm, wm_img)
        result.update(ok=True, wm_image=out_wm)
        log(f"图片水印    : 已写出 {out_wm}")
    else:
        try:
            text = unpack_text(bits)
            result.update(ok=True, text=text)
            log(f"\n提取成功    : {text}")
        except ValueError as e:
            result["error"] = str(e)
            log(f"\n提取失败    : {e}")
            if not args.try_channel_swap:
                log("             若平台调换过 BGR/RGB 通道序，可加 --try-channel-swap 重试。")

    log(f"置信度      : 最小间隔 {conf['min_margin']:.3f}，平均 {conf['mean_margin']:.3f}，"
        f"临界 bit {conf['ambiguous_bits']}/{n_bits}")
    return 0 if result["ok"] else 4


if __name__ == "__main__":
    sys.exit(main())
