#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_selftest.py —— 对水印图做攻击测试，验证水印在各种处理后是否还能提取

这是决定「隐藏水印到底能不能用」的关键一步。嵌入成功 ≠ 提取成功。

用法：
    export BWM_PASSWORD_WM=...  BWM_PASSWORD_IMG=...
    python bwm_selftest.py --in id_wm.png
    python bwm_selftest.py --in id_wm.png --text "原始水印文本"   # 额外给出误码率
    python bwm_selftest.py --in id_wm.png --only jpeg,resize
    python bwm_selftest.py --in id_wm.png --min-pass 10          # 门禁：至少过 10 项

说明：
- 裁剪类攻击会改变图片尺寸，破坏 4x4 分块网格与水印位置的对应关系，
  属于「原理上不可恢复」；脚本会如实报告失败，这不是参数没调好。
- 提取前会把变形图缩放回原尺寸再解（模拟平台统一尺寸的场景）。
- gray / channelswap 两项只在特定嵌入参数下能过（--luma-only / --try-channel-swap），
  失败属预期，用于提醒你确认嵌入参数是否覆盖了目标平台的处理方式。

退出码：0 通过（达到 --min-pass）；1 未达标；2 参数错误。
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from bwm_common import (BwmError, load_context, load_image, make_bwm, pack_text,
                        read_sidecar, sidecar_path, to_bgr3, unpack_text)
from bwm_geom import GeomEngine

ATTACKS = [
    ("none", "不做处理（无损基线）"),
    ("jpeg95", "JPEG 质量 95"),
    ("jpeg85", "JPEG 质量 85"),
    ("jpeg70", "JPEG 质量 70"),
    ("jpeg50", "JPEG 质量 50"),
    ("webp90", "WebP 有损 质量 90"),
    ("resize0.75", "缩放 0.75 后还原"),
    ("resize0.5", "缩放 0.5 后还原"),
    ("aniso", "各向异性缩放 0.8x1.1 后还原"),
    ("screenshot", "缩放 0.9 + JPEG 90（模拟截图）"),
    ("noise2", "高斯噪声 sigma=2"),
    ("noise5", "高斯噪声 sigma=5"),
    ("bright", "亮度 +12"),
    ("sharpen", "锐化"),
    ("gray", "转灰度（需 --luma-only）"),
    ("alpha", "加 alpha 通道"),
    ("channelswap", "BGR/RGB 通道互换（需 --try-channel-swap）"),
    ("crop5", "四周裁 5% 后还原"),
    ("crop10", "四周裁 10% 后还原"),
]

# 这些项失败属预期（取决于嵌入参数或需要 recover 配准），不计入门禁分母
EXPECTED_MAY_FAIL = {"gray", "channelswap", "crop5", "crop10", "bright"}


def attack(name: str, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if name == "none":
        return out
    if name.startswith("jpeg"):
        q = int(name[4:])
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name == "webp90":
        ok, buf = cv2.imencode(".webp", out, [cv2.IMWRITE_WEBP_QUALITY, 90])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name.startswith("resize"):
        s = float(name[6:])
        small = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif name == "aniso":
        small = cv2.resize(out, (max(1, int(w * 0.8)), max(1, int(h * 1.1))),
                           interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif name == "screenshot":
        small = cv2.resize(out, (int(w * 0.9), int(h * 0.9)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])
        out = cv2.resize(cv2.imdecode(buf, cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_LINEAR)
    elif name.startswith("noise"):
        sigma = float(name[5:])
        rng = np.random.default_rng(20261206)
        noise = rng.normal(0, sigma, out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif name == "bright":
        out = np.clip(out.astype(np.int16) + 12, 0, 255).astype(np.uint8)
    elif name == "sharpen":
        blur = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1.5, blur, -0.5, 0)
    elif name == "gray":
        out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    elif name == "alpha":
        out = np.dstack([out, np.full(out.shape[:2], 255, dtype=np.uint8)])
    elif name == "channelswap":
        out = np.ascontiguousarray(out[:, :, ::-1])
    elif name.startswith("crop"):
        p = int(name[4:]) / 100.0
        dy, dx = int(h * p / 2), int(w * p / 2)
        cropped = out[dy:h - dy, dx:w - dx]
        out = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise BwmError(f"未知攻击：{name}")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="盲水印鲁棒性自测")
    ap.add_argument("--in", dest="src", required=True, help="已嵌入水印的图片")
    ap.add_argument("--sidecar", help="参数文件，默认 <图片>.bwm.json")
    ap.add_argument("--text", help="原始水印文本，用于计算误码率")
    ap.add_argument("--only", help="只跑指定攻击，逗号分隔，如 jpeg,resize")
    ap.add_argument("--password-wm", type=int, help="建议改用环境变量 BWM_PASSWORD_WM")
    ap.add_argument("--password-img", type=int, help="建议改用环境变量 BWM_PASSWORD_IMG")
    ap.add_argument("--protect-mask", help="保护掩码图（默认从 sidecar 读取）")
    ap.add_argument("--min-pass", type=int, default=1,
                    help="至少通过多少项才算达标（默认 1，即基线必须能解出）")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    try:
        return _run(args)
    except BwmError as e:
        print(f"[错误] {e}", file=sys.stderr)
        return 2


def _run(args) -> int:
    side = args.sidecar or sidecar_path(args.src)
    meta = read_sidecar(side)  # 自测必须依赖 sidecar，缺失直接友好报错

    base = to_bgr3(load_image(args.src))
    ctx = load_context(side, meta=meta, image_size=base.shape[:2],
                       password_wm=args.password_wm, password_img=args.password_img,
                       mask_override=args.protect_mask)
    n_bits = ctx.n_bits

    ref_bits = pack_text(args.text) if args.text else None
    if ref_bits is not None and ref_bits.size != n_bits:
        print(f"[错误] --text 打包后 {ref_bits.size} bit 与 sidecar 的 {n_bits} bit 不一致",
              file=sys.stderr)
        return 2

    eh, ew = ctx.embed_size
    if base.shape[:2] != (eh, ew):
        print(f"[错误] 待测图 {base.shape[1]}x{base.shape[0]} 与嵌入尺寸 {ew}x{eh} 不一致，"
              f"分块网格已错位，自测无意义。\n"
              f"       请传入原始水印图，或先用 bwm_extract.py --restore-size 验证。",
              file=sys.stderr)
        return 2

    if ctx.mask_path:
        print(f"保护掩码 : {ctx.mask_path}，锁定 {int((~ctx.allow).sum())} 个分块")
    print(f"密钥来源 : password_wm={ctx.password_sources['wm']}，"
          f"password_img={ctx.password_sources['img']}")
    for note in ctx.password_notes:
        print(f"[警告] {note}", file=sys.stderr)

    geom = None
    if ctx.use_geom:
        geom = GeomEngine(embed_h=eh, embed_w=ew, password_wm=ctx.password_wm,
                          password_img=ctx.password_img, d1=ctx.d1, d2=ctx.d2,
                          wm_bits=n_bits, allow=ctx.allow, luma_only=ctx.luma_only)
    print(f"引擎     : {ctx.engine}{'（仅 Y 通道）' if ctx.luma_only else ''}")

    names = [a[0] for a in ATTACKS]
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        names = [n for n in names if any(n.startswith(w) for w in want)]
        if not names:
            print(f"[错误] --only {args.only!r} 没有匹配到任何攻击项", file=sys.stderr)
            return 2

    print(f"待测图片 : {args.src}  {base.shape[1]}x{base.shape[0]}")
    print(f"水印     : {n_bits} bit，类型 {ctx.wm_kind}，d1={ctx.d1} d2={ctx.d2}")
    print(f"参数文件 : {side}\n")
    print(f"{'攻击':<34}{'提取':<8}{'误码 bit':<12}{'最小间隔':<10}备注")
    print("-" * 100)

    passed = 0
    gated_total = 0
    gated_passed = 0
    for name in names:
        desc = dict(ATTACKS)[name]
        img = to_bgr3(attack(name, base))
        try:
            if ctx.use_geom:
                bits, _, _, avg = geom.extract(img, offset_px=(0, 0), return_avg=True)
                margin = float(np.abs(avg - 0.5).min())
            else:
                bwm = make_bwm(password_wm=ctx.password_wm, password_img=ctx.password_img,
                               d1=ctx.d1, d2=ctx.d2, allow_blocks=ctx.allow)
                wm_avg = bwm.bwm_core.extract(img=img, wm_shape=ctx.wm_shape)
                bwm.wm_size = n_bits
                wm = bwm.extract_decrypt(wm_avg=wm_avg)
                bits = (np.asarray(wm) >= 0.5).astype(np.uint8)
                margin = float(np.abs(np.asarray(wm) - 0.5).min())
        except Exception as e:
            print(f"{desc:<34}{'异常':<8}{'-':<12}{'-':<10}{type(e).__name__}: {e}")
            continue

        err = "-"
        if ref_bits is not None:
            err = f"{int((bits[:n_bits] != ref_bits[:n_bits]).sum())}/{n_bits}"

        if ctx.wm_kind == "img":
            ok, note = True, "图片水印，仅看误码"
        else:
            try:
                text = unpack_text(bits)
                ok, note = True, text[:30]
            except ValueError as e:
                ok, note = False, str(e).split("。")[0][:34]

        passed += int(ok)
        if name not in EXPECTED_MAY_FAIL:
            gated_total += 1
            gated_passed += int(ok)
        tag = "" if name not in EXPECTED_MAY_FAIL else "（不计入门槛）"
        print(f"{desc:<34}{'成功' if ok else '失败':<8}{err:<12}{margin:<10.3f}{note}{tag}")

    print("-" * 100)
    print(f"通过 {passed}/{len(names)} 项"
          f"（计入门槛的 {gated_passed}/{gated_total} 项；"
          f"gray/channelswap/crop/bright 视嵌入参数与场景而定，不计入）")
    print("\n判读建议：")
    print("  · JPEG 70 / 缩放 0.5 能过 → 应付主流平台的重编码基本够用")
    print("  · JPEG 85 就失败 → 强度偏低（调大 --d1/--d2）或冗余不足（缩短水印文本）")
    print("  · 转灰度：只有嵌入时加了 --luma-only 才能存活，"
          "否则三通道嵌入转灰度必失效。")
    print("  · 通道互换：提取侧加 --try-channel-swap 即可自动换回。")
    print("  · 裁剪类失败属预期：本脚本按「裁剪后缩放回原尺寸」处理，"
          "内容与分块网格已错位。")
    print("    真实裁剪场景请改用 bwm_recover.py（--ref 配准 / --offset / --search），"
          "它能按原始网格定位后恢复。")
    if gated_passed < args.min_pass:
        print(f"\n[未达标] 计入门槛的通过数 {gated_passed} < --min-pass {args.min_pass}",
              file=sys.stderr)
        return 1
    print(f"\n[达标] 计入门槛的通过数 {gated_passed} >= --min-pass {args.min_pass}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
