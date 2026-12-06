#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_selftest.py —— 对水印图做攻击测试，验证水印在各种处理后是否还能提取

这是决定「隐藏水印到底能不能用」的关键一步。嵌入成功 ≠ 提取成功。

用法：
    python bwm_selftest.py --in id_wm.png
    python bwm_selftest.py --in id_wm.png --text "原始水印文本"   # 额外给出误码率
    python bwm_selftest.py --in id_wm.png --only jpeg,resize

说明：
- 裁剪类攻击会改变图片尺寸，破坏 4x4 分块网格与水印位置的对应关系，
  属于「原理上不可恢复」；脚本会如实报告失败，这不是参数没调好。
- 提取前会把变形图缩放回原尺寸再解（模拟平台统一尺寸的场景）。
"""
from __future__ import annotations

import argparse
import sys

import cv2
import numpy as np

from bwm_common import (build_block_mask, load_image, load_protect_mask, make_bwm,
                        pack_text, read_sidecar, resolve_sidecar_path, sidecar_path,
                        unpack_text)
from bwm_geom import GeomEngine

ATTACKS = [
    ("none", "不做处理（无损基线）"),
    ("jpeg95", "JPEG 质量 95"),
    ("jpeg85", "JPEG 质量 85"),
    ("jpeg70", "JPEG 质量 70"),
    ("jpeg50", "JPEG 质量 50"),
    ("resize0.75", "缩放 0.75 后还原"),
    ("resize0.5", "缩放 0.5 后还原"),
    ("screenshot", "缩放 0.9 + JPEG 90（模拟截图）"),
    ("noise2", "高斯噪声 sigma=2"),
    ("noise5", "高斯噪声 sigma=5"),
    ("bright", "亮度 +12"),
    ("sharpen", "锐化"),
    ("crop5", "四周裁 5% 后还原"),
    ("crop10", "四周裁 10% 后还原"),
]


def attack(name: str, img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if name == "none":
        return out
    if name.startswith("jpeg"):
        q = int(name[4:])
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif name.startswith("resize"):
        s = float(name[6:])
        small = cv2.resize(out, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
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
    elif name.startswith("crop"):
        p = int(name[4:]) / 100.0
        dy, dx = int(h * p / 2), int(w * p / 2)
        cropped = out[dy:h - dy, dx:w - dx]
        out = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f"未知攻击：{name}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="盲水印鲁棒性自测")
    ap.add_argument("--in", dest="src", required=True, help="已嵌入水印的图片")
    ap.add_argument("--sidecar", help="参数文件，默认 <图片>.bwm.json")
    ap.add_argument("--text", help="原始水印文本，用于计算误码率")
    ap.add_argument("--only", help="只跑指定攻击，逗号分隔，如 jpeg,resize")
    args = ap.parse_args()

    side = args.sidecar or sidecar_path(args.src)
    meta = read_sidecar(side)
    wm_shape = meta["wm_shape"]
    n_bits = int(np.array(wm_shape).prod())
    wm_kind = meta.get("wm_kind", "text")

    ref_bits = pack_text(args.text) if args.text else None
    if ref_bits is not None and ref_bits.size != n_bits:
        print(f"[错误] --text 打包后 {ref_bits.size} bit 与 sidecar 的 {n_bits} bit 不一致",
              file=sys.stderr)
        return 2

    base = load_image(args.src)
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
    if base.shape[2] == 4:
        base = base[:, :, :3]

    allow_blocks = None
    if meta.get("protect_mask"):
        h0, w0 = base.shape[:2]
        mp = resolve_sidecar_path(side, meta["protect_mask"])
        allow_blocks = build_block_mask(h0, w0, load_protect_mask(mp, h0, w0))
        print(f"保护掩码 : {mp}，锁定 {int((~allow_blocks).sum())} 个分块")

    # sidecar 记录了 engine / luma_only 时必须照做，否则 luma-only 图会被误判为全失败
    luma_only = bool(meta.get("luma_only", False))
    use_geom = luma_only or meta.get("engine") == "geom"
    geom = None
    if use_geom:
        eh, ew = meta.get("embed_size") or [base.shape[0], base.shape[1]]
        geom = GeomEngine(embed_h=eh, embed_w=ew, password_wm=meta["password_wm"],
                          password_img=meta["password_img"], d1=meta["d1"], d2=meta["d2"],
                          wm_bits=n_bits, allow=allow_blocks, luma_only=luma_only)
    print(f"引擎     : {'geom' if use_geom else 'library'}"
          f"{'（仅 Y 通道）' if luma_only else ''}")

    names = [a[0] for a in ATTACKS]
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        names = [n for n in names if any(n.startswith(w) for w in want)]

    print(f"待测图片 : {args.src}  {base.shape[1]}x{base.shape[0]}")
    print(f"水印     : {n_bits} bit，类型 {wm_kind}，d1={meta['d1']} d2={meta['d2']}")
    print(f"参数文件 : {side}\n")
    print(f"{'攻击':<28}{'提取':<8}{'误码 bit':<12}{'最小间隔':<10}备注")
    print("-" * 92)

    passed = 0
    for name in names:
        desc = dict(ATTACKS)[name]
        img = attack(name, base)
        try:
            if use_geom:
                bits, _, _, avg = geom.extract(img, offset_px=(0, 0), return_avg=True)
                margin = float(np.abs(avg - 0.5).min())
            else:
                bwm = make_bwm(password_wm=meta["password_wm"], password_img=meta["password_img"],
                               d1=meta["d1"], d2=meta["d2"], allow_blocks=allow_blocks)
                wm_avg = bwm.bwm_core.extract(img=img, wm_shape=wm_shape)
                bwm.wm_size = n_bits
                wm = bwm.extract_decrypt(wm_avg=wm_avg)
                bits = (np.asarray(wm) >= 0.5).astype(np.uint8)
                margin = float(np.abs(np.asarray(wm) - 0.5).min())
        except Exception as e:
            print(f"{desc:<28}{'异常':<8}{'-':<12}{'-':<10}{type(e).__name__}: {e}")
            continue

        err = "-"
        if ref_bits is not None:
            err = f"{int((bits[:n_bits] != ref_bits[:n_bits]).sum())}/{n_bits}"

        if wm_kind == "img":
            ok, note = True, "图片水印，仅看误码"
        else:
            try:
                text = unpack_text(bits)
                ok, note = True, text[:30]
            except ValueError as e:
                ok, note = False, str(e).split("。")[0][:34]

        passed += int(ok)
        print(f"{desc:<28}{'成功' if ok else '失败':<8}{err:<12}{margin:<10.3f}{note}")

    print("-" * 92)
    print(f"通过 {passed}/{len(names)} 项")
    print("\n判读建议：")
    print("  · JPEG 70 / 缩放 0.5 能过 → 应付主流平台的重编码基本够用")
    print("  · JPEG 85 就失败 → 强度偏低（调大 --d1/--d2）或冗余不足（缩短水印文本）")
    print("  · 裁剪类失败属预期：本脚本按「裁剪后缩放回原尺寸」处理，"
          "内容与分块网格已错位。")
    print("    真实裁剪场景请改用 bwm_recover.py（--ref 配准 / --offset / --search），"
          "它能按原始网格定位后恢复。")
    print("  · 转灰度：只有嵌入时加了 --luma-only 才能存活，"
          "否则三通道嵌入转灰度必失效。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
