#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_common.py —— blind-watermark 封装层（嵌入/提取脚本共用）

只做三件事：
1. 文本水印的打包/解包（自带 magic + 长度 + CRC32，失败可判定，而不是静默出错）
2. 容量计算与溢出预检
3. 统一的 WaterMark 实例构造（强度参数 d1/d2 在嵌入与提取两侧必须一致）

实测依据（blind-watermark 0.4.4 / blind_watermark/bwm_core.py）：
- 变换链路：BGR -> YUV -> Haar 小波 dwt2 -> LL 子带做 4x4 分块 -> 每块 DCT -> SVD
- 每个 4x4 块只嵌 1 bit，可嵌容量 = ((H+1)//2 // 4) * ((W+1)//2 // 4) ≈ H*W/64 bit
- WaterMark(block_shape=...) 形参被忽略，core 内硬编码 np.array([4, 4])
- d1/d2 既是嵌入强度，也是提取时的量化步长，因此提取必须复用同一组 d1/d2
"""
from __future__ import annotations

import hashlib
import json
import os
import zlib
from pathlib import Path

import cv2
import numpy as np
from blind_watermark.bwm_core import WaterMarkCore

FRAME_MAGIC = b"BWM1"
FRAME_HEADER_LEN = 6  # magic(4) + payload_len(2)
FRAME_CRC_LEN = 4


# ---------------------------------------------------------------- 水印打包
def pack_text(text: str) -> np.ndarray:
    """把文本打成 bit 数组（MSB-first）。

    不用库自带的 mode='str'，原因：其实现是
        bin(int(text.encode().hex(), 16))[2:]
    会丢掉前导 0，导致实际 bit 数与字节数不对齐，短文本极易解不出来。
    这里自己做定长帧：magic + 长度 + payload + CRC32，任何一环不对都能明确报错。
    """
    payload = text.encode("utf-8")
    if len(payload) > 0xFFFF:
        raise ValueError(f"水印文本过长：{len(payload)} 字节，上限 65535")
    body = FRAME_MAGIC + len(payload).to_bytes(2, "big") + payload
    body += zlib.crc32(body).to_bytes(FRAME_CRC_LEN, "big")
    return np.unpackbits(np.frombuffer(body, dtype=np.uint8))


def unpack_text(bits: np.ndarray) -> str:
    """把 bit 数组还原成文本。帧头或 CRC 不对时抛 ValueError。"""
    raw = np.packbits(bits.astype(np.uint8)).tobytes()
    if raw[:4] != FRAME_MAGIC:
        raise ValueError(
            f"帧头不匹配：期望 {FRAME_MAGIC!r}，实际 {raw[:4]!r}。"
            "通常是密码不一致、或图片已被压缩/裁剪到水印不可恢复。"
        )
    n = int.from_bytes(raw[4:6], "big")
    if n > len(raw) - FRAME_HEADER_LEN - FRAME_CRC_LEN:
        raise ValueError(f"长度字段异常：{n} 超出帧范围")
    payload = raw[FRAME_HEADER_LEN:FRAME_HEADER_LEN + n]
    crc_got = raw[FRAME_HEADER_LEN + n:FRAME_HEADER_LEN + n + FRAME_CRC_LEN]
    crc_want = zlib.crc32(raw[:FRAME_HEADER_LEN + n]).to_bytes(FRAME_CRC_LEN, "big")
    if crc_got != crc_want:
        raise ValueError(f"CRC 校验失败：期望 {crc_want.hex()}，实际 {crc_got.hex()}")
    return payload.decode("utf-8")


def bits_for_text(text: str) -> int:
    """文本水印占用的 bit 数（= 帧总字节数 * 8）。"""
    return (len(text.encode("utf-8")) + FRAME_HEADER_LEN + FRAME_CRC_LEN) * 8


# ---------------------------------------------------------------- 参数校验
def validate_strength(d1: int, d2: int) -> None:
    """校验量化步长。d1/d2 会直接参与取模与整除，非法值会静默产出垃圾水印。

    d1 必须为正整数；d2 允许为 0（表示只用 s[0] 一个奇异值嵌入）。
    """
    if not isinstance(d1, (int, np.integer)) or int(d1) <= 0:
        raise ValueError(f"d1 必须是正整数，当前 {d1!r}。d1 是 s[0] 的量化步长，"
                         f"为 0 或负数时嵌入/提取都会算出无意义结果。")
    if not isinstance(d2, (int, np.integer)) or int(d2) < 0:
        raise ValueError(f"d2 必须是非负整数（0 表示不启用 s[1]），当前 {d2!r}。")
    if int(d1) < 4:
        raise ValueError(f"d1={d1} 过小：量化步长小于 4 时，8bit 取整误差就足以翻转判决，"
                         f"水印必然无法提取。建议 d1 >= 20。")


# ---------------------------------------------------------------- 容量
def capacity_bits(height: int, width: int) -> int:
    """该尺寸图片可嵌入的 bit 上限（库内 assert 为严格小于，故再减 1 才安全）。"""
    ca_h = (height + 1) // 2
    ca_w = (width + 1) // 2
    return (ca_h // 4) * (ca_w // 4) - 1


def check_capacity(height: int, width: int, wm_bits: int) -> None:
    cap = capacity_bits(height, width)
    if wm_bits >= cap:
        raise ValueError(
            f"水印溢出：需要 {wm_bits} bit，{width}x{height} 图片上限约 {cap} bit。\n"
            f"可选办法：缩短水印文本（每减少 1 个 ASCII 字符省 8 bit）、"
            f"放大图片，或改用图片水印以外更短的标识。"
        )


# ---------------------------------------------------------------- 保护掩码
def block_grid(height: int, width: int) -> tuple[int, int]:
    """4x4 分块网格的行列数（与 core 的 ca_block_shape[:2] 一致）。"""
    return ((height + 1) // 2) // 4, ((width + 1) // 2) // 4


def build_block_mask(height: int, width: int, protect: np.ndarray | None) -> np.ndarray | None:
    """把像素级保护掩码（True=禁止改动）换算成分块级掩码（True=允许嵌入）。

    块 (bi, bj) 在原图上覆盖 rows [bi*8, bi*8+8) x cols [bj*8, bj*8+8)
    （Haar LL 子带是半分辨率，4x4 块对应原图 8x8 区域）。
    只要该 8x8 区域内有任一被保护像素，整块都跳过 —— 保证保护区内像素零改动。
    """
    if protect is None:
        return None
    gh, gw = block_grid(height, width)
    allow = np.ones(gh * gw, dtype=bool)
    ph, pw = protect.shape[:2]
    for bi in range(gh):
        for bj in range(gw):
            y0, x0 = bi * 8, bj * 8
            y1, x1 = min(y0 + 8, ph), min(x0 + 8, pw)
            if y1 > y0 and x1 > x0 and protect[y0:y1, x0:x1].any():
                allow[bi * gw + bj] = False
    return allow


def mask_stats(allow: np.ndarray | None, n_bits: int) -> dict:
    """统计每个水印 bit 剩余的载体块数，找出被掩码伤到的 bit。"""
    if allow is None:
        return {"protected_blocks": 0, "min_carriers": None, "weak_bits": 0, "dead_bits": 0}
    idx = np.arange(allow.size)
    carriers = np.array([(allow & (idx % n_bits == i)).sum() for i in range(n_bits)])
    total = np.array([(idx % n_bits == i).sum() for i in range(n_bits)])
    return {
        "protected_blocks": int((~allow).sum()),
        "min_carriers": int(carriers.min()),
        "median_carriers": int(np.median(carriers)),
        "full_carriers": int(total.max()),
        "weak_bits": int((carriers < total / 2).sum()),
        "dead_bits": int((carriers == 0).sum()),
    }


class MaskedCore(WaterMarkCore):
    """支持保护掩码的 core：被保护的 4x4 块完全不嵌入，提取时也不参与平均。

    原理上安全：嵌入时跳过这些块（像素零改动），提取时把它们从 wm_avg 的
    平均集合里剔除，因此不会引入噪声投票。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.protect = None  # bool 数组，长度 = block_num，True 表示该块允许嵌入

    def block_add_wm(self, arg):
        block, shuffler, i = arg
        if self.protect is not None and not self.protect[i]:
            return block  # 原样返回，像素不变
        return super().block_add_wm(arg)

    def extract_avg(self, wm_block_bit):
        if self.protect is None:
            return super().extract_avg(wm_block_bit)
        if self.protect.size != self.block_num:
            raise ValueError(
                f"分块网格不匹配：掩码按 {self.protect.size} 个分块生成，"
                f"当前图片实际 {self.block_num} 个分块。\n"
                f"说明图片尺寸已相对嵌入时发生变化。盲水印的分块位置与尺寸强绑定，"
                f"必须先把图片还原到嵌入时的尺寸再提取（见 sidecar 的 embed_size）。"
            )
        wm_avg = np.zeros(shape=self.wm_size)
        idx = np.arange(self.protect.size)
        for i in range(self.wm_size):
            sel = (idx % self.wm_size == i) & self.protect
            wm_avg[i] = wm_block_bit[:, sel].mean() if sel.any() else 0.5
        return wm_avg


# ---------------------------------------------------------------- 构造
def make_bwm(password_wm: int, password_img: int, d1: int = 36, d2: int = 20,
             mode: str = "common", processes: int | None = None,
             allow_blocks: np.ndarray | None = None):
    """构造 WaterMark 实例，并把强度参数注入 core。

    d1/d2 不是官方公开参数（WaterMark 构造函数不收），这里直接改 core 属性。
    两者必须与提取时一致，否则量化步长不同、必然解错。
    d2 传 0 表示只用 s[0] 一个奇异值嵌入（失真更小，鲁棒性下降）。

    allow_blocks 为分块级允许掩码（build_block_mask 的输出），传入即启用保护区域。
    """
    from blind_watermark import WaterMark

    validate_strength(d1, d2)
    bwm = WaterMark(password_wm=password_wm, password_img=password_img,
                    mode=mode, processes=processes)
    if allow_blocks is None:
        bwm.bwm_core.d1 = int(d1)
        bwm.bwm_core.d2 = int(d2)
        return bwm

    core = MaskedCore(password_img=password_img, mode=mode, processes=processes)
    core.d1 = int(d1)
    core.d2 = int(d2)
    core.protect = allow_blocks
    bwm.bwm_core = core
    return bwm


def load_protect_mask(path: str | Path, height: int, width: int) -> np.ndarray:
    """读入保护掩码图：黑色(<=128) 视为保护区，非黑为可嵌入区。返回 bool(保护)。"""
    m = cv2.imread(str(path), flags=cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"读不到掩码图：{path}")
    if m.shape[:2] != (height, width):
        raise ValueError(
            f"掩码图尺寸 {m.shape[1]}x{m.shape[0]} 与原图 {width}x{height} 不一致，"
            "请先用同一尺寸生成掩码。"
        )
    return m <= 128


# ---------------------------------------------------------------- 图像工具
def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), flags=cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"读不到图片：{path}")
    return img


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


def sha256_of_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- sidecar
# sidecar 里的路径一律存「相对 sidecar 文件所在目录」的相对路径，
# 这样整个目录打包/换盘/换机器后仍能解码。绝对路径会让解码强依赖原机器布局。
PATH_FIELDS = ("source", "output", "protect_mask")


def sidecar_path(image_path: str | Path) -> Path:
    p = Path(image_path)
    return p.with_name(p.name + ".bwm.json")


def write_sidecar(image_path: str | Path, meta: dict) -> Path:
    """写参数文件，并把路径字段归一化为相对 sidecar 的相对路径。"""
    p = sidecar_path(image_path)
    base_dir = p.parent.resolve()
    out = dict(meta)
    for k in PATH_FIELDS:
        v = out.get(k)
        if not v:
            continue
        try:
            out[k] = os.path.relpath(Path(v).resolve(), base_dir)
        except ValueError:  # 跨盘（Windows）无法相对化，保留原值
            out[k] = str(v)
    out["sidecar_schema"] = 2
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def resolve_sidecar_path(sidecar_file: str | Path, value: str | None) -> Path | None:
    """按 sidecar 所在目录解析相对路径；绝对路径原样返回。"""
    if not value:
        return None
    p = Path(value)
    if p.is_absolute():
        return p
    return (Path(sidecar_file).resolve().parent / p)


def read_sidecar(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"找不到参数文件：{p}")
    return json.loads(p.read_text(encoding="utf-8"))
