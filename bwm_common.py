#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_common.py —— blind-watermark 封装层（嵌入/提取/恢复/自测共用）

职责：
1. 文本水印的打包/解包（自带 magic + 长度 + CRC32，失败可判定，而不是静默出错）
2. 容量计算与溢出预检
3. 统一的 WaterMark 实例构造（强度参数 d1/d2 在嵌入与提取两侧必须一致）
4. 统一的「上下文」加载：sidecar + 命令行覆盖 + 掩码 + 密钥，四个脚本共用一套逻辑
5. 密钥管理：只从环境变量/命令行取，sidecar 只存加盐指纹，绝不明文落盘

实测依据（blind-watermark 0.4.4 / blind_watermark/bwm_core.py）：
- 变换链路：BGR -> YUV -> Haar 小波 dwt2 -> LL 子带做 4x4 分块 -> 每块 DCT -> SVD
- 每个 4x4 块只嵌 1 bit，可嵌容量 = ((H+1)//2 // 4) * ((W+1)//2 // 4) ≈ H*W/64 bit
- WaterMark(block_shape=...) 形参被忽略，core 内硬编码 np.array([4, 4])
- d1/d2 既是嵌入强度，也是提取时的量化步长，因此提取必须复用同一组 d1/d2
- 库内 assert 为 wm_size < block_num，故容量上限 = 分块总数（可嵌 block_num-1 bit）
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from blind_watermark.bwm_core import WaterMarkCore

FRAME_MAGIC = b"BWM1"
FRAME_HEADER_LEN = 6  # magic(4) + payload_len(2)
FRAME_CRC_LEN = 4

SIDECAR_SCHEMA = 3
ENV_PASSWORD_WM = "BWM_PASSWORD_WM"
ENV_PASSWORD_IMG = "BWM_PASSWORD_IMG"
# numpy RandomState 的种子上限；blind-watermark 用它生成打乱表
PASSWORD_MAX = 2 ** 32 - 1
# 低于 9 位的整数密码空间太小，可被离线暴力枚举，嵌入时拒绝
PASSWORD_MIN = 10 ** 8


class BwmError(Exception):
    """可直接展示给用户的错误（各脚本捕获后打印并返回对应退出码）。"""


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
        raise BwmError(f"水印文本过长：{len(payload)} 字节，上限 65535")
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


# ---------------------------------------------------------------- 参数校验
def validate_strength(d1: int, d2: int) -> None:
    """校验量化步长。d1/d2 会直接参与取模与整除，非法值会静默产出垃圾水印。

    d1 必须为正整数；d2 允许为 0（表示只用 s[0] 一个奇异值嵌入）。
    """
    if not isinstance(d1, (int, np.integer)) or int(d1) <= 0:
        raise BwmError(f"d1 必须是正整数，当前 {d1!r}。d1 是 s[0] 的量化步长，"
                       f"为 0 或负数时嵌入/提取都会算出无意义结果。")
    if not isinstance(d2, (int, np.integer)) or int(d2) < 0:
        raise BwmError(f"d2 必须是非负整数（0 表示不启用 s[1]），当前 {d2!r}。")
    if int(d1) < 4:
        raise BwmError(f"d1={d1} 过小：量化步长小于 4 时，8bit 取整误差就足以翻转判决，"
                       f"水印必然无法提取。建议 d1 >= 20。")


def validate_password(value, name: str, *, strict: bool = False) -> int:
    """校验密码取值。strict=True（嵌入时）额外拒绝可被暴力枚举的弱密码。"""
    try:
        v = int(value)
    except (TypeError, ValueError):
        raise BwmError(f"{name} 必须是整数，当前 {value!r}") from None
    if not (0 <= v <= PASSWORD_MAX):
        raise BwmError(f"{name}={v} 超出合法范围 [0, {PASSWORD_MAX}]"
                       f"（blind-watermark 用它作 numpy RandomState 种子，上限 2**32-1）")
    if strict and v < PASSWORD_MIN:
        raise BwmError(
            f"{name}={v} 太弱：只有 {len(str(v))} 位，密钥空间过小、可被离线暴力枚举，"
            f"拿到水印图的人就能伪造或抹掉水印。\n"
            f"       请换成至少 9 位（>= {PASSWORD_MIN}）的随机整数，例如：\n"
            f"         python3 -c \"import secrets; print(secrets.randbelow(10**9 - 10**8) + 10**8)\"\n"
            f"       确实要用弱密码请加 --allow-weak-password（不建议）。")
    return v


def password_fingerprint(password: int, salt: str) -> str:
    """密码指纹：加盐 sha256 前 16 位十六进制。只用于「密钥是否一致」的快速判定。"""
    return hashlib.sha256(f"bwm-v1:{salt}:{int(password)}".encode()).hexdigest()[:16]


def new_password_salt() -> str:
    return secrets.token_hex(8)


def resolve_passwords(cli_wm=None, cli_img=None, meta: dict | None = None, *,
                      strict: bool = False) -> tuple[int, int, dict[str, str], list[str]]:
    """按 命令行 > 环境变量 > sidecar 明文（已废弃） 的顺序取密码，并校验指纹。

    返回 (password_wm, password_img, 来源说明, 需要提示用户的注意事项)。
    缺密码或指纹不匹配时抛 BwmError。
    """
    meta = meta or {}
    sources: dict[str, str] = {}
    notes: list[str] = []

    def pick(cli, env_name: str, meta_key: str, label: str):
        if cli is not None:
            sources[label] = "命令行"
            return validate_password(cli, f"--password-{label}", strict=strict)
        env = os.environ.get(env_name)
        if env not in (None, ""):
            sources[label] = f"环境变量 {env_name}"
            return validate_password(env, env_name, strict=strict)
        if meta.get(meta_key) is not None:
            sources[label] = "sidecar 明文（已废弃，schema 2 遗留）"
            return validate_password(meta[meta_key], f"sidecar.password_{label}", strict=False)
        return None

    pw_wm = pick(cli_wm, ENV_PASSWORD_WM, "password_wm", "wm")
    pw_img = pick(cli_img, ENV_PASSWORD_IMG, "password_img", "img")
    # 旧 sidecar 存了明文密码，但本次用了别的来源：必须明确提示，否则只会看到「帧头不匹配」
    for label, pw, meta_key in (("wm", pw_wm, "password_wm"), ("img", pw_img, "password_img")):
        legacy = meta.get(meta_key)
        if legacy is not None and pw is not None and int(legacy) != pw:
            notes.append(
                f"sidecar 里存有旧版明文 {meta_key}（schema 2 遗留），但本次用的是"
                f"{sources[label]}提供的密码，已忽略 sidecar 的值。"
                f"若两者不一致，提取必然失败。")
    missing = [n for n, v in (("password_wm", pw_wm), ("password_img", pw_img)) if v is None]
    if missing:
        raise BwmError(
            "缺少密码：" + " / ".join(missing) + "\n"
            f"       请设置环境变量 {ENV_PASSWORD_WM} 与 {ENV_PASSWORD_IMG}，"
            "或用 --password-wm / --password-img 显式指定。\n"
            f"       sidecar 自 schema {SIDECAR_SCHEMA} 起不再保存明文密码，密钥必须由你单独保管。")
    fp = meta.get("password_fingerprint") or {}
    salt = meta.get("password_salt") or ""
    for key, pw, label in (("wm", pw_wm, "password_wm"), ("img", pw_img, "password_img")):
        want = fp.get(key)
        if want:
            got = password_fingerprint(pw, salt)
            if got != want:
                raise BwmError(
                    f"{label} 与嵌入时不一致（sidecar 指纹 {want}，当前密钥指纹 {got}）。\n"
                    "       密钥不对时提取只会得到乱码，这里直接失败以免误判。")
    return int(pw_wm), int(pw_img), sources, notes


# ---------------------------------------------------------------- 容量
def block_grid(height: int, width: int) -> tuple[int, int]:
    """4x4 分块网格的行列数（与 core 的 ca_block_shape[:2] 一致）。"""
    return ((height + 1) // 2) // 4, ((width + 1) // 2) // 4


def capacity_bits(height: int, width: int) -> int:
    """可嵌入 bit 的上限。库内 assert 为 wm_size < block_num，故上限 = 分块总数。"""
    gh, gw = block_grid(height, width)
    return gh * gw


def check_capacity(height: int, width: int, wm_bits: int) -> None:
    cap = capacity_bits(height, width)
    if wm_bits >= cap:
        raise BwmError(
            f"水印溢出：需要 {wm_bits} bit，{width}x{height} 图片上限约 {cap} bit。\n"
            f"可选办法：缩短水印文本（每减少 1 个 ASCII 字符省 8 bit）、"
            f"放大图片，或改用图片水印以外更短的标识。")


# ---------------------------------------------------------------- 保护掩码
def build_block_mask(height: int, width: int, protect: np.ndarray | None) -> np.ndarray | None:
    """把像素级保护掩码（True=禁止改动）换算成分块级掩码（True=允许嵌入）。

    块 (bi, bj) 在原图上覆盖 rows [bi*8, bi*8+8) x cols [bj*8, bj*8+8)
    （Haar LL 子带是半分辨率，4x4 块对应原图 8x8 区域）。
    只要该 8x8 区域内有任一被保护像素，整块都跳过 —— 保证保护区内像素零改动。
    """
    if protect is None:
        return None
    gh, gw = block_grid(height, width)
    buf = np.zeros((gh * 8, gw * 8), dtype=bool)
    ph, pw = min(protect.shape[0], gh * 8), min(protect.shape[1], gw * 8)
    buf[:ph, :pw] = protect[:ph, :pw]
    blocks = buf.reshape(gh, 8, gw, 8).transpose(0, 2, 1, 3).reshape(gh * gw, 64)
    return ~blocks.any(axis=1)


def mask_stats(allow: np.ndarray | None, n_bits: int) -> dict:
    """统计每个水印 bit 剩余的载体块数，找出被掩码伤到的 bit。"""
    if allow is None:
        return {"protected_blocks": 0, "min_carriers": None, "weak_bits": 0, "dead_bits": 0}
    idx = np.arange(allow.size)
    slot = idx % n_bits
    carriers = np.bincount(slot[allow], minlength=n_bits)
    total = np.bincount(slot, minlength=n_bits)
    return {
        "protected_blocks": int((~allow).sum()),
        "min_carriers": int(carriers.min()),
        "median_carriers": int(np.median(carriers)),
        "full_carriers": int(total.max()),
        "weak_bits": int((carriers < total / 2).sum()),
        "dead_bits": int((carriers == 0).sum()),
    }


def load_protect_mask(path: str | Path, height: int, width: int) -> np.ndarray:
    """读入保护掩码图：黑色(<=128) 视为保护区，非黑为可嵌入区。返回 bool(保护)。"""
    m = cv2.imread(str(path), flags=cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise BwmError(f"读不到掩码图：{path}")
    if m.shape[:2] != (height, width):
        raise BwmError(
            f"掩码图尺寸 {m.shape[1]}x{m.shape[0]} 与原图 {width}x{height} 不一致，"
            "请先用同一尺寸生成掩码。")
    return m <= 128


def load_allow_blocks(sidecar_file: str | Path | None, meta: dict, height: int, width: int,
                      override: str | None = None) -> tuple[np.ndarray | None, str | None, bool]:
    """按 sidecar（或显式覆盖路径）加载保护掩码并换算成分块掩码。

    返回 (allow, 掩码路径, 是否跳过了 sha256 校验)。
    掩码缺失/被改动时抛 BwmError —— 绝不静默降级成「全部块可嵌」。
    """
    path = override or resolve_sidecar_path(sidecar_file, meta.get("protect_mask"))
    if not path:
        return None, None, False
    if not Path(path).exists():
        raise BwmError(
            f"找不到保护掩码：{path}\n"
            f"       sidecar 里记录的是相对路径，请确认掩码图与参数文件在同一目录，"
            f"或用 --protect-mask 显式指定。\n"
            f"       掩码缺失会让被保护的块参与投票，提取结果不可信。")
    skipped_check = bool(override) and bool(meta.get("protect_mask_sha256"))
    expect = meta.get("protect_mask_sha256")
    if expect and not override:
        got = sha256_of_file(path)
        if got != expect:
            raise BwmError(
                f"掩码图与嵌入时不一致：{path}\n"
                f"       期望 {expect}\n       实际 {got}\n"
                f"       掩码不同会导致被保护的块参与平均，提取结果必然出错。")
    allow = build_block_mask(height, width, load_protect_mask(path, height, width))
    return allow, str(path), skipped_check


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
            raise BwmError(
                f"分块网格不匹配：掩码按 {self.protect.size} 个分块生成，"
                f"当前图片实际 {self.block_num} 个分块。\n"
                f"说明图片尺寸已相对嵌入时发生变化。盲水印的分块位置与尺寸强绑定，"
                f"必须先把图片还原到嵌入时的尺寸再提取（见 sidecar 的 embed_size）。")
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


# ---------------------------------------------------------------- 图像工具
def load_image(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), flags=cv2.IMREAD_UNCHANGED)
    if img is None:
        raise BwmError(f"读不到图片：{path}")
    return img


def to_bgr3(img: np.ndarray) -> np.ndarray:
    """统一成 3 通道 BGR（灰度补通道、丢弃 alpha），库与几何引擎都要求 3 通道。"""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return np.ascontiguousarray(img[:, :, :3])
    return img


def imwrite_checked(path: str | Path, img: np.ndarray, params: list | None = None) -> None:
    """写图并校验返回值。cv2.imwrite 失败时只返回 False，不抛异常。"""
    if not cv2.imwrite(str(path), img, params if params is not None else []):
        raise BwmError(f"写不出文件：{path}（目录不存在、权限不足，或扩展名不被 OpenCV 支持）")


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
# 密钥字段绝不允许写进 sidecar（会被随水印图一起分发，等于密钥随密文走）
SECRET_FIELDS = ("password_wm", "password_img")


def sidecar_path(image_path: str | Path) -> Path:
    p = Path(image_path)
    return p.with_name(p.name + ".bwm.json")


def write_sidecar(image_path: str | Path, meta: dict) -> Path:
    """写参数文件：路径字段归一化为相对路径，密钥字段一律剔除。"""
    p = sidecar_path(image_path)
    base_dir = p.parent.resolve()
    out = dict(meta)
    for k in SECRET_FIELDS:
        out.pop(k, None)
    for k in PATH_FIELDS:
        v = out.get(k)
        if not v:
            continue
        try:
            out[k] = os.path.relpath(Path(v).resolve(), base_dir)
        except ValueError:  # 跨盘（Windows）无法相对化，保留原值
            out[k] = str(v)
    out["sidecar_schema"] = SIDECAR_SCHEMA
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def resolve_sidecar_path(sidecar_file: str | Path | None, value: str | None) -> Path | None:
    """按 sidecar 所在目录解析相对路径；绝对路径原样返回。"""
    if not value:
        return None
    p = Path(value)
    if p.is_absolute():
        return p
    if sidecar_file is None:
        return None
    return (Path(sidecar_file).resolve().parent / p)


def read_sidecar(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise BwmError(f"找不到参数文件：{p}")
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise BwmError(f"参数文件不是合法 JSON：{p}（{e}）") from None
    if not isinstance(meta, dict):
        raise BwmError(f"参数文件格式错误（应为 JSON 对象）：{p}")
    return meta


def read_sidecar_or_none(path: str | Path) -> dict | None:
    """读 sidecar；不存在或损坏时返回 None（由调用方决定是否退回命令行参数）。"""
    try:
        return read_sidecar(path)
    except BwmError:
        return None


# ---------------------------------------------------------------- 统一上下文
@dataclass
class Context:
    """一次提取/恢复/自测所需的全部参数，四个脚本共用。"""
    sidecar_file: str | None
    meta: dict
    wm_kind: str
    wm_shape: int | tuple[int, int]
    n_bits: int
    embed_size: tuple[int, int]
    d1: int
    d2: int
    luma_only: bool
    engine: str                      # "library" | "geom"
    password_wm: int
    password_img: int
    password_sources: dict[str, str] = field(default_factory=dict)
    password_notes: list[str] = field(default_factory=list)
    allow: np.ndarray | None = None
    mask_path: str | None = None
    mask_check_skipped: bool = False

    @property
    def use_geom(self) -> bool:
        return self.engine == "geom"


def load_context(sidecar_file: str | Path | None = None, *, image_size: tuple[int, int] | None = None,
                 meta: dict | None = None,
                 password_wm=None, password_img=None,
                 d1=None, d2=None, luma_only=None, engine=None,
                 wm_shape=None, wm_kind=None,
                 mask_override: str | None = None,
                 require_embed_size: bool = False,
                 strict_passwords: bool = False) -> Context:
    """合并 sidecar 与命令行覆盖项，返回统一上下文。

    优先级：命令行 > sidecar > 默认值。任一必需项缺失时抛 BwmError。
    image_size  用于 sidecar 没有 embed_size 时兜底（(h, w)）。
    """
    if meta is None:
        meta = read_sidecar_or_none(sidecar_file) if sidecar_file else None
    meta = meta or {}

    embed_size = meta.get("embed_size")
    if embed_size:
        embed_size = (int(embed_size[0]), int(embed_size[1]))
    elif require_embed_size:
        raise BwmError(
            "sidecar 缺少 embed_size，无法建立原始分块网格。\n"
            "       请用新版 bwm_embed.py 重新嵌入，或手工指定 --sidecar。")
    elif image_size is not None:
        embed_size = (int(image_size[0]), int(image_size[1]))
    else:
        raise BwmError("缺少 embed_size，且未提供图片尺寸作为兜底。")

    if wm_shape is None:
        wm_shape = meta.get("wm_shape")
    if wm_shape is None:
        raise BwmError("缺少水印长度：--wm-shape 或 --wm-shape-2d")
    if isinstance(wm_shape, str):
        hh, ww = wm_shape.lower().split("x")
        wm_shape = (int(hh), int(ww))
    n_bits = int(np.array(wm_shape).prod())

    kind = wm_kind or meta.get("wm_kind") or "text"
    d1 = d1 if d1 is not None else meta.get("d1", 36)
    d2 = d2 if d2 is not None else meta.get("d2", 20)
    validate_strength(d1, d2)

    lo = bool(meta.get("luma_only", False)) if luma_only is None else bool(luma_only)
    if engine is None:
        engine = "geom" if (lo or meta.get("engine") == "geom") else "library"
    if lo and engine != "geom":
        raise BwmError("--luma-only 只有几何感知引擎支持，不能与 --engine library 同用。")

    pw_wm, pw_img, sources, notes = resolve_passwords(password_wm, password_img, meta,
                                                      strict=strict_passwords)
    allow, mask_path, skipped = load_allow_blocks(sidecar_file, meta,
                                                  embed_size[0], embed_size[1],
                                                  override=mask_override)
    return Context(sidecar_file=str(sidecar_file) if sidecar_file else None, meta=meta,
                   wm_kind=kind, wm_shape=wm_shape, n_bits=n_bits, embed_size=embed_size,
                   d1=int(d1), d2=int(d2), luma_only=lo, engine=engine,
                   password_wm=pw_wm, password_img=pw_img, password_sources=sources,
                   password_notes=notes, allow=allow, mask_path=mask_path,
                   mask_check_skipped=skipped)
