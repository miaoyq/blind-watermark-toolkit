#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bwm_geom.py —— 几何感知的水印引擎（支持局部提取 / 裁剪恢复 / 灰度存活）

为什么需要它：
blind-watermark 的 core 有一处对「裁剪后提取」致命的设计——
    idx_shuffle = random_strategy1(password_img, size=block_num, block_shape=16)
打乱表是按「当前图片的块数」生成的。图片一旦被裁剪，block_num 改变，
每一块拿到的打乱表就完全不同，提取必然失败（实测会 IndexError 或全错）。

本模块的做法：打乱表始终按「嵌入时的原始尺寸」生成并按原始块索引取用。
于是任意局部区域、任意裁剪，只要能定位到它在原图中的位置，就能提取。

同时提供两个原库没有的能力：
1. luma_only：只在 Y 通道嵌入。转灰度后 Y 被完整保留，水印存活
   （实测 3 通道嵌入转灰度即失效，237/496 误码）。
2. 掩码：被保护的 4x4 块完全不改像素，提取时也不参与投票。

与原库的等价性：同一张图、同一组参数，本引擎的全图提取结果与
blind_watermark.WaterMark 完全一致（已实测交叉验证）。
"""
from __future__ import annotations

import cv2
import numpy as np
from pywt import dwt2, idwt2


def make_shufflers(password_img: int, block_num: int) -> np.ndarray:
    """等价于 blind_watermark.bwm_core.random_strategy1。"""
    return np.random.RandomState(password_img).random(size=(block_num, 16)).argsort(axis=1)


def grid_shape(embed_h: int, embed_w: int) -> tuple[int, int]:
    """4x4 分块网格行列数（与 core 的 ca_block_shape[:2] 一致）。"""
    return ((embed_h + 1) // 2) // 4, ((embed_w + 1) // 2) // 4


def ll_blocks(img_bgr: np.ndarray, channel: int = 0) -> tuple[np.ndarray, int, int]:
    """复刻 core.read_img_arr：补偶数边 -> YUV -> Haar dwt2 -> LL 子带 4x4 分块。

    返回 (blocks[h,w,4,4] float32, h, w)。
    """
    f = img_bgr.astype(np.float32)
    yuv = cv2.cvtColor(f, cv2.COLOR_BGR2YUV)
    yuv = cv2.copyMakeBorder(yuv, 0, f.shape[0] % 2, 0, f.shape[1] % 2,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    ca, _ = dwt2(yuv[:, :, channel], "haar")
    ca = ca.astype(np.float32)
    h, w = ca.shape[0] // 4, ca.shape[1] // 4
    blocks = ca[:h * 4, :w * 4].reshape(h, 4, w, 4).transpose(0, 2, 1, 3)
    return blocks, h, w


def _dct_matrix_4() -> np.ndarray:
    """构造与 cv2.dct 完全等价的 4x4 一维变换矩阵 D，使二维 DCT = D @ X @ D.T。

    做法：对每个单位基向量做一维 cv2.dct，再转置。实测与 cv2.dct 逐元素偏差 2.4e-7
    （float32 精度量级），足以保证 SVD 量化判决一致。
    这样整批块可一次 einsum 算完，避免逐块调用 cv2.dct。
    """
    eye = np.eye(4, dtype=np.float32)
    cols = [cv2.dct(eye[i].reshape(4, 1)).ravel() for i in range(4)]
    return np.stack(cols).T.astype(np.float32)


DCT4 = _dct_matrix_4()


def batch_read_bits(blocks: np.ndarray, shufflers: np.ndarray,
                    d1: int, d2: int) -> np.ndarray:
    """向量化读取一批 4x4 块的比特。

    blocks:     (N,4,4) float32
    shufflers:  (N,16) 每块各自的系数打乱表（原始块索引对应的行）
    返回 (N,) float，每块一个 0~1 的软比特。
    """
    n = blocks.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    y = np.einsum("ij,njk,lk->nil", DCT4, blocks, DCT4).reshape(n, 16)
    y = y[np.arange(n)[:, None], shufflers].reshape(n, 4, 4)
    s = np.linalg.svd(y, compute_uv=False)
    wm = (s[:, 0] % d1 > d1 / 2).astype(np.float64)
    if d2:
        wm = (wm * 3 + (s[:, 1] % d2 > d2 / 2).astype(np.float64)) / 4
    return wm


class GeomEngine:
    """几何感知引擎。embed_size 是「嵌入时的原图尺寸」，是唯一必须已知的几何信息。"""

    def __init__(self, embed_h: int, embed_w: int, password_wm: int, password_img: int,
                 d1: int = 36, d2: int = 20, wm_bits: int = 0,
                 allow: np.ndarray | None = None, luma_only: bool = False):
        from bwm_common import validate_strength

        if password_wm is None or password_img is None:
            raise ValueError("缺少密码：password_wm / password_img 不能为空。"
                             "sidecar 里没有这两个字段时，请用命令行显式指定。")
        validate_strength(d1, d2)
        self.embed_h, self.embed_w = int(embed_h), int(embed_w)
        self.gh, self.gw = grid_shape(self.embed_h, self.embed_w)
        self.block_num = self.gh * self.gw
        self.shuf = make_shufflers(password_img, self.block_num)
        self.password_wm = int(password_wm)
        self.d1, self.d2 = int(d1), int(d2)
        self.wm_bits = int(wm_bits)
        self.allow = allow
        self.luma_only = bool(luma_only)
        self.channels = (0,) if luma_only else (0, 1, 2)

    # ------------------------------------------------------------ 打乱
    def shuffle_bits(self, bits: np.ndarray) -> np.ndarray:
        b = np.array(bits, dtype=bool).copy()
        np.random.RandomState(self.password_wm).shuffle(b)
        return b

    def unshuffle_avg(self, avg: np.ndarray) -> np.ndarray:
        idx = np.arange(self.wm_bits)
        np.random.RandomState(self.password_wm).shuffle(idx)
        avg[idx] = avg.copy()
        return avg

    # ------------------------------------------------------------ 嵌入
    def embed(self, img_bgr: np.ndarray, wm_bit: np.ndarray) -> np.ndarray:
        """返回嵌入后的 uint8 BGR 图。掩码外的块零改动。"""
        if img_bgr.shape[:2] != (self.embed_h, self.embed_w):
            raise ValueError(f"嵌入要求图片尺寸 {self.embed_w}x{self.embed_h}，"
                             f"实际 {img_bgr.shape[1]}x{img_bgr.shape[0]}")
        if wm_bit.size >= self.block_num:
            raise ValueError(f"水印溢出：{wm_bit.size} bit >= 容量 {self.block_num} bit")
        wb = self.shuffle_bits(wm_bit)
        f = img_bgr.astype(np.float32)
        yuv = cv2.cvtColor(f, cv2.COLOR_BGR2YUV)
        yuv = cv2.copyMakeBorder(yuv, 0, f.shape[0] % 2, 0, f.shape[1] % 2,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
        out = []
        for ch in range(3):
            ca, hvd = dwt2(yuv[:, :, ch], "haar")
            if ch in self.channels:
                ca = ca.astype(np.float32)
                h, w = ca.shape[0] // 4, ca.shape[1] // 4
                blocks = ca[:h * 4, :w * 4].reshape(h, 4, w, 4).transpose(0, 2, 1, 3)
                for bi in range(h):
                    for bj in range(w):
                        i = bi * w + bj
                        if self.allow is not None and not self.allow[i]:
                            continue
                        bit = wb[i % wb.size]
                        b = cv2.dct(np.ascontiguousarray(blocks[bi, bj]))
                        b = b.flatten()[self.shuf[i]].reshape(4, 4)
                        u, s, v = np.linalg.svd(b)
                        s[0] = (s[0] // self.d1 + 0.25 + 0.5 * bit) * self.d1
                        if self.d2:
                            s[1] = (s[1] // self.d2 + 0.25 + 0.5 * bit) * self.d2
                        fl = np.dot(u, np.dot(np.diag(s), v)).flatten()
                        fl[self.shuf[i]] = fl.copy()
                        blocks[bi, bj] = cv2.idct(fl.reshape(4, 4))
                ca[:h * 4, :w * 4] = blocks.transpose(0, 2, 1, 3).reshape(h * 4, w * 4)
            out.append(idwt2((ca, hvd), "haar"))
        res = cv2.cvtColor(np.stack(out, axis=2), cv2.COLOR_YUV2BGR)
        res = np.clip(np.rint(res[:img_bgr.shape[0], :img_bgr.shape[1]]), 0, 255)
        return res.astype(np.uint8)

    # ------------------------------------------------------------ 提取
    def read_block(self, block: np.ndarray, orig_index: int) -> float:
        b = cv2.dct(np.ascontiguousarray(block)).flatten()[self.shuf[orig_index]].reshape(4, 4)
        s = np.linalg.svd(b, compute_uv=False)
        wm = (s[0] % self.d1 > self.d1 / 2) * 1
        if self.d2:
            wm = (wm * 3 + ((s[1] % self.d2 > self.d2 / 2) * 1)) / 4
        return float(wm)

    def extract(self, img_bgr: np.ndarray, offset_px: tuple[int, int] = (0, 0),
                region: tuple[int, int, int, int] | None = None,
                return_avg: bool = False):
        """从 img_bgr 提取水印（向量化实现）。

        offset_px: 该图左上角对应原图的像素偏移（须为 8 的倍数，否则块相位不对齐）。
        region:    只用原图坐标 (x, y, w, h) 内的块；None 表示用整张图。
        return_avg: 额外返回解打乱后的软判决 avg（0~1），用于计算置信度间隔。
        返回 (bits, cnt, info) 或 (bits, cnt, info, avg)。
        """
        ox, oy = offset_px
        if ox % 8 or oy % 8:
            raise ValueError(f"偏移 ({ox},{oy}) 必须是 8 的倍数，否则 4x4 块相位无法对齐。"
                             f"非 8 倍数时需先按参考图配准（--ref）。")
        bi0, bj0 = oy // 8, ox // 8
        votes = np.zeros(self.wm_bits)
        cnt = np.zeros(self.wm_bits)
        used = 0
        for ch in self.channels:
            blocks, h, w = ll_blocks(img_bgr, ch)
            if h == 0 or w == 0:
                continue
            bi = np.arange(h)[:, None] + bi0
            bj = np.arange(w)[None, :] + bj0
            oi = (bi * self.gw + bj).ravel()
            keep = oi < self.block_num
            if self.allow is not None:
                keep &= self.allow[np.clip(oi, 0, self.block_num - 1)]
            if region is not None:
                rx, ry, rw, rh = region
                px = np.broadcast_to((np.arange(w)[None, :] + bj0) * 8, (h, w)).ravel()
                py = np.broadcast_to((np.arange(h)[:, None] + bi0) * 8, (h, w)).ravel()
                keep &= ((px >= rx) & (py >= ry) & (px + 8 <= rx + rw) & (py + 8 <= ry + rh))
            if not keep.any():
                continue
            idx = np.nonzero(keep)[0]
            oi_sel = oi[idx]
            flat = blocks.reshape(h * w, 4, 4)[idx]
            wm = batch_read_bits(flat, self.shuf[oi_sel], self.d1, self.d2)
            np.add.at(votes, oi_sel % self.wm_bits, wm)
            np.add.at(cnt, oi_sel % self.wm_bits, 1.0)
            used += idx.size
        avg = np.where(cnt > 0, votes / np.maximum(cnt, 1), 0.5)
        avg = self.unshuffle_avg(avg)
        bits = (avg >= 0.5).astype(np.uint8)
        info = {
            "blocks_used": used,
            "covered_bits": int((cnt > 0).sum()),
            "wm_bits": self.wm_bits,
            "min_carriers": int(cnt.min()) if cnt.size else 0,
            "median_carriers": int(np.median(cnt)) if cnt.size else 0,
        }
        if return_avg:
            return bits, cnt, info, avg
        return bits, cnt, info


# ---------------------------------------------------------------- 配准
def register_to_reference(suspect: np.ndarray, ref: np.ndarray,
                          max_features: int = 4000) -> list[tuple[str, np.ndarray, dict]]:
    """用 ORB + RANSAC 把 suspect 配准回 ref 的几何。

    返回若干候选 (模型名, 配准后图片, 信息)。之所以返回多个候选：
    实测单一模型（相似变换）在低纹理图片或压缩噪声下会估错，
    由调用方用 CRC 逐个验证，取第一个能解出水印的。
    候选包含：相似变换、完整仿射、单应矩阵。
    """
    g1 = cv2.cvtColor(suspect, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(max_features)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        raise ValueError("特征点不足，无法配准（图片过小、过于平坦或被严重处理）")
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(d1, d2), key=lambda m: m.distance)[:max_features]
    if len(matches) < 8:
        raise ValueError(f"可靠匹配点仅 {len(matches)} 个，不足以估计变换")
    src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    h, w = ref.shape[:2]
    out = []

    def warp(M, name, inliers):
        if M is None:
            return
        if M.shape == (3, 3):
            img = cv2.warpPerspective(suspect, M, (w, h), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            sx = float(np.hypot(M[0, 0], M[1, 0]) / max(abs(M[2, 2]), 1e-9))
            sy = float(np.hypot(M[0, 1], M[1, 1]) / max(abs(M[2, 2]), 1e-9))
            rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            trans = [float(M[0, 2]), float(M[1, 2])]
        else:
            img = cv2.warpAffine(suspect, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
            sx = float(np.hypot(M[0, 0], M[1, 0]))
            sy = float(np.hypot(M[0, 1], M[1, 1]))
            rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            trans = [float(M[0, 2]), float(M[1, 2])]
        info = {"model": name, "matches": len(matches),
                "inliers": int(inliers.sum()) if inliers is not None else 0,
                "scale_x": round(sx, 4), "scale_y": round(sy, 4),
                "anisotropic": bool(abs(sx - sy) > 0.01),
                "rotation_deg": round(rot, 3),
                "translation": [round(trans[0], 2), round(trans[1], 2)]}
        out.append((name, img, info))

    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    warp(M, "similarity", inl)
    M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    warp(M, "affine", inl)
    M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    warp(M, "homography", inl)
    if not out:
        raise ValueError("RANSAC 未能求出任何变换")
    return out
