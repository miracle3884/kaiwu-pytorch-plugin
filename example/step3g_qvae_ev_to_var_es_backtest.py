# -*- coding: utf-8 -*-
"""
step3g_qvae_ev_to_var_es_backtest.py

Step3-Module G: QVAE(RBM+SA/CIM 先验) 生成连续标准化残差 z 场景 → 时变反标准化收益 →
               组合损失 → VaR/ES（滚动预测+回测 + 检验 + 图表）
========================================================================================
【严格对应你要求】
- 保留 Quantum 部分：RBM prior + SA/CIM 采样（通过 bm.sample(sampler)）
- 仅替换 QVAE 中的 VAE 架构（已在训练脚本里完成）；本脚本负责：
  1) 读取训练好的 QVAE-EV 模型（qvae_ev_model.pth + qvae_ev_meta.json）
  2) 用 RBM prior + SA/CIM 生成 z 场景（连续标准化残差）
  3) 可选：用 EVT+经验分布对每个资产边际左尾做校准（强烈建议保持 True）
  4) 按 Step1 的 cond_mean/cond_vol 做逐日收益场景、组合损失、VaR/ES
  5) 输出 CSV、summary.txt，并生成多张回测图表

依赖：
- numpy, pandas, torch, matplotlib
- kaiwu（用于 SA/CIM）
- scipy（可选：卡方 pvalue；没有也能跑，只是 pvalue=NaN）
"""

import os
import json
import math
import time
import inspect
import warnings
from typing import Optional, Dict, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import kaiwu as kw
from kaiwu.classical import SimulatedAnnealingOptimizer
from kaiwu.torch_plugin import RestrictedBoltzmannMachine
from kaiwu.torch_plugin.qvae_dist_util import MixtureGeneric


# =========================================================
# 0) 路径配置（保持你 step2c 的目录风格）
# =========================================================
SAVE_DIR = r"C:\Users\73692\Desktop\联合风险测度\Result_copula9"
COPULA_MARGINAL_DIR = os.path.join(SAVE_DIR, "copula_marginals")
STEP2_A_DIR = os.path.join(SAVE_DIR, "step2_pit_discrete")

# 训练好的 QVAE-EV 模型目录（对应我之前给你的训练脚本 OUT_DIR）
QVAE_DIR = os.path.join(SAVE_DIR, "step3f_qvae_encodedvar")
QVAE_META_PATH = os.path.join(QVAE_DIR, "qvae_ev_meta.json")
QVAE_MODEL_PATH = os.path.join(QVAE_DIR, "qvae_ev_model.pth")

# 输出目录（回测输出单独放）
OUT_DIR = os.path.join(SAVE_DIR, "step3_var_es_qvae_ev")
os.makedirs(OUT_DIR, exist_ok=True)


# =========================================================
# 1) 可控参数（与你 step2c 相同的控制点）
# =========================================================
N_SCENARIOS = 20000
SEED = 42

# 采样器：'SA' or 'CIM'
SAMPLER_KIND = "SA"
SA_ALPHA = 0.95
CIM_MACHINE_NAME = None

# VaR/ES 置信水平
ALPHAS = [0.99, 0.975, 0.95]

# PIT 的 clip（用于读 PIT_train/test 与可选的 u 计算）
CLIP_EPS = 1e-6

# 是否做 EVT 左尾边际校准（强烈建议 True）
USE_EVT_MARGINAL_CALIBRATION = True

# 画图控制
PLOT_SHOW_TOPK_ALPHA = None     # None=全画；或 2=只画最高的2个alpha
PLOT_LOSS_DIST_DATE = None      # None=默认取测试期中位日；或 "YYYY-MM-DD"


# =========================================================
# 2) 权重接口（保持接口不变）
# =========================================================
def get_portfolio_weights(date: pd.Timestamp, assets: list) -> np.ndarray:
    d = len(assets)
    w = np.ones(d, dtype=float) / float(d)
    return w


# =========================================================
# 3) I/O 工具（沿用你 step2c 的习惯）
# =========================================================
def _find_first_existing(paths: List[str]) -> str:
    for p in paths:
        if p is not None and os.path.exists(p):
            return p
    raise FileNotFoundError("未找到候选文件：\n" + "\n".join([str(x) for x in paths]))


def load_matrix_with_date_index(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns:
        first = df.columns[0]
        if first.lower() in ("date", "datetime", "trade_date"):
            df.rename(columns={first: "date"}, inplace=True)
        else:
            raise ValueError(f"未在 {path} 中找到 date 列。")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df


def load_text_list(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        return [x.strip() for x in f.readlines() if x.strip()]


def clip01(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return np.clip(x, eps, 1.0 - eps)


# =========================================================
# 4) Kaiwu License 初始化（可选）
# =========================================================
def init_kaiwu_license(user_id: str = "", sdk_code: str = "") -> None:
    try:
        if user_id and sdk_code:
            try:
                kw.license.init(user_id=user_id, sdk_code=sdk_code)
                print("[KAIWU] license.init(user_id, sdk_code) 完成")
            except Exception as e:
                print(f"[KAIWU][WARN] license.init 调用失败：{e}")
        else:
            if hasattr(kw.license, "ensure_license"):
                try:
                    kw.license.ensure_license()
                    print("[KAIWU] ensure_license() 已触发（若无 license 将提示输入）")
                except Exception:
                    pass
    except Exception:
        return


def build_sampler(kind: str):
    kind = kind.upper().strip()
    if kind == "SA":
        return SimulatedAnnealingOptimizer(alpha=SA_ALPHA)
    if kind == "CIM":
        from kaiwu.cim import CIMOptimizer
        try:
            sig = inspect.signature(CIMOptimizer)
            if "machine_name" in sig.parameters and CIM_MACHINE_NAME:
                return CIMOptimizer(machine_name=CIM_MACHINE_NAME)
            return CIMOptimizer()
        except Exception:
            return CIMOptimizer()
    raise ValueError("SAMPLER_KIND 必须是 'SA' 或 'CIM'.")


# =========================================================
# 5) Encoded-VaR 风格 VAE（用于加载与解码；训练时已完成）
#    注意：这里不重新训练，只用于 decode_from_prior（RBM prior + decoder）
# =========================================================
class MLPBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.act = nn.LeakyReLU(0.1)
        self.dp = nn.Dropout(dropout) if float(dropout) > 0 else nn.Identity()

    def forward(self, x):
        return self.dp(self.act(self.ln(self.fc(x))))


class EncodedVAREncoder(nn.Module):
    def __init__(self, input_dim: int, hidden: List[int], latent_dim: int, dropout: float = 0.0):
        super().__init__()
        dims = [input_dim] + list(hidden)
        self.body = nn.Sequential(*[
            MLPBlock(dims[i], dims[i + 1], dropout=dropout) for i in range(len(dims) - 1)
        ])
        self.out = nn.Linear(dims[-1], latent_dim)

    def forward(self, x):
        return self.out(self.body(x))


class EncodedVARDecoder(nn.Module):
    def __init__(self, latent_dim: int, hidden: List[int], output_dim: int, dropout: float = 0.0):
        super().__init__()
        dims = [latent_dim] + list(hidden)
        self.body = nn.Sequential(*[
            MLPBlock(dims[i], dims[i + 1], dropout=dropout) for i in range(len(dims) - 1)
        ])
        self.out = nn.Linear(dims[-1], output_dim)

    def forward(self, zeta):
        return self.out(self.body(zeta))


class QVAEContinuous(nn.Module):
    """
    只保留用于推断/采样的最小结构：
    - RBM prior：bm.sample(sampler)
    - decoder：从 zeta 解码到 recon_norm，再反标准化到 z
    注意：encoder / posterior / quantum KL 只在训练用；回测阶段不需要计算 KL。
    """
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        bm: RestrictedBoltzmannMachine,
        sampler,
        dist_beta: float,
        mu_train: np.ndarray,
        sigma_train: np.ndarray,
        num_vis: int,
    ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.bm = bm
        self.sampler = sampler
        self.dist_beta = float(dist_beta)
        self.is_training = False
        self.num_var1 = int(num_vis)

        mu_train = np.asarray(mu_train, dtype=np.float32)
        sigma_train = np.asarray(sigma_train, dtype=np.float32)
        sigma_train = np.maximum(sigma_train, 1e-6).astype(np.float32)

        self.register_buffer("mu_train", torch.from_numpy(mu_train))
        self.register_buffer("sigma_train", torch.from_numpy(sigma_train))

    def _ensure_device_alignment(self) -> torch.device:
        target = self.mu_train.device
        if getattr(self.bm, "device", None) != target:
            self.bm.to(target)
        return target

    @torch.no_grad()
    def decode_from_prior(self, n_samples: int) -> np.ndarray:
        self.eval()
        self.is_training = False
        target_device = self._ensure_device_alignment()

        zeta_list = []
        for _ in range(int(n_samples)):
            s = self.bm.sample(self.sampler)
            if not isinstance(s, torch.Tensor):
                s = torch.tensor(s, dtype=torch.float32)

            s = s.to(target_device)
            if s.ndim == 1:
                s = s.unsqueeze(0)

            # 若为 spin{-1,+1}，转为 bit{0,1}
            if torch.min(s) < -0.1:
                zeta = (1.0 - s) / 2.0
            else:
                zeta = s

            zeta_list.append(zeta)

        zeta = torch.cat(zeta_list, dim=0)   # (n, num_nodes)
        recon_norm = self.decoder(zeta)      # (n, n_assets)
        z_hat = recon_norm * self.sigma_train + self.mu_train
        return z_hat.detach().cpu().numpy().astype(np.float32)


# =========================================================
# 6) EVT 边际校准（和我之前给你的 QVAE 版本一致）
# =========================================================
def load_evt_params(path: str, assets: List[str]) -> Dict[str, Dict[str, float]]:
    df = pd.read_csv(path)

    col_asset = None
    for c in ["asset", "ticker", "symbol", "name"]:
        if c in df.columns:
            col_asset = c
            break
    if col_asset is None:
        raise ValueError("EVT 参数表缺少资产列（asset/ticker/symbol/name）")

    def pick(cols):
        for c in cols:
            if c in df.columns:
                return c
        return None

    col_lambda = pick(["lambda_tail", "lambda", "tail_prob", "p_tail"])
    col_u_thr = pick(["u_thr", "u_threshold", "u", "thr", "threshold_u"])
    col_shape = pick(["shape", "xi", "k", "c"])
    col_scale = pick(["scale", "beta", "sigma_gpd", "s"])

    if col_lambda is None or col_u_thr is None or col_shape is None or col_scale is None:
        raise ValueError(f"EVT 参数列不全：需要 lambda_tail/u_thr/shape/scale。当前列={list(df.columns)}")

    mp = {}
    df = df.set_index(col_asset)
    for a in assets:
        if a not in df.index:
            raise ValueError(f"EVT 参数表缺少资产 {a}")
        mp[a] = {
            "lambda_tail": float(df.loc[a, col_lambda]),
            "u_thr": float(df.loc[a, col_u_thr]),
            "shape": float(df.loc[a, col_shape]),
            "scale": float(df.loc[a, col_scale]),
        }
    return mp


def empirical_cdf_from_sorted(x: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    n = sorted_vals.size
    ranks = np.searchsorted(sorted_vals, x, side="right")
    u = ranks / (n + 1.0)
    u = np.clip(u, CLIP_EPS, 1.0 - CLIP_EPS)
    return u


def empirical_ppf_from_sorted(u: np.ndarray, sorted_vals: np.ndarray) -> np.ndarray:
    n = sorted_vals.size
    grid = (np.arange(n, dtype=np.float64) + 1.0) / (n + 1.0)
    return np.interp(u, grid, sorted_vals)


def evt_left_tail_ppf(u: np.ndarray, lam: float, u_thr: float, shape: float, scale: float) -> np.ndarray:
    """
    对 Z 的左尾：对 Y=-Z 的右尾用 GPD 建模（与 step2c 一致的思想）
    """
    p = np.clip(u / max(lam, 1e-12), 1e-10, 1.0 - 1e-10)
    xi = float(shape)
    beta = float(scale)
    if abs(xi) > 1e-10:
        y = u_thr + (beta / xi) * (np.power(p, -xi) - 1.0)
    else:
        y = u_thr + beta * np.log(1.0 / p)
    z = -y
    return z.astype(np.float32)


def calibrate_marginals_evt(
    z_tilde: np.ndarray,
    z_train_sorted: Dict[str, np.ndarray],
    evt_params: Dict[str, Dict[str, float]],
    assets: List[str],
) -> np.ndarray:
    z_out = np.empty_like(z_tilde, dtype=np.float32)
    for j, a in enumerate(assets):
        srt = z_train_sorted[a]
        u = empirical_cdf_from_sorted(z_tilde[:, j], srt)

        lam = float(evt_params[a]["lambda_tail"])
        u_thr = float(evt_params[a]["u_thr"])
        shape = float(evt_params[a]["shape"])
        scale = float(evt_params[a]["scale"])

        z = np.empty_like(u, dtype=np.float32)
        mask = (u <= lam)
        if np.any(mask):
            z[mask] = evt_left_tail_ppf(u[mask], lam=lam, u_thr=u_thr, shape=shape, scale=scale)
        if np.any(~mask):
            z[~mask] = empirical_ppf_from_sorted(u[~mask], srt).astype(np.float32)

        z_out[:, j] = z
    return z_out


# =========================================================
# 7) VaR/ES + 回测检验（沿用你 step2c 的实现）
# =========================================================
def quantile_np(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    try:
        return float(np.quantile(x, q, method="linear"))
    except TypeError:
        return float(np.quantile(x, q, interpolation="linear"))


def compute_var_es(losses: np.ndarray, alpha: float) -> Tuple[float, float]:
    var = quantile_np(losses, alpha)
    tail = losses[losses >= var]
    es = float(np.mean(tail)) if tail.size > 0 else float(var)
    return var, es


def kupiec_test(exceed: np.ndarray, p: float) -> Tuple[float, float]:
    exceed = exceed.astype(int)
    n = exceed.size
    x = int(exceed.sum())
    if x == 0 or x == n:
        x_eff = min(max(x, 1), n - 1)
    else:
        x_eff = x

    phat = x_eff / n
    ll0 = (n - x_eff) * np.log(1 - p) + x_eff * np.log(p)
    ll1 = (n - x_eff) * np.log(1 - phat) + x_eff * np.log(phat)
    LR = -2.0 * (ll0 - ll1)

    pval = np.nan
    try:
        from scipy.stats import chi2
        pval = float(chi2.sf(LR, df=1))
    except Exception:
        pass
    return float(LR), pval


def christoffersen_independence_test(exceed: np.ndarray) -> Tuple[float, float]:
    exceed = exceed.astype(int)
    if exceed.size < 2:
        return np.nan, np.nan

    x0 = exceed[:-1]
    x1 = exceed[1:]
    n00 = int(np.sum((x0 == 0) & (x1 == 0)))
    n01 = int(np.sum((x0 == 0) & (x1 == 1)))
    n10 = int(np.sum((x0 == 1) & (x1 == 0)))
    n11 = int(np.sum((x0 == 1) & (x1 == 1)))

    p01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    p01 = np.clip(p01, 1e-12, 1 - 1e-12)
    p11 = np.clip(p11, 1e-12, 1 - 1e-12)

    ll1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)

    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    ll0 = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)

    LR = -2.0 * (ll0 - ll1)

    pval = np.nan
    try:
        from scipy.stats import chi2
        pval = float(chi2.sf(LR, df=1))
    except Exception:
        pass
    return float(LR), pval


def write_backtest_summary(path: str, summary_lines: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for line in summary_lines:
            f.write(line + "\n")


# =========================================================
# 8) 图表生成
# =========================================================
def _format_date_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    for label in ax.get_xticklabels():
        label.set_rotation(0)
        label.set_ha("center")


def plot_var_backtest(fcst: pd.DataFrame, alphas: List[float], out_path: str, title: str):
    df = fcst.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    alphas_use = alphas
    if PLOT_SHOW_TOPK_ALPHA is not None:
        alphas_use = sorted(alphas, reverse=True)[:int(PLOT_SHOW_TOPK_ALPHA)]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["date"], df["realized_loss"], label="Realized Loss", linewidth=1.2)

    for a in alphas_use:
        col = f"VaR_{a:.3f}"
        if col in df.columns:
            ax.plot(df["date"], df[col], linestyle="--", linewidth=1.2, label=f"VaR {int(a*100)}%")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Loss")
    _format_date_axis(ax)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_exceedance_hits(fcst: pd.DataFrame, alpha: float, out_path: str, title: str):
    df = fcst.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    xcol = f"exceed_{alpha:.3f}"
    vcol = f"VaR_{alpha:.3f}"
    if xcol not in df.columns or vcol not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(df["date"], df["realized_loss"], label="Realized Loss", linewidth=1.0)
    ax.plot(df["date"], df[vcol], linestyle="--", linewidth=1.2, label=f"VaR {int(alpha*100)}%")

    hits = df[df[xcol] == 1]
    if len(hits) > 0:
        ax.scatter(hits["date"], hits["realized_loss"], marker="x", s=35, label="Exceedance")

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Loss")
    _format_date_axis(ax)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_exceedance_intervals(fcst: pd.DataFrame, alpha: float, out_path: str, title: str):
    df = fcst.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    xcol = f"exceed_{alpha:.3f}"
    if xcol not in df.columns:
        return

    idx = np.where(df[xcol].values.astype(int) == 1)[0]
    if idx.size < 2:
        return

    gaps = np.diff(idx).astype(int)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(gaps, bins=min(30, max(5, int(np.sqrt(len(gaps))))), edgecolor="black", linewidth=0.6)
    ax.set_title(title)
    ax.set_xlabel("Days between exceedances")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_loss_distribution_on_date(loss_scen: np.ndarray, alpha_list: List[float], out_path: str, title: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(loss_scen, bins=80, edgecolor="black", linewidth=0.4, alpha=0.85)

    for a in sorted(alpha_list):
        var, es = compute_var_es(loss_scen, a)
        ax.axvline(var, linestyle="--", linewidth=1.1, label=f"VaR {int(a*100)}%")
        ax.axvline(es, linestyle="-", linewidth=1.0, label=f"ES {int(a*100)}%")

    ax.set_title(title)
    ax.set_xlabel("Scenario Loss")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# =========================================================
# 9) 主流程（结构与 step2c 对齐）
# =========================================================
def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # -----------------------------
    # Step2-A：读取资产顺序（保持一致）
    # -----------------------------
    assets_path = os.path.join(STEP2_A_DIR, "assets_final.txt")
    assets = load_text_list(assets_path)
    d = len(assets)
    print("[INFO] assets d =", d)
    print("[INFO] N_SCENARIOS =", N_SCENARIOS)
    print("[INFO] SAMPLER_KIND =", SAMPLER_KIND)
    print("[INFO] USE_EVT_MARGINAL_CALIBRATION =", USE_EVT_MARGINAL_CALIBRATION)

    # -----------------------------
    # Step1：读取 test 日期集合 + cond_mean/cond_vol + std_resid + ret + EVT
    # -----------------------------
    PIT_TRAIN_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "PIT_train_all_assets.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "PIT_train.csv"),
    ])
    PIT_TEST_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "PIT_test_all_assets.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "PIT_test.csv"),
    ])
    COND_MEAN_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "cond_mean_all_assets.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "cond_mean_all.csv"),
    ])
    COND_VOL_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "cond_vol_all_assets.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "cond_vol_all.csv"),
    ])
    STD_RESID_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "std_resid_all_assets.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "std_resid_all.csv"),
    ])
    RET_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "ret_all_clean.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "ret_all.csv"),
    ])
    EVT_PATH = _find_first_existing([
        os.path.join(COPULA_MARGINAL_DIR, "EVT_params_summary_SELECTED.csv"),
        os.path.join(COPULA_MARGINAL_DIR, "EVT_params_summary.csv"),
    ])

    pit_train = load_matrix_with_date_index(PIT_TRAIN_PATH)[assets].clip(lower=CLIP_EPS, upper=1.0 - CLIP_EPS)
    pit_test = load_matrix_with_date_index(PIT_TEST_PATH)[assets].clip(lower=CLIP_EPS, upper=1.0 - CLIP_EPS)
    cond_mean = load_matrix_with_date_index(COND_MEAN_PATH)[assets]
    cond_vol = load_matrix_with_date_index(COND_VOL_PATH)[assets]
    std_resid_all = load_matrix_with_date_index(STD_RESID_PATH)[assets]
    ret_all = load_matrix_with_date_index(RET_PATH)[assets]

    # EVT params（用于边际校准）
    evt_params = load_evt_params(EVT_PATH, assets) if USE_EVT_MARGINAL_CALIBRATION else None
    std_resid_train = std_resid_all.loc[std_resid_all.index.intersection(pit_train.index)]

    z_train_sorted = {a: np.sort(std_resid_train[a].dropna().values.astype(np.float32)) for a in assets}

    # -----------------------------
    # Kaiwu license（可选）
    # -----------------------------
    init_kaiwu_license(user_id="", sdk_code="")

    # -----------------------------
    # 载入 QVAE 模型（对应训练脚本输出）
    # -----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device =", device)

    if not os.path.exists(QVAE_META_PATH) or not os.path.exists(QVAE_MODEL_PATH):
        raise FileNotFoundError(
            "未找到 QVAE 模型文件：\n"
            f"- {QVAE_META_PATH}\n"
            f"- {QVAE_MODEL_PATH}\n"
            "请先跑训练脚本。"
        )

    with open(QVAE_META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 从 meta 读取结构与统计量，保证“完全对应”
    NUM_VAR1 = int(meta["NUM_VAR1"])
    NUM_VAR2 = int(meta["NUM_VAR2"])
    LATENT_DIM = int(meta["LATENT_DIM"])
    DIST_BETA = float(meta["DIST_BETA"])
    ENC_HIDDEN = list(meta.get("ENC_HIDDEN", [256, 256]))
    DEC_HIDDEN = list(meta.get("DEC_HIDDEN", [256, 256]))
    DROPOUT = float(meta.get("DROPOUT", 0.05))
    mu_train = np.asarray(meta["mu_train"], dtype=np.float32)
    sigma_train = np.asarray(meta["sigma_train"], dtype=np.float32)

    # 构建 sampler（SA/CIM）
    sampler = build_sampler(SAMPLER_KIND)

    # 构建模型骨架并加载 state_dict
    encoder = EncodedVAREncoder(input_dim=d, hidden=ENC_HIDDEN, latent_dim=LATENT_DIM, dropout=DROPOUT)
    decoder = EncodedVARDecoder(latent_dim=LATENT_DIM, hidden=DEC_HIDDEN, output_dim=d, dropout=DROPOUT)
    rbm = RestrictedBoltzmannMachine(num_visible=NUM_VAR1, num_hidden=NUM_VAR2)

    model = QVAEContinuous(
        encoder=encoder,
        decoder=decoder,
        bm=rbm,
        sampler=sampler,
        dist_beta=DIST_BETA,
        mu_train=mu_train,
        sigma_train=sigma_train,
        num_vis=NUM_VAR1,
    ).to(device)
    model.bm.to(device)

    sd = torch.load(QVAE_MODEL_PATH, map_location=device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # -----------------------------
    # (A) QVAE 生成标准化残差场景 z（一次生成，全期复用）
    # -----------------------------
    print("[INFO] Generating z scenarios from RBM prior ...")
    t0 = time.time()
    z_raw = model.decode_from_prior(N_SCENARIOS)  # (N,d) 连续标准化残差
    print(f"[INFO] z_raw done. shape={z_raw.shape}, seconds={time.time()-t0:.2f}")

    # 可选：EVT 边际校准（强烈建议保持 True）
    if USE_EVT_MARGINAL_CALIBRATION:
        print("[INFO] Applying EVT marginal calibration ...")
        t1 = time.time()
        z_scen = calibrate_marginals_evt(z_raw, z_train_sorted, evt_params, assets)
        print(f"[INFO] EVT calibration done. seconds={time.time()-t1:.2f}")
    else:
        z_scen = z_raw

    # 保存场景（便于复现实验）
    np.save(os.path.join(OUT_DIR, "qvae_scenarios_z_raw.npy"), z_raw)
    np.save(os.path.join(OUT_DIR, "qvae_scenarios_z.npy"), z_scen)

    # 额外：保存一个“经验 PIT”以便诊断（不影响回测）
    # u = F_emp(z_scen)  —— 这只是诊断用，和 RBM 分箱 PIT 不同，但可用于看边际是否退化
    try:
        pit_diag = np.zeros_like(z_scen, dtype=np.float32)
        for j, a in enumerate(assets):
            pit_diag[:, j] = empirical_cdf_from_sorted(z_scen[:, j], z_train_sorted[a]).astype(np.float32)
        np.save(os.path.join(OUT_DIR, "qvae_scenarios_pit_empirical.npy"), pit_diag)
    except Exception:
        pass

    # 诊断：场景去重率（若过低，说明采样更像“最小能量解”，VaR 可能退化）
    try:
        uniq_rows = np.unique(np.round(z_scen, 4), axis=0).shape[0]
        print(f"[DIAG] unique(z_scen rounded 1e-4) = {uniq_rows}/{N_SCENARIOS} ({uniq_rows/N_SCENARIOS:.2%})")
    except Exception:
        pass

    # -----------------------------
    # (B) 逐日 VaR/ES 预测 + 回测（结构与 step2c 完全一致）
    # -----------------------------
    test_dates = pit_test.index  # 保持你原代码：以 PIT_test 日期集合作为测试期
    rows = []

    for t in test_dates:
        if t not in cond_mean.index or t not in cond_vol.index or t not in ret_all.index:
            continue

        w = get_portfolio_weights(t, assets)
        if w.shape[0] != d:
            raise ValueError("get_portfolio_weights 返回维度不正确")
        if not np.isfinite(w).all():
            raise ValueError("weights 含 NaN/inf")
        sw = float(np.sum(w))
        if abs(sw - 1.0) > 1e-6:
            w = w / sw

        mu_t = cond_mean.loc[t].values.astype(float)
        sig_t = cond_vol.loc[t].values.astype(float)

        # 场景收益：r_{i,t}^{(s)} = mu_{i,t} + sig_{i,t} * z_i^{(s)}
        r_scen = mu_t[None, :] + sig_t[None, :] * z_scen
        port_ret_scen = r_scen @ w
        loss_scen = -port_ret_scen

        # realized
        r_real = ret_all.loc[t].values.astype(float)
        port_ret_real = float(r_real @ w)
        loss_real = -port_ret_real

        out = {"date": t, "realized_port_ret": port_ret_real, "realized_loss": loss_real}

        for alpha in ALPHAS:
            var_a, es_a = compute_var_es(loss_scen, alpha=alpha)
            out[f"VaR_{alpha:.3f}"] = var_a
            out[f"ES_{alpha:.3f}"] = es_a
            out[f"exceed_{alpha:.3f}"] = int(loss_real > var_a)

        rows.append(out)

        if len(rows) % max(1, len(test_dates) // 10) == 0:
            print(f"[FORECAST] processed {len(rows)}/{len(test_dates)}")

    fcst = pd.DataFrame(rows).sort_values("date")
    out_csv = os.path.join(OUT_DIR, "var_es_forecast_backtest.csv")
    fcst.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # -----------------------------
    # (C) 回测统计（Kupiec + Christoffersen + CC）
    # -----------------------------
    summary = []
    summary.append("===== VaR Backtest Summary (QVAE-EV: Encoded-VaR VAE + RBM prior + SA/CIM) =====")
    summary.append(f"SAVE_DIR = {SAVE_DIR}")
    summary.append(f"OUT_DIR  = {OUT_DIR}")
    summary.append(f"QVAE_DIR = {QVAE_DIR}")
    summary.append(f"N_SCENARIOS = {N_SCENARIOS}")
    summary.append(f"SAMPLER_KIND = {SAMPLER_KIND}")
    summary.append(f"USE_EVT_MARGINAL_CALIBRATION = {USE_EVT_MARGINAL_CALIBRATION}")
    summary.append("")
    summary.append("[Model Meta]")
    summary.append(f"  NUM_VAR1={NUM_VAR1}, NUM_VAR2={NUM_VAR2}, LATENT_DIM={LATENT_DIM}, DIST_BETA={DIST_BETA}")
    summary.append(f"  ENC_HIDDEN={ENC_HIDDEN}, DEC_HIDDEN={DEC_HIDDEN}, DROPOUT={DROPOUT}")
    summary.append("")

    for alpha in ALPHAS:
        col = f"exceed_{alpha:.3f}"
        if col not in fcst.columns:
            continue
        exceed = fcst[col].values.astype(int)
        n = exceed.size
        x = int(exceed.sum())
        p = 1.0 - alpha

        LR_uc, p_uc = kupiec_test(exceed, p=p)
        LR_ind, p_ind = christoffersen_independence_test(exceed)
        LR_cc = LR_uc + (LR_ind if np.isfinite(LR_ind) else 0.0)

        p_cc = np.nan
        try:
            from scipy.stats import chi2
            p_cc = float(chi2.sf(LR_cc, df=2))
        except Exception:
            pass

        summary.append(f"[VaR alpha={alpha:.3f}] n={n}, exceed={x}, expected={p*n:.2f}, exceed_rate={x/max(n,1):.4f}")
        summary.append(f"  Kupiec LR_uc={LR_uc:.4f}, p={p_uc}")
        summary.append(f"  Christoffersen LR_ind={LR_ind:.4f}, p={p_ind}")
        summary.append(f"  ConditionalCoverage LR_cc={LR_cc:.4f}, p={p_cc}")
        summary.append("")

    # ES 描述性一致性检查（与你 step2c 完全一致）
    summary.append("===== ES Consistency Check (Descriptive) =====")
    for alpha in ALPHAS:
        ecol = f"ES_{alpha:.3f}"
        xcol = f"exceed_{alpha:.3f}"
        if xcol not in fcst.columns or ecol not in fcst.columns:
            continue
        mask = fcst[xcol].values.astype(int) == 1
        if mask.sum() == 0:
            summary.append(f"[ES alpha={alpha:.3f}] no exceedances.")
            continue
        realized_tail_mean = float(np.mean(fcst.loc[mask, "realized_loss"].values))
        es_pred_mean = float(np.mean(fcst.loc[mask, ecol].values))
        summary.append(f"[ES alpha={alpha:.3f}] exceed={int(mask.sum())}")
        summary.append(f"  E[realized loss | exceed] = {realized_tail_mean:.6f}")
        summary.append(f"  E[predicted ES  | exceed] = {es_pred_mean:.6f}")
        summary.append("")

    summary_path = os.path.join(OUT_DIR, "backtest_summary.txt")
    write_backtest_summary(summary_path, summary)

    # -----------------------------
    # (D) 图表生成（多张）
    # -----------------------------
    print("[PLOT] generating charts ...")

    plot_var_backtest(
        fcst,
        alphas=ALPHAS,
        out_path=os.path.join(OUT_DIR, "VaR_backtest_realized_vs_var.png"),
        title="VaR Backtest: Realized Loss vs Predicted Risk (QVAE-EV)",
    )

    # 每个 alpha 生成命中图与间隔图
    for alpha in ALPHAS:
        plot_exceedance_hits(
            fcst,
            alpha=alpha,
            out_path=os.path.join(OUT_DIR, f"VaR_exceedance_hits_alpha_{alpha:.3f}.png"),
            title=f"Exceedances for VaR {int(alpha*100)}% (QVAE-EV)",
        )
        plot_exceedance_intervals(
            fcst,
            alpha=alpha,
            out_path=os.path.join(OUT_DIR, f"VaR_exceedance_intervals_alpha_{alpha:.3f}.png"),
            title=f"Intervals Between Exceedances (VaR {int(alpha*100)}%, QVAE-EV)",
        )

    # 场景损失分布图：选一天
    if fcst.shape[0] > 0:
        if PLOT_LOSS_DIST_DATE is None:
            chosen_date = pd.to_datetime(fcst["date"].iloc[len(fcst) // 2])
        else:
            chosen_date = pd.to_datetime(PLOT_LOSS_DIST_DATE)

        if chosen_date in cond_mean.index and chosen_date in cond_vol.index:
            w = get_portfolio_weights(chosen_date, assets)
            sw = float(np.sum(w))
            if abs(sw - 1.0) > 1e-6:
                w = w / sw
            mu_t = cond_mean.loc[chosen_date].values.astype(float)
            sig_t = cond_vol.loc[chosen_date].values.astype(float)
            r_scen = mu_t[None, :] + sig_t[None, :] * z_scen
            loss_scen = -(r_scen @ w)
            plot_loss_distribution_on_date(
                loss_scen=loss_scen,
                alpha_list=ALPHAS,
                out_path=os.path.join(OUT_DIR, f"Loss_distribution_{chosen_date.strftime('%Y%m%d')}.png"),
                title=f"Scenario Loss Distribution on {chosen_date.strftime('%Y-%m-%d')} (QVAE-EV)",
            )

    print("\n[DONE] Step3-Module G 完成：QVAE→z→收益→VaR/ES（滚动预测+回测+检验+图表）")
    print("- forecast csv:", out_csv)
    print("- summary txt :", summary_path)
    print("- plots dir   :", OUT_DIR)
    print("- scenarios   :", OUT_DIR)


if __name__ == "__main__":
    main()
