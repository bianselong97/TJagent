"""Render the same observations used for fusion. No Internet or browser required."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.signal import stft

from perception.audio import impact_echo as echo
from perception.vibration import bearing as fan_bearing

INK, TEAL, GOLD = "#163447", "#007e77", "#b45621"
fonts = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": next((f for f in ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                                      "PingFang SC"] if f in fonts), "sans-serif"),
    "font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#a6babd", "text.color": INK,
    "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlepad": 10,
    "xtick.color": INK, "ytick.color": INK, "legend.frameon": False
})


def save(fig, path):
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)


def visual(payload, path):
    image, mask, cam = payload
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.65), layout="constrained")
    for ax, title in zip(axes, ("巡检原图", "Grad-CAM · 裂缝类别响应", f"暗纹候选区 · {mask.mean():.2%}")):
        ax.imshow(image)
        ax.set_title(title)
        ax.set_axis_off()
    axes[1].imshow(cam, vmin=0, vmax=1, cmap="inferno", alpha=cam*.8)
    axes[2].imshow(mask, cmap="autumn", vmin=0, vmax=2, alpha=mask*.8)
    fig.supxlabel("中图按单图最大正响应归一化。右图可能包含阴影和接缝，不能测量真实裂缝宽度。", fontsize=10)
    save(fig, path)


def mel_filters(sr, n_fft, n_mels):
    """Slaney mel filter bank, equal to librosa.filters.mel with its default settings."""
    step, corner = 200 / 3, 1000.0                       # linear below 1 kHz, logarithmic above
    log_step = np.log(6.4) / 27
    top = corner / step + np.log(sr / 2 / corner) / log_step
    mels = np.linspace(0, top, n_mels + 2)
    hz = np.where(mels < corner / step, mels * step, corner * np.exp(log_step * (mels - corner / step)))
    ramps = hz[:, None] - np.linspace(0, sr / 2, n_fft // 2 + 1)
    width = np.diff(hz)[:, None]
    weights = np.maximum(0, np.minimum(-ramps[:-2] / width[:-1], ramps[2:] / width[1:]))
    return weights * 2 / (hz[2:] - hz[:-2])[:, None]


def audio(payload, path):
    raw, wave, sr, spec, bands = payload
    path.with_suffix(".wav").write_bytes(raw)
    fig = plt.figure(figsize=(10, 6.6), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[.65, 1.05, 1.15])
    top, middle = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, :])
    top.plot(np.arange(len(wave))/sr, wave, color=TEAL, lw=.45)
    top.set(xlim=(0, 10), ylabel="相对振幅", title="原始波形  /  10 秒")
    _, t, s = stft(wave, sr, nperseg=1024, noverlap=768)
    mel = mel_filters(sr, 1024, 96) @ (abs(s)**2)
    db = 10 * np.log10(np.maximum(mel, 1e-10) / max(mel.max(), 1e-10))
    db = np.maximum(db, db.max() - 80)
    im = middle.imshow(db, extent=(0, t[-1], 0, 96), origin="lower", aspect="auto",
                       cmap="magma", vmin=-70, vmax=0)
    middle.set(xlabel="时间（秒）", ylabel="Mel 频带", title="对数梅尔声谱 · 相对峰值")
    fig.colorbar(im, ax=middle, label="dB", pad=.01)
    start = 0
    for j, band in enumerate(bands):
        ax = fig.add_subplot(grid[2, j])
        bins = np.array(band["bins"])
        offset = spec[start+bins-1] - band["mean"]
        z = offset / band["std"]
        ax.bar(range(len(z)), z, color=[GOLD if abs(v)>=3 else TEAL for v in z])
        ax.axhline(0, color=INK, lw=.9)
        ax.set_xticks(range(len(z)), [f"{f:.1f}" for f in bins*sr/band["n_fft"]], rotation=30)
        ax.set(title=f'{band["n_fft"]:,} 点频谱 · 相对正常均值', xlabel="模型选取频点（Hz）", ylabel="标准差倍数")
        start += band["n_fft"] // 2
    fig.supxlabel("橙色表示偏离正常均值至少 3 个标准差，仅用于展示。模型按两种分辨率的联合距离评分。", fontsize=10)
    save(fig, path)


def impact_echo(payload, path):
    wave, features, reference, score = payload
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), width_ratios=[1, 1.25], layout="constrained")
    t = np.arange(len(wave)) / echo.SAMPLE_RATE * 1000
    start = t[echo.window_start(wave)]
    axes[0].plot(t, wave - np.median(wave), color=TEAL, lw=.8)
    axes[0].axvspan(start, min(start + 1000 * echo.LENGTH / echo.SAMPLE_RATE, t[-1]), color=GOLD, alpha=.08, lw=0)
    axes[0].set(xlim=(0, t[-1]), xlabel="时间（毫秒）", ylabel="振幅", title="敲击回波波形 · 阴影为分析区间")
    khz = (echo.BANDS[:-1] + 500) / 1000
    axes[1].bar(khz, 100 * 10 ** features, width=.75, color=TEAL, label="本次测点")
    axes[1].plot(khz, 100 * 10 ** np.array(reference["sound"]), color=INK, marker=".", label="完好混凝土中位数")
    axes[1].plot(khz, 100 * 10 ** np.array(reference["defect"]), color=GOLD, marker=".", ls="--", label="内部有缺陷中位数")
    axes[1].set(xlabel="频率（kHz）", ylabel="能量占比（%）", title=f"1–20 kHz 能量分布 · 缺陷概率 {score:.2f}")
    axes[1].legend()
    fig.supxlabel("模型按各频带的能量占比评分，与敲击力度无关。结果不能给出缺陷的大小或深度。", fontsize=10)
    save(fig, path)


def bearing(payload, path):
    wave, x, checkpoint, fold, entry = payload
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), width_ratios=[1.25, 1], layout="constrained")
    n = fan_bearing.SAMPLE_RATE // 5
    axes[0].plot(np.arange(n) / fan_bearing.SAMPLE_RATE * 1000, fan_bearing.high_pass(wave)[:n], color=TEAL, lw=.5)
    axes[0].set(xlim=(0, 200), xlabel="时间（毫秒）", ylabel="加速度（原始单位）", title="轴承振动 · 1 kHz 以上 · 前 0.2 秒")
    base, train = checkpoint["models"][fold]["healthy_level"], checkpoint["training"]
    level, impulse, label = (np.array(train[k]) for k in ("level", "impulsiveness", "label"))
    for value, color, marker, name in ((0, INK, "o", "健康轴承"), (1, GOLD, "^", "故障轴承")):
        axes[1].scatter(20 * (level[label == value] - base), impulse[label == value], color=color, marker=marker, s=22, alpha=.55, label=name)
    axes[1].scatter([entry["level_db"]], [x[1]], color=TEAL, marker="*", s=230, zorder=3, label="本次记录")
    axes[1].set(xlabel="高频振动水平（dB，相对健康中位数）", ylabel="冲击程度（峰度对数）", title=f"与试验轴承对比 · 故障概率 {entry['score']:.2f}")
    axes[1].legend()
    fig.supxlabel("试验轴承来自实验室台架。振动水平越高不代表损伤等级一定越高。", fontsize=10)
    save(fig, path)


def vibration(payload, path):
    g, modes, change, ev = payload
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.1), sharex=True, layout="constrained")
    h = (g.index-g.index[0]).total_seconds()/3600
    for m, color in zip(modes, [TEAL, "#3476b7", GOLD, "#8a4ba8", "#607339"]):
        axes[0].plot(h, g["pct_"+m], marker=".", label=m.split("_")[0], color=color)
    axes[0].axhline(0, color=INK, lw=.7, ls="--")
    axes[0].set(ylabel="频率偏移（%）", title="温度修正后各阶频率相对基线的变化")
    axes[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(.5, 0), fontsize=9)
    axes[1].plot(h, change, color=TEAL, lw=2, marker=".")
    axes[1].axhline(ev["change_pct"], color=GOLD, ls="--", label=f'中位数 {ev["change_pct"]:.2f}%')
    axes[1].legend()
    axes[1].set(ylabel="绝对偏移（%）", xticks=range(0, 24, 2),
                xlabel=f'{g.index[0]:%Y-%m-%d}  /  小时  ·  有效 {ev["valid_hours"]} 小时',
                title="每小时显著变化的最大幅度（|z| ≥ 3）")
    save(fig, path)
