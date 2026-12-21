"""Write an offline HTML viewer of the work orders and their evidence.

The page is written into the evidence folder and links the figures by relative path
(<order>/<modality>.png, .wav), so it opens from disk without a server or network.
"""

from collections import Counter
from html import escape
from pathlib import Path

from perception.fusion.fuse import DEGREE_ANCHORS, MODALITIES, claims_abnormal
from perception.schema.validate import severity_level

NAMES = {"visual": "视觉", "audio": "听觉", "vibration": "振动"}
DETECTOR = {**NAMES, "impact_echo": "敲击回波", "bearing": "轴承振动"}
LEVEL = {"high": "高", "medium": "中", "low": "低"}


def experiments(rows) -> str:
    result = []
    headings = {"conflict": "三源状态组合", "coverage": "保留与缺失", "noise": "信号受扰"}
    names = {"visual": "图像模糊", "audio": "音频加噪", "vibration": "振动缺半日", "joint": "联合干扰"}

    def pct(r, key):
        return "—" if r[key] in ("", None) else f"{float(r[key]):.2%}"

    for family, title in headings.items():
        body = []
        for r in rows:
            if r["family"] != family:
                continue
            label = r["scenario"]
            if family == "noise":
                name = names[label]
            else:
                bits = label[-3:]
                name = "＋".join(m for m, b in zip(NAMES.values(), bits) if b == "1")
                name = (name + "异常" if name else "全正常") if family == "conflict" else (name or "全部缺失")
            body.append(f"""<tr><td>{name}</td><td>{r['n']}</td><td>{pct(r, 'recall')}</td>
                <td>{pct(r, 'fpr')}</td><td>{pct(r, 'review_rate')}</td>
                <td><strong>{r['missed_without_review']}</strong></td><td>{r['high']}</td><td>{r['abstain']}</td></tr>""")
        result.append(f"""<h3>{title}</h3><div class="scroll"><table><thead><tr><th>条件</th>
          <th>案例</th><th>异常召回</th><th>误报率</th><th>复核率</th><th>未复核漏检</th><th>高等级</th><th>无证据</th>
          </tr></thead><tbody>{''.join(body)}</tbody></table></div>""")
    return "".join(result)


def render(folder: Path, results, descriptions, samples, policy, stress_rows) -> None:
    nav, cards = [], []
    counts = Counter(severity_level(r.severity) for r in results)
    anchors = "、".join(f"{DETECTOR[m]} {key} = {anchor:g}" for m, (key, anchor) in DEGREE_ANCHORS.items())
    for r in results:
        oid, level = r.order_id, severity_level(r.severity)
        nav.append(f"""<button class="ticket" data-id="{oid}"><span><b>{oid}</b>
          {escape(r.facility_id)} {'· 复核' if r.need_review else ''}</span>
          <em class="{level}">{LEVEL[level]} {r.severity:.2f}</em></button>""")
        tabs, panels, detail = [], [], []
        for m in MODALITIES:
            item, source = r.evidence.get(m), r.detectors.get(m, m)
            name = DETECTOR[source]
            figure = folder / oid / f"{m}.png"
            if item is None or not figure.exists():
                tabs.append(f'<button disabled>{name}　未接入</button>')
                continue
            player = ""
            if m == "audio" and figure.with_suffix(".wav").exists():
                player = f'<audio controls preload="none" src="{oid}/{m}.wav"></audio>'
            tabs.append(f'<button data-source="{m}">{name}　{item["score"]:.2f}</button>')
            panels.append(f"""<section data-panel="{m}" hidden><p>{escape(item['note'])}</p>
             <img loading="lazy" alt="{oid} {name}证据图" src="{oid}/{m}.png">{player}
             <small>样本　{escape(samples.get((oid, m), ''))}</small></section>""")
            supports_normal = r.supports_normal.get(m, True)
            claim = claims_abnormal(m, r.item(m))
            rn = policy.reliability_normal[source] if supports_normal or not policy.aligned else 0
            d = r.degrees.get(m)
            detail.append(f"""<tr><td>{name}</td><td>{item['score']:.2f}</td><td>{'是' if claim else '否'}</td>
             <td>{policy.reliability_abnormal[source]:.3f}</td><td>{rn:.3f}</td><td>{'—' if d is None else f'{d:.3f}'}</td></tr>""")
        status = "待复核" if r.need_review else "未触发复核"
        notes = "；".join(r.reasons) or "当前证据未触发复核规则。"
        degree = "—" if r.degree is None else f"{r.degree:.2f}"
        metrics = (f'<div><small>异常概率 P</small><strong>{r.probability:.2f}</strong></div>'
                   f'<div><small>程度 D</small><strong>{degree}</strong></div>'
                   f'<div><small>严重度 P × D</small><strong>{r.severity:.2f}</strong></div>'
                   f'<div><small>置信度</small><strong>{r.confidence:.2f}</strong></div>')
        cards.append(f"""<article id="{oid}" hidden><small>{oid}　/　{escape(r.facility_id)}　/　巡检记录</small>
            <h2>{escape(descriptions[oid])} <em class="{level}">{LEVEL[level]}</em></h2>
            <small>模拟映射 · 不同设施的公开样本组合</small>
            <div class="metrics">{metrics}</div>
            <p class="notice {'warn' if r.need_review else ''}"><b>{status}</b>　{escape(notes)}</p>
            <div class="tabs">{''.join(tabs)}</div>{''.join(panels)}
            <details open><summary>融合依据　·　冲突 K = {r.conflict:.3f}　未知质量 = {r.ignorance:.3f}　BetP = {r.pignistic:.3f}</summary>
            <div class="scroll"><table><tr><th>模态</th><th>分数</th><th>单源报警</th><th>异常可靠度</th><th>有效正常系数</th><th>程度</th></tr>
            {''.join(detail)}</table></div>
            <p>各来源按分类别可靠度折扣后经 D-S 组合，BetP 经 Platt 校准得到异常概率 P。D 取可用来源中最大的程度量，严重度 = P × D：低于 0.40 为低，达到 0.70 为高。</p>
            <p>程度满分参考值：{anchors}（暗纹面积占比、音频标准化偏离、频率变化百分比、轴承高频振动分贝数）。敲击回波不提供程度量。视觉仅在裂缝分数达到 0.50 时计入暗纹。参考值为课程演示假设，未经工程标定。</p></details></article>""")
    totals = "　".join(f"{title} {counts[level]}" for level, title in LEVEL.items())
    stress = experiments(stress_rows) if stress_rows else "<p>尚未运行 python -m perception.fusion.stress。</p>"
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    for key, text in [("TOTALS", totals), ("NAV", "".join(nav)), ("STRESS", stress), ("CARDS", "".join(cards))]:
        page = page.replace("{{" + key + "}}", text)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text(page, encoding="utf8")
