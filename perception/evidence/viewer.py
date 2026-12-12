"""Assemble a self-contained, offline HTML viewer of the work orders and their evidence."""

from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path

from perception.fusion.fuse import MODALITIES, REVIEW_CONFIDENCE, claims_abnormal
from perception.schema.validate import severity_level

NAMES = {"visual": "视觉", "audio": "听觉", "vibration": "振动"}
LEVEL = {"high": "高", "medium": "中", "low": "低"}


def uri(file: Path) -> str:
    mime = "audio/wav" if file.suffix == ".wav" else "image/png"
    return f"data:{mime};base64," + b64encode(file.read_bytes()).decode("ascii")


def review_reasons(order) -> list[str]:
    """The review rules of fusion.fuse.fuse_evidence, in words."""
    reasons = []
    if len(order.present()) == 1:
        reasons.append("仅单一来源，需补充证据")
    if (1 - order.conflict) * (1 - order.ignorance) < REVIEW_CONFIDENCE:
        reasons.append("融合置信度低于 0.60")
    if order.safety_net:
        reasons.append("有来源报警，但融合严重度低于 0.50")
    if bool(reasons) != order.need_review:
        raise ValueError(f"{order.order_id}: review reasons do not match need_review")
    return reasons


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
                <td><strong>{r['missed_without_review']}</strong></td><td>{r['abstain']}</td></tr>""")
        result.append(f"""<h3>{title}</h3><div class="scroll"><table><thead><tr><th>条件</th>
          <th>案例</th><th>异常召回</th><th>误报率</th><th>复核率</th><th>未复核漏检</th><th>无证据</th>
          </tr></thead><tbody>{''.join(body)}</tbody></table></div>""")
    return "".join(result)


def render(out: Path, results, descriptions, samples, policy, stress_rows) -> None:
    nav, cards = [], []
    counts = Counter(severity_level(r.severity) for r in results)
    for r in results:
        oid, level = r.order_id, severity_level(r.severity)
        reasons = review_reasons(r)
        nav.append(f"""<button class="ticket" data-id="{oid}"><span><b>{oid}</b>
          {escape(r.facility_id)} {'· 复核' if r.need_review else ''}</span>
          <em class="{level}">{LEVEL[level]} {r.severity:.2f}</em></button>""")
        tabs, panels, detail = [], [], []
        for m in MODALITIES:
            name, item = NAMES[m], r.evidence.get(m)
            figure = out / oid / f"{m}.png"
            if item is None or not figure.exists():
                tabs.append(f'<button disabled>{name}　未接入</button>')
                continue
            player = ""
            if m == "audio":
                player = f'<audio controls preload="none" src="{uri(figure.with_suffix(".wav"))}"></audio>'
            tabs.append(f'<button data-source="{m}">{name}　{item["score"]:.2f}</button>')
            panels.append(f"""<section data-panel="{m}" hidden><p>{escape(item['note'])}</p>
             <img loading="lazy" alt="{oid} {name}证据图" src="{uri(figure)}">{player}
             <small>样本　{escape(samples[oid, m])}</small></section>""")
            supports_normal = r.supports_normal.get(m, True)
            claim = claims_abnormal(m, {"score": item["score"], "supports_normal": supports_normal})
            rn = policy.reliability_normal[m] if supports_normal or not policy.aligned else 0
            detail.append(f"""<tr><td>{name}</td><td>{item['score']:.2f}</td><td>{'是' if claim else '否'}</td>
             <td>{policy.reliability_abnormal[m]:.3f}</td><td>{rn:.3f}</td></tr>""")
        status = "待复核" if r.need_review else "未触发复核"
        notes = "；".join(reasons) or "当前证据未触发复核规则。"
        metrics = "".join(f'<div><small>{k}</small><strong>{v:.2f}</strong></div>'
                          for k, v in [("BetP", r.pignistic), ("冲突 K", r.conflict),
                                       ("严重度", r.severity), ("置信度", r.confidence)])
        cards.append(f"""<article id="{oid}" hidden><small>{oid}　/　{escape(r.facility_id)}　/　巡检记录</small>
            <h2>{escape(descriptions[oid])} <em class="{level}">{LEVEL[level]}</em></h2>
            <small>模拟映射 · 不同设施的公开样本组合</small>
            <div class="metrics">{metrics}</div>
            <p class="notice {'warn' if r.need_review else ''}"><b>{status}</b>　{escape(notes)}</p>
            <div class="tabs">{''.join(tabs)}</div>{''.join(panels)}
            <details open><summary>融合依据　·　冲突 K = {r.conflict:.3f}　未知质量 = {r.ignorance:.3f}</summary>
            <div class="scroll"><table><tr><th>模态</th><th>分数</th><th>单源报警</th><th>异常可靠度</th><th>有效正常系数</th></tr>
            {''.join(detail)}</table></div>
            <p>各来源按分类别可靠度折扣后经 D-S 组合，BetP 经 Platt 校准得到严重度。严重度达到 0.50 判为异常；低于 0.40 为低，达到 0.70 为高。
            振动出现显著频移时，剩余质量记为未知而非正常，因此有效正常系数为 0。</p></details></article>""")
    totals = "　".join(f"{title} {counts[level]}" for level, title in LEVEL.items())
    stress = experiments(stress_rows) if stress_rows else "<p>尚未运行 python -m perception.fusion.stress。</p>"
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    for key, text in [("TOTALS", totals), ("NAV", "".join(nav)), ("STRESS", stress), ("CARDS", "".join(cards))]:
        page = page.replace("{{" + key + "}}", text)
    (out / "index.html").write_text(page, encoding="utf8")
