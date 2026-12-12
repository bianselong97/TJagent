"""Assemble a self-contained, offline HTML evidence viewer."""
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path

from .demo import NAMES

LEVEL = {"high": "高", "medium": "中", "low": "低"}


def uri(file):
    mime = "audio/wav" if file.suffix == ".wav" else "image/png"
    return f"data:{mime};base64," + b64encode(file.read_bytes()).decode("ascii")


def experiments(rows):
    result = []
    headings = {"conflict": "三源状态组合", "coverage": "保留与缺失", "noise": "信号受扰"}
    names = {"visual": "图像模糊", "audio": "音频加噪", "vibration": "振动缺半日", "joint": "联合干扰"}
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
            def pct(key):
                return "—" if r[key] is None else f"{r[key]:.2%}"
            body.append(f"""<tr><td>{name}</td><td>{r['n']}</td><td>{pct('recall')}</td>
                <td>{pct('fpr')}</td><td>{pct('review_rate')}</td>
                <td><strong>{r['missed_without_review']}</strong></td><td>{r['abstain']}</td></tr>""")
        result.append(f"""<h3>{title}</h3><div class="scroll"><table><thead><tr><th>条件</th>
          <th>案例</th><th>异常召回</th><th>误报率</th><th>复核率</th><th>未复核漏检</th><th>未分级</th>
          </tr></thead><tbody>{''.join(body)}</tbody></table></div>""")
    return "".join(result)


def render(out, orders, traces, policy, rows):
    nav, cards = [], []
    counts = Counter(t["level"] for t in traces.values())
    for order in orders:
        oid = order["order_id"]
        t = traces[oid]
        status = "待复核" if t["need_review"] else "未触发复核"
        level = t["level"]
        nav.append(f"""<button class="ticket" data-id="{oid}"><span><b>{oid}</b>
          {escape(order['facility_id'])} {'· 复核' if t['need_review'] else ''}</span>
          <em class="{level}">{LEVEL[level]} {t['severity']:.2f}</em></button>""")
        tabs, panels, detail = [], [], []
        for m, name in NAMES.items():
            item = order["evidence"][m]
            if item is None:
                tabs.append(f'<button disabled>{name}　未接入</button>')
                continue
            img = out / item["figure"]
            player = ""
            if m == "audio":
                player = f'<audio controls preload="none" src="{uri(img.with_suffix(".wav"))}"></audio>'
            tabs.append(f'<button data-source="{m}">{name}　{item["score"]:.2f}</button>')
            panels.append(f"""<section data-panel="{m}" hidden><p>{escape(item['note'])}</p>
             <img loading="lazy" alt="{oid} {name}证据图" src="{uri(img)}">{player}
             <small>样本　{escape(t['samples'][m])}</small></section>""")
            rn = policy.reliability_normal[m] if t["measurements"][m]["supports_normal"] else 0
            detail.append(f"""<tr><td>{name}</td><td>{item['score']:.2f}</td>
             <td>{policy.reliability_abnormal[m]:.3f}</td><td>{rn:.3f}</td>
             <td>{t['degrees'][m]:.3f}</td></tr>""")
        notes = "；".join(t["reasons"]) or "当前证据未触发复核规则。"
        metrics = "".join(f'<div><small>{k}</small><strong>{v:.2f}</strong></div>'
                          for k,v in [("异常概率 P", t["probability"]), ("程度代理 D", t["degree"]),
                                      ("排班分 P × D", t["severity"]), ("置信度", t["confidence"])])
        cards.append(f"""<article id="{oid}" hidden><small>{oid}　/　{escape(order['facility_id'])}　/　巡检记录</small>
            <h2>{escape(t['description'])} <em class="{level}">{LEVEL[level]}风险</em></h2>
            <small>模拟映射 · 不同设施的公开样本组合，排班分仅供演示</small>
            <div class="metrics">{metrics}</div>
            <p class="notice {'warn' if t['need_review'] else ''}"><b>{status}</b>　{escape(notes)}</p>
            <div class="tabs">{''.join(tabs)}</div>{''.join(panels)}
            <details open><summary>融合依据　·　冲突 K = {t['conflict']:.3f}　未知质量 = {t['ignorance']:.3f}</summary>
            <div class="scroll"><table><tr><th>模态</th><th>分数</th><th>异常可靠度</th><th>有效正常系数</th><th>程度代理</th></tr>
            {''.join(detail)}</table></div>
            <p>BetP {t['betp']:.3f} 经 Platt 校准得到 P。D 取可用来源的最大程度代理。排班分以未舍入值计算，低于 0.40 为低，达到 0.70 为高。</p>
            <p>程度满分参考值为暗纹面积占比 5%、音频 u = 2 或频率变化 5%。仅当视觉得分达到 0.50 时计入暗纹。模拟参数未经过工程标定。</p></details></article>""")
    totals = "　".join(f"{title} {counts[level]}" for level, title in LEVEL.items())
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    for key, text in [("TOTALS", totals), ("NAV", "".join(nav)), ("STRESS", experiments(rows)), ("CARDS", "".join(cards))]:
        page = page.replace("{{" + key + "}}", text)
    (out / "index.html").write_text(page, encoding="utf8")
