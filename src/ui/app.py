import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="跨设施养护窗口协同智能体",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = ROOT / "shared"
WORK_ORDERS_PATH = SHARED_DIR / "work_orders.json"
FACILITIES_PATH = SHARED_DIR / "facilities.json"
PLAN_PATH = SHARED_DIR / "plan.json"

SOURCE_KEYS = ("visual", "audio", "vibration")
SOURCE_LABELS = {
    "visual": "视觉",
    "audio": "听觉",
    "vibration": "振动",
}
DEFECT_LABELS = {
    "crack": "裂缝",
    "spalling": "剥落",
    "equipment_noise": "设备异响",
    "water_leakage": "渗水",
    "pothole": "坑槽",
    "joint_damage": "伸缩缝损伤",
}


@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def severity_level(score):
    if score >= 0.7:
        return "高"
    if score >= 0.4:
        return "中"
    return "低"


def evidence_value(work_order, source):
    evidence = work_order["evidence"].get(source)
    return "-" if evidence is None else f"{evidence['score']:.2f}"


def available_modalities(work_order):
    return sum(
        work_order["evidence"].get(source) is not None for source in SOURCE_KEYS
    )


def review_reasons(work_order):
    reasons = []
    if work_order["confidence"] < 0.6:
        reasons.append("置信度低于 0.60")
    if available_modalities(work_order) == 1:
        reasons.append("只有单一模态证据")
    if work_order["need_review"] and not reasons:
        reasons.append("按融合规则标记为需复核")
    return reasons


def format_review(work_order):
    return "是" if work_order["need_review"] else "否"


work_orders = load_json(WORK_ORDERS_PATH)
facilities = load_json(FACILITIES_PATH)
plan = load_json(PLAN_PATH)

facility_table = pd.DataFrame(
    [
        {
            "设施": facility["id"],
            "类型": {
                "tunnel": "隧道",
                "bridge": "桥梁",
                "elevated": "高架",
            }.get(facility["type"], facility["type"]),
            "名称": facility["name"],
            "相邻设施": "、".join(facility["neighbors"]),
        }
        for facility in facilities
    ]
)

work_order_rows = []
for work_order in work_orders:
    work_order_rows.append(
        {
            "工单": work_order["order_id"],
            "设施": work_order["facility_id"],
            "缺陷": DEFECT_LABELS.get(
                work_order["defect_type"], work_order["defect_type"]
            ),
            "严重度": work_order["severity"],
            "等级": severity_level(work_order["severity"]),
            "置信度（%）": round(work_order["confidence"] * 100),
            "视觉": evidence_value(work_order, "visual"),
            "听觉": evidence_value(work_order, "audio"),
            "振动": evidence_value(work_order, "vibration"),
            "需复核": format_review(work_order),
        }
    )
work_order_table = pd.DataFrame(work_order_rows)

high_risk_count = sum(
    severity_level(work_order["severity"]) == "高" for work_order in work_orders
)
review_count = sum(work_order["need_review"] for work_order in work_orders)

st.title("跨设施养护窗口协同智能体")
st.caption("视觉、听觉、振动三源融合与未来 7 天协同排程")

col1, col2, col3 = st.columns(3)
col1.metric("设施数量", len(facilities))
col2.metric("养护工单", len(work_orders))
col3.metric("排班跨度", "未来 7 天")

tab1, tab2, tab3 = st.tabs(["场景总览", "工单与证据", "协同排程"])

with tab1:
    st.subheader("设施清单")
    st.dataframe(facility_table, width="stretch", hide_index=True)

    st.subheader("演示边界")
    boundary1, boundary2, boundary3 = st.columns(3)
    boundary1.metric("高风险工单", high_risk_count)
    boundary2.metric("需复核工单", review_count)
    boundary3.metric("可作业时段", "00:00–05:00")
    st.caption(
        "公开数据仅用于模拟映射，不代表真实企业监测结果；"
        "相邻设施不同晚封道，每晚最多安排 2 个作业班组。"
    )

with tab2:
    st.subheader("三源融合结果")
    st.dataframe(
        work_order_table,
        width="stretch",
        hide_index=True,
        column_config={
            "严重度": st.column_config.NumberColumn("严重度", format="%.2f"),
            "置信度（%）": st.column_config.ProgressColumn(
                "置信度（%）",
                min_value=0,
                max_value=100,
            ),
        },
    )

    selected_id = st.selectbox("选择工单查看证据链", work_order_table["工单"])
    selected_work_order = next(
        work_order
        for work_order in work_orders
        if work_order["order_id"] == selected_id
    )

    st.subheader(f"{selected_id} 三源证据")
    evidence_columns = st.columns(3)
    for column, source in zip(evidence_columns, SOURCE_KEYS):
        evidence = selected_work_order["evidence"].get(source)
        with column:
            st.markdown(f"**{SOURCE_LABELS[source]}证据**")
            if evidence is None:
                st.metric("单模态得分", "缺失")
                st.caption("该模态没有可用证据")
            else:
                st.metric("单模态得分", f"{evidence['score']:.2f}")
                st.caption(evidence["note"])

    severity = selected_work_order["severity"]
    st.info(
        f"融合结论：{severity_level(severity)}严重度，得分 {severity:.2f}；"
        f"置信度 {selected_work_order['confidence']:.0%}。"
    )
    reasons = review_reasons(selected_work_order)
    if selected_work_order["need_review"]:
        st.warning("需复核：" + "；".join(reasons))
    else:
        st.success("当前证据组合未触发复核规则。")

work_order_by_id = {
    work_order["order_id"]: work_order for work_order in work_orders
}
plan_rows = []
for item in plan:
    work_order = work_order_by_id.get(item["order_id"], {})
    plan_rows.append(
        {
            "工单": item["order_id"],
            "设施": work_order.get("facility_id", "-"),
            "开始时间": item["start"],
            "结束时间": item["end"],
            "封道车道数": item["lanes_closed"],
            "预估延误（分钟）": item["est_delay_min"],
            "需复核": "是" if work_order.get("need_review") else "否",
        }
    )
plan_table = pd.DataFrame(plan_rows)

with tab3:
    st.subheader("协同排程结果")
    scheduled_high_risk = sum(
        severity_level(work_order_by_id.get(item["order_id"], {}).get("severity", 0))
        == "高"
        for item in plan
    )
    average_delay = plan_table["预估延误（分钟）"].mean()
    scheduled_review = sum(
        bool(work_order_by_id.get(item["order_id"], {}).get("need_review"))
        for item in plan
    )
    schedule_metric1, schedule_metric2, schedule_metric3 = st.columns(3)
    schedule_metric1.metric("已排程工单", len(plan_table))
    schedule_metric2.metric("高风险已排程", scheduled_high_risk)
    schedule_metric3.metric("平均预估延误", f"{average_delay:.1f} 分钟")

    timeline_data = pd.DataFrame(plan)
    timeline_data["facility_id"] = timeline_data["order_id"].map(
        lambda order_id: work_order_by_id.get(order_id, {}).get(
            "facility_id", "-"
        )
    )
    timeline_data["start"] = pd.to_datetime(timeline_data["start"])
    timeline_data["end"] = pd.to_datetime(timeline_data["end"])
    timeline_figure = px.timeline(
        timeline_data,
        x_start="start",
        x_end="end",
        y="order_id",
        color="facility_id",
        hover_data={
            "lanes_closed": True,
            "est_delay_min": ":.1f",
        },
        labels={
            "order_id": "工单",
            "facility_id": "设施",
            "start": "开始时间",
            "end": "结束时间",
            "lanes_closed": "封道车道数",
            "est_delay_min": "预估延误（分钟）",
        },
    )
    timeline_figure.update_yaxes(
        autorange="reversed",
        categoryorder="array",
        categoryarray=[item["order_id"] for item in plan],
    )
    timeline_figure.update_xaxes(
        tickformat="%m-%d\n%H:%M",
        nticks=10,
    )
    timeline_figure.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=20, b=20),
        legend_title_text="设施",
    )
    st.plotly_chart(timeline_figure, width="stretch")

    st.subheader("排程明细与交通影响")
    st.dataframe(
        plan_table,
        width="stretch",
        hide_index=True,
    )

    selected_plan_id = st.selectbox(
        "选择工单查看排程解释",
        plan_table["工单"],
        key="selected_plan_id",
    )
    selected_plan = next(
        item for item in plan if item["order_id"] == selected_plan_id
    )
    st.subheader(f"{selected_plan_id} 排程解释")
    st.write("**排程理由**")
    for reason in selected_plan["reasons"]:
        st.write(f"- {reason}")
    st.write("**复核要点**")
    if selected_plan["review_points"]:
        for review_point in selected_plan["review_points"]:
            st.write(f"- {review_point}")
    else:
        st.write("- 暂无额外复核项")
    st.caption("时间为北京时间，演示排程遵循 00:00–05:00 可作业窗口。")
