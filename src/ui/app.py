import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="多源感知驱动的跨设施养护窗口协同智能体",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_PATH = ROOT / "examples" / "scenario_01" / "input.json"
PERCEPTION_PATH = ROOT / "examples" / "scenario_01" / "perception_output.json"
SCHEDULE_PATH = ROOT / "examples" / "scenario_01" / "schedule_output.json"


@st.cache_data
def load_scenario():
    with open(SCENARIO_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_perception():
    with open(PERCEPTION_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_schedule():
    with open(SCHEDULE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def get_evidence(evidence_list, source):
    return next(item for item in evidence_list if item["source"] == source)


def get_top_severity(distribution):
    return max(distribution, key=distribution.get)


scenario = load_scenario()
perception = load_perception()
schedule = load_schedule()

st.title("多源感知驱动的跨设施养护窗口协同智能体")
st.caption("三源证据融合与桥隧高架 48 小时协同排程")

facilities = pd.DataFrame(scenario["facilities"])
work_orders = pd.DataFrame(scenario["work_orders"])
perception_items = perception["items"]

col1, col2, col3 = st.columns(3)
col1.metric("设施数量", len(facilities))
col2.metric("工单数量", len(work_orders))
col3.metric("计划窗口", "48 小时")

tab1, tab2, tab3, tab4 = st.tabs(["场景总览", "工单列表", "证据融合", "协同排程"])

with tab1:
    st.subheader("设施清单")
    st.dataframe(facilities, width="stretch")

    st.subheader("时间范围")
    st.json(scenario["time_horizon"])

with tab2:
    st.subheader("养护工单")
    st.dataframe(work_orders, width="stretch")

with tab3:
    severity_labels = {
        "minor": "轻微",
        "medium": "中等",
        "severe": "严重",
    }
    source_labels = {
        "vision": "视觉",
        "vibration": "振动",
        "text": "维修文本",
    }

    summary_rows = []
    for item in perception_items:
        evidence_by_source = {
            evidence["source"]: evidence for evidence in item["evidence"]
        }
        summary_rows.append(
            {
                "工单": item["defect_id"],
                "设施": item["facility_id"],
                "融合严重度": severity_labels[get_top_severity(item["severity_distribution"])],
                "融合置信度（%）": round(item["confidence"] * 100),
                "视觉": severity_labels[evidence_by_source["vision"]["severity"]],
                "振动": severity_labels[evidence_by_source["vibration"]["severity"]],
                "维修文本": severity_labels[evidence_by_source["text"]["severity"]],
                "存在冲突": "是" if item["conflict_flag"] else "否",
                "需要复核": "是" if item["needs_review"] else "否",
            }
        )

    summary = pd.DataFrame(summary_rows)
    high_risk_count = sum(
        get_top_severity(item["severity_distribution"]) == "severe"
        for item in perception_items
    )
    conflict_count = sum(item["conflict_flag"] for item in perception_items)

    metric1, metric2 = st.columns(2)
    metric1.metric("融合后严重工单", high_risk_count)
    metric2.metric("证据冲突工单", conflict_count)

    st.subheader("三源融合结果")
    st.dataframe(
        summary,
        width="stretch",
        hide_index=True,
        column_config={
            "融合置信度（%）": st.column_config.ProgressColumn(
                "融合置信度（%）",
                min_value=0.0,
                max_value=100.0,
            )
        },
    )

    selected_id = st.selectbox("选择工单查看证据链", summary["工单"])
    selected_item = next(
        item for item in perception_items if item["defect_id"] == selected_id
    )
    selected_evidence = {
        evidence["source"]: evidence for evidence in selected_item["evidence"]
    }

    st.subheader(f"{selected_id} 三源证据")
    evidence_columns = st.columns(3)
    for column, source in zip(evidence_columns, ["vision", "vibration", "text"]):
        evidence = selected_evidence[source]
        with column:
            st.markdown(f"**{source_labels[source]}证据**")
            st.metric(
                "单源判断",
                severity_labels[evidence["severity"]],
                f"置信度 {evidence['confidence']:.0%}",
            )
            st.write(evidence["summary"])

    fused_severity = severity_labels[
        get_top_severity(selected_item["severity_distribution"])
    ]
    st.info(
        f"融合结论：{fused_severity}，置信度 {selected_item['confidence']:.0%}；"
        f"融合方法：{selected_item['fusion_method']}。"
    )
    if selected_item["conflict_flag"]:
        st.warning("三源证据存在明显冲突，建议在排程前安排人工复核。")

with tab4:
    schedule_items = schedule["items"]
    schedule_rows = []
    for item in schedule_items:
        schedule_rows.append(
            {
                "工单": item["order_id"],
                "设施": item["facility_id"],
                "开始时间": item["window_start"],
                "结束时间": item["window_end"],
                "封道方案": item["lane_closure"],
                "预估延误（分钟）": item["estimated_delay_minutes"],
                "最大排队（辆）": item["max_queue_vehicles"],
                "风险指数（%）": round(item["risk_score"] * 100),
            }
        )

    schedule_table = pd.DataFrame(schedule_rows)
    total_delay = schedule_table["预估延误（分钟）"].sum()
    average_delay = total_delay / len(schedule_table)
    max_queue = schedule_table["最大排队（辆）"].max()

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("已排程工单", len(schedule_table))
    metric2.metric("平均预估延误", f"{average_delay:.1f} 分钟")
    metric3.metric("最大排队", f"{max_queue:.0f} 辆")

    st.subheader("跨设施养护窗口")
    timeline_data = pd.DataFrame(schedule_items)
    timeline_data["window_start"] = pd.to_datetime(timeline_data["window_start"])
    timeline_data["window_end"] = pd.to_datetime(timeline_data["window_end"])
    timeline_figure = px.timeline(
        timeline_data,
        x_start="window_start",
        x_end="window_end",
        y="order_id",
        color="facility_id",
        hover_data={
            "lane_closure": True,
            "estimated_delay_minutes": ":.1f",
            "max_queue_vehicles": True,
        },
        labels={
            "order_id": "工单",
            "facility_id": "设施",
            "window_start": "开始时间",
            "window_end": "结束时间",
            "lane_closure": "封道方案",
            "estimated_delay_minutes": "预估延误（分钟）",
            "max_queue_vehicles": "最大排队（辆）",
        },
    )
    timeline_figure.update_yaxes(autorange="reversed")
    timeline_figure.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=20, b=20),
        legend_title_text="设施",
    )
    st.plotly_chart(timeline_figure, width="stretch")

    st.subheader("排程明细与交通影响")
    st.dataframe(
        schedule_table,
        width="stretch",
        hide_index=True,
        column_config={
            "风险指数（%）": st.column_config.ProgressColumn(
                "风险指数（%）",
                min_value=0,
                max_value=100,
            )
        },
    )

    selected_order = st.selectbox(
        "选择工单查看排程解释",
        schedule_table["工单"],
        key="schedule_order",
    )
    selected_schedule = next(
        item for item in schedule_items if item["order_id"] == selected_order
    )

    st.subheader(f"{selected_order} 排程解释")
    st.write(selected_schedule["explanation"])
    st.markdown("**规则检查**")
    for rule in selected_schedule["rule_checks"]:
        st.write(f"- {rule}")
    st.caption("证据引用：" + "、".join(selected_schedule["evidence_refs"]))
