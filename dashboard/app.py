
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import sys
import time
from html import escape

st.set_page_config(
    page_title="AutoPulse AI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

DATA_FILE = os.path.join(
    BACKEND_DIR,
    "vehicle_data.json"
)

from anomaly_detection import (
    detect_anomalies,
    calculate_health_score,
    get_vehicle_status,
    get_recommendations
)

from prediction_model import predict_vehicle_risk


st.markdown("""
<style>
.stApp {
    background: #0b0f19;
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263247;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 750 !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1b2639, #151e2e);
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #2b3b55;
}

[data-testid="stMetricLabel"] {
    color: #a8b7cc !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
    font-weight: 700;
}

div[data-baseweb="select"] > div {
    background-color: #1b2639;
    border-color: #34445e;
    border-radius: 9px;
}

hr {
    border-color: #293449;
}

.alert-box {
    background: #241b25;
    border: 1px solid #6b303b;
    border-left: 5px solid #ff4d5a;
    padding: 17px;
    border-radius: 11px;
    margin-bottom: 12px;
}

.warning-box {
    background: #292419;
    border: 1px solid #705329;
    border-left: 5px solid #f59e0b;
    padding: 17px;
    border-radius: 11px;
    margin-bottom: 12px;
}

.healthy-box {
    background: #142a25;
    border: 1px solid #28634b;
    border-left: 5px solid #22c55e;
    padding: 17px;
    border-radius: 11px;
    margin-bottom: 12px;
}

.recommendation-box {
    background: #19263a;
    border: 1px solid #304765;
    padding: 16px;
    border-radius: 10px;
    margin-bottom: 10px;
    color: #dbeafe;
}

.prediction-box {
    background: linear-gradient(145deg, #192a43, #131e30);
    border: 1px solid #365579;
    border-left: 5px solid #38bdf8;
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #293449;
    border-radius: 10px;
}

.stDownloadButton button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stDownloadButton button:hover {
    background: #1d4ed8;
    color: white;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)


def load_data():

    if not os.path.exists(DATA_FILE):
        return []

    try:
        with open(DATA_FILE, "r") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def safe_number(value, default=0):

    try:
        number = float(value)

        if pd.isna(number):
            return default

        return number

    except (ValueError, TypeError):
        return default


def analyze_event(event):

    alerts = detect_anomalies(event)

    health = calculate_health_score(alerts)

    status = get_vehicle_status(
        health,
        alerts
    )

    recommendations = get_recommendations(alerts)

    return {
        "alerts": alerts,
        "health": health,
        "status": status,
        "recommendations": recommendations
    }


def get_health_color(score):

    if score >= 80:
        return "#22c55e"

    elif score >= 50:
        return "#f59e0b"

    return "#ff4d5a"


def get_risk_color(level):

    if level == "HIGH":
        return "#ff4d5a"

    elif level == "MEDIUM":
        return "#f59e0b"

    elif level == "LOW":
        return "#22c55e"

    return "#94a3b8"


def get_latest_per_vehicle(df):

    if "vehicle_id" not in df.columns:
        return df.tail(1)

    return df.drop_duplicates(
        subset=["vehicle_id"],
        keep="last"
    )


def style_chart(fig, height=350):

    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#141b28",
        font=dict(
            color="#e2e8f0",
            family="Arial"
        ),
        margin=dict(
            l=35,
            r=25,
            t=55,
            b=40
        ),
        hovermode="x unified"
    )

    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#293449")

    return fig


def get_prediction(event, history):

    try:

        return predict_vehicle_risk(
            event,
            history=history
        )

    except Exception as error:

        st.error(
            f"AI prediction failed: {error}"
        )

        return {
            "vehicle_id": event.get("vehicle_id"),
            "status": "ERROR",
            "risk_score": None,
            "risk_level": "UNKNOWN",
            "is_anomaly": None,
            "prediction": str(error),
            "training_samples": 0
        }


def display_prediction(result):

    status = result.get(
        "status",
        "UNKNOWN"
    )

    score = result.get("risk_score")
    risk_level = result.get(
        "risk_level",
        "UNKNOWN"
    )

    is_anomaly = result.get(
        "is_anomaly"
    )

    prediction_message = result.get(
        "prediction",
        "No prediction available."
    )

    samples = result.get(
        "training_samples",
        0
    )

    st.subheader("🧠 AI Predictive Maintenance")

    if status != "MODEL READY":

        st.warning(
            f"AI Model Status: {status}"
        )

        st.info(prediction_message)

        st.metric(
            "Available Training Samples",
            samples
        )

        st.progress(
            min(samples / 30, 1.0)
        )

        if samples < 30:

            st.caption(
                f"{30 - samples} more valid historical "
                "records are required."
            )

        return

    risk_color = get_risk_color(risk_level)

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Anomaly Risk Score",
            f"{score}/100"
        )

    with col2:

        st.markdown(
            f"""
            <div style="
                background:#1b2639;
                padding:17px;
                border-radius:12px;
                border:1px solid #34445e;
                min-height:110px;
            ">
                <div style="color:#a8b7cc;font-size:14px;">
                    Risk Level
                </div>
                <div style="
                    color:{risk_color};
                    font-size:27px;
                    font-weight:750;
                    margin-top:8px;
                ">
                    {escape(str(risk_level))}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        if is_anomaly is True:
            anomaly_text = "ANOMALY"
            anomaly_color = "#ff4d5a"

        elif is_anomaly is False:
            anomaly_text = "NORMAL PATTERN"
            anomaly_color = "#22c55e"

        else:
            anomaly_text = "UNKNOWN"
            anomaly_color = "#94a3b8"

        st.markdown(
            f"""
            <div style="
                background:#1b2639;
                padding:17px;
                border-radius:12px;
                border:1px solid #34445e;
                min-height:110px;
            ">
                <div style="color:#a8b7cc;font-size:14px;">
                    Model Detection
                </div>
                <div style="
                    color:{anomaly_color};
                    font-size:22px;
                    font-weight:750;
                    margin-top:8px;
                ">
                    {anomaly_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.caption(
        f"Model Status: {status} | "
        f"Training Samples: {samples}"
    )

    st.progress(
        max(0, min(100, safe_number(score))) / 100
    )

    st.markdown(
        f"""
        <div class="prediction-box">
            <strong>🤖 AI Analysis Result</strong>
            <p>{escape(str(prediction_message))}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    gauge_col1, gauge_col2 = st.columns([1, 1])

    with gauge_col1:

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=safe_number(score),
                title={
                    "text": "Relative Anomaly Risk",
                    "font": {"color": "#e2e8f0"}
                },
                number={
                    "suffix": " / 100",
                    "font": {
                        "color": "white",
                        "size": 38
                    }
                },
                gauge={
                    "axis": {
                        "range": [0, 100],
                        "tickcolor": "white"
                    },
                    "bar": {
                        "color": risk_color
                    },
                    "bgcolor": "#1b2639",
                    "bordercolor": "#34445e",
                    "steps": [
                        {
                            "range": [0, 70],
                            "color": "#194a35"
                        },
                        {
                            "range": [70, 90],
                            "color": "#594820"
                        },
                        {
                            "range": [90, 100],
                            "color": "#542727"
                        }
                    ]
                }
            )
        )

        fig.update_layout(
            height=260,
            paper_bgcolor="#0b0f19",
            font_color="white",
            margin=dict(
                l=25,
                r=25,
                t=45,
                b=10
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="prediction_gauge"
        )

    with gauge_col2:

        st.markdown("#### Model Interpretation")

        st.markdown(
            """
            | Risk Score | Interpretation |
            |---|---|
            | 0–69 | Lower relative anomaly risk |
            | 70–89 | Medium relative anomaly risk |
            | 90–100 | Higher relative anomaly risk |
            """
        )

        st.info(
            "The risk score is a relative percentile "
            "of historical Isolation Forest scores. "
            "It is not a failure probability. "
            "The anomaly flag is a separate model output."
        )


st.title("🚗 AutoPulse AI")

st.caption(
    "Real-Time Vehicle Predictive Maintenance System"
)

st.divider()

st.sidebar.title("⚙️ Dashboard Settings")

auto_refresh = st.sidebar.checkbox(
    "Enable Auto Refresh",
    value=True
)

refresh_rate = st.sidebar.selectbox(
    "Refresh Interval (seconds)",
    [2, 5, 10, 30],
    index=1
)

st.sidebar.divider()

st.sidebar.subheader("🚘 Fleet Monitoring")

st.sidebar.markdown("""
<div style="
    background:#1b2639;
    padding:15px;
    border-radius:10px;
    color:#b9d3f5;
    font-size:14px;
    line-height:1.7;
">
    Monitor vehicle health, detect anomalies
    and receive intelligent maintenance
    recommendations.
</div>
""", unsafe_allow_html=True)


records = load_data()

if not records:

    st.warning(
        "No vehicle data available. "
        "Start your Kafka consumer and publish a vehicle event."
    )

else:

    df = pd.DataFrame(records)

    if "vehicle_id" in df.columns:

        df = df.dropna(
            subset=["vehicle_id"]
        )

    if df.empty:

        st.warning(
            "No valid vehicle records found."
        )

    else:

        sensor_columns = [
            "engine_temperature",
            "vibration",
            "rpm",
            "battery_voltage",
            "speed",
            "fuel_level"
        ]

        for column in sensor_columns:

            if column in df.columns:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

        latest_records = get_latest_per_vehicle(df)

        vehicle_ids = sorted(
            df["vehicle_id"].astype(str).unique().tolist()
        )

        st.sidebar.subheader("🔍 Select Vehicle")

        selected_vehicle = st.sidebar.selectbox(
            "Vehicle",
            ["All Vehicles"] + vehicle_ids
        )

        if selected_vehicle == "All Vehicles":

            view_df = df.copy()

        else:

            view_df = df[
                df["vehicle_id"].astype(str) == selected_vehicle
            ].copy()

        latest = view_df.iloc[-1]

        event = latest.to_dict()

        analysis = analyze_event(event)

        alerts = analysis["alerts"]
        health_score = analysis["health"]
        vehicle_status = analysis["status"]
        recommendations = analysis["recommendations"]

        # Live vehicle metrics

        st.subheader("📊 Live Vehicle Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Engine Temperature",
            f"{safe_number(latest.get('engine_temperature')):g} °C"
        )

        col2.metric(
            "Vibration",
            f"{safe_number(latest.get('vibration')):g}"
        )

        col3.metric(
            "Engine RPM",
            f"{safe_number(latest.get('rpm')):,.0f}"
        )

        col4.metric(
            "Fuel Level",
            f"{safe_number(latest.get('fuel_level')):g} %"
        )

        st.divider()

        # Vehicle health

        st.subheader("❤️ Vehicle Health Monitoring")

        health_col1, health_col2 = st.columns([1, 2])

        with health_col1:

            st.metric(
                "Vehicle Health Score",
                f"{health_score}/100"
            )

            st.progress(
                max(
                    0,
                    min(100, safe_number(health_score))
                ) / 100
            )

            if vehicle_status == "CRITICAL":

                st.error("🔴 CRITICAL CONDITION")

            elif vehicle_status == "NEEDS ATTENTION":

                st.warning("🟠 NEEDS ATTENTION")

            else:

                st.success("🟢 VEHICLE HEALTHY")

        with health_col2:

            gauge_color = get_health_color(
                safe_number(health_score)
            )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=safe_number(health_score),
                    title={
                        "text": "Overall Vehicle Health",
                        "font": {"color": "#e2e8f0"}
                    },
                    number={
                        "suffix": " / 100",
                        "font": {
                            "color": "white",
                            "size": 45
                        }
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickcolor": "white"
                        },
                        "bar": {
                            "color": gauge_color
                        },
                        "bgcolor": "#1b2639",
                        "borderwidth": 1,
                        "bordercolor": "#34445e",
                        "steps": [
                            {
                                "range": [0, 50],
                                "color": "#542727"
                            },
                            {
                                "range": [50, 80],
                                "color": "#594820"
                            },
                            {
                                "range": [80, 100],
                                "color": "#194a35"
                            }
                        ]
                    }
                )
            )

            fig.update_layout(
                height=280,
                paper_bgcolor="#0b0f19",
                font_color="white",
                margin=dict(
                    l=25,
                    r=25,
                    t=45,
                    b=10
                )
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="health_gauge"
            )

        st.divider()

        # AI prediction

        prediction_result = get_prediction(
            event,
            records
        )

        display_prediction(
            prediction_result
        )

        st.divider()

        # Fleet comparison

        st.subheader("🚘 Fleet Vehicle Comparison")

        comparison_rows = []

        for _, row in latest_records.iterrows():

            vehicle_event = row.to_dict()

            vehicle_analysis = analyze_event(
                vehicle_event
            )

            comparison_rows.append({
                "Vehicle ID": vehicle_event.get(
                    "vehicle_id", "Unknown"
                ),
                "Temperature (°C)": vehicle_event.get(
                    "engine_temperature"
                ),
                "Vibration": vehicle_event.get(
                    "vibration"
                ),
                "RPM": vehicle_event.get("rpm"),
                "Battery (V)": vehicle_event.get(
                    "battery_voltage"
                ),
                "Fuel (%)": vehicle_event.get("fuel_level"),
                "Health Score": vehicle_analysis["health"],
                "Status": vehicle_analysis["status"]
            })

        comparison_df = pd.DataFrame(
            comparison_rows
        )

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Fleet Report",
            data=comparison_df.to_csv(index=False),
            file_name="autopulse_fleet_report.csv",
            mime="text/csv"
        )

        st.divider()

        # Vehicle information

        st.subheader("🚗 Vehicle Information")

        info1, info2, info3 = st.columns(3)

        info1.metric(
            "Vehicle ID",
            str(latest.get("vehicle_id", "Unknown"))
        )

        info2.metric(
            "Battery Voltage",
            f"{safe_number(latest.get('battery_voltage')):g} V"
        )

        info3.metric(
            "Vehicle Speed",
            f"{safe_number(latest.get('speed')):g} km/h"
        )

        st.divider()

        # Anomaly alerts

        st.subheader("🚨 AI Anomaly Alerts")

        critical_count = sum(
            1 for alert in alerts
            if alert["severity"] == "CRITICAL"
        )

        warning_count = sum(
            1 for alert in alerts
            if alert["severity"] == "WARNING"
        )

        alert_col1, alert_col2, alert_col3 = st.columns(3)

        alert_col1.metric(
            "Total Alerts",
            len(alerts)
        )

        alert_col2.metric(
            "Critical Alerts",
            critical_count
        )

        alert_col3.metric(
            "Warning Alerts",
            warning_count
        )

        if alerts:

            for alert in alerts:

                sensor = escape(str(alert["sensor"]))
                message = escape(str(alert["message"]))
                severity = escape(str(alert["severity"]))
                value = escape(str(alert["value"]))

                if alert["severity"] == "CRITICAL":

                    st.markdown(
                        f"""
                        <div class="alert-box">
                            <strong>
                                🔴 CRITICAL - {sensor}
                            </strong>
                            <p>{message}</p>
                            <small>Sensor Value: {value}</small>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                else:

                    st.markdown(
                        f"""
                        <div class="warning-box">
                            <strong>
                                🟠 WARNING - {sensor}
                            </strong>
                            <p>{message}</p>
                            <small>Sensor Value: {value}</small>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        else:

            st.markdown(
                """
                <div class="healthy-box">
                    <strong>🟢 All Systems Normal</strong>
                    <p>No abnormal vehicle conditions detected.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.divider()

        # Anomaly history

        st.subheader("📜 Vehicle Anomaly History")

        anomaly_history = []

        for _, row in view_df.iterrows():

            historical_event = row.to_dict()

            historical_alerts = detect_anomalies(
                historical_event
            )

            for alert in historical_alerts:

                anomaly_history.append({
                    "Vehicle ID": historical_event.get(
                        "vehicle_id", "Unknown"
                    ),
                    "Timestamp": historical_event.get(
                        "timestamp",
                        historical_event.get(
                            "received_at", "N/A"
                        )
                    ),
                    "Sensor": alert["sensor"],
                    "Severity": alert["severity"],
                    "Value": alert["value"],
                    "Message": alert["message"]
                })

        if anomaly_history:

            anomaly_df = pd.DataFrame(
                anomaly_history
            )

            st.dataframe(
                anomaly_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇️ Download Anomaly Report",
                data=anomaly_df.to_csv(index=False),
                file_name="autopulse_anomaly_report.csv",
                mime="text/csv"
            )

        else:

            st.success(
                "No historical anomalies found."
            )

        st.divider()

        # Maintenance recommendations

        st.subheader("🔧 AI Maintenance Recommendations")

        if recommendations:

            for index, recommendation in enumerate(
                recommendations,
                start=1
            ):

                st.markdown(
                    f"""
                    <div class="recommendation-box">
                        <strong>🛠️ Recommendation {index}</strong>
                        <br><br>
                        {escape(str(recommendation))}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.success(
                "No maintenance recommendations required."
            )

        st.divider()

        # Sensor analytics

        st.subheader("📈 Vehicle Sensor Analytics")

        chart_df = view_df.copy()

        chart_df["Event Number"] = range(
            1,
            len(chart_df) + 1
        )

        chart_settings = [
            (
                "engine_temperature",
                "Engine Temperature",
                "Temperature (°C)"
            ),
            (
                "vibration",
                "Vehicle Vibration",
                "Vibration"
            ),
            (
                "rpm",
                "Engine RPM",
                "RPM"
            ),
            (
                "battery_voltage",
                "Battery Voltage",
                "Voltage (V)"
            )
        ]

        chart_col1, chart_col2 = st.columns(2)

        for index, (column, title, y_label) in enumerate(
            chart_settings
        ):

            target_col = (
                chart_col1 if index % 2 == 0
                else chart_col2
            )

            with target_col:

                if (
                    column in chart_df.columns
                    and chart_df[column].notna().any()
                ):

                    fig = px.line(
                        chart_df,
                        x="Event Number",
                        y=column,
                        markers=True,
                        title=title,
                        labels={
                            "Event Number": "Vehicle Event",
                            column: y_label
                        }
                    )

                    fig.update_traces(
                        line=dict(
                            color="#38bdf8",
                            width=3
                        ),
                        marker=dict(size=8)
                    )

                    fig = style_chart(fig)

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key=f"chart_{column}"
                    )

                else:

                    st.info(
                        f"No {title.lower()} data available."
                    )

        st.divider()

        # Event history

        st.subheader("📋 Vehicle Event History")

        st.dataframe(
            view_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download Vehicle History",
            data=view_df.to_csv(index=False),
            file_name="autopulse_vehicle_history.csv",
            mime="text/csv"
        )

        st.markdown(
            f"""
            <div style="
                color:#64748b;
                font-size:12px;
                text-align:right;
                margin-top:15px;
            ">
                Total Vehicle Records: {len(view_df)}
                | Monitored Vehicles: {df['vehicle_id'].nunique()}
            </div>
            """,
            unsafe_allow_html=True
        )


if auto_refresh:

    time.sleep(refresh_rate)

    st.rerun()
