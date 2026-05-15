"""
Streamlit Real-Time Dashboard
===============================
Interactive visualization of crowd density, risk fields,
flow patterns, and alert management.
"""

import time
import numpy as np
import requests
import cv2
from typing import Optional, Dict, Any
import plotly.graph_objects as go
import plotly.express as px

def create_dashboard():
    try:
        import streamlit as st
    except ImportError:
        print("Streamlit not installed — pip install streamlit plotly")
        return

    # ─── Page Config ──────────────────────────────────────────
    st.set_page_config(
        page_title="Crowd Risk Intelligence",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ─── Session State Initialization ─────────────────────────
    # Only fetch config from backend once, on first load
    if "config_loaded" not in st.session_state:
        st.session_state.config_loaded = True
        st.session_state.alpha = 0.35
        st.session_state.beta = 0.25
        st.session_state.gamma = 0.25
        st.session_state.delta = 0.15
    if "auto_refresh" not in st.session_state:
        st.session_state.auto_refresh = False

    # ─── Sidebar ──────────────────────────────────────────────
    with st.sidebar:
        st.title("🧠 Operational Control")
        st.markdown("---")
        
        theme = st.selectbox("Select Theme", ["Light", "Dark", "Cyberpunk"], index=1)
        api_url = st.text_input("Backend API URL", "http://localhost:8000")
        
        st.subheader("📹 Camera Controls")
        source_type = st.selectbox("Select Monitoring Zone / Camera", ["Video File", "Image File", "RTSP Stream"])

        new_source = None
        if source_type == "RTSP Stream":
            rtsp_url = st.text_input("RTSP URL", "rtsp://camera1.local/stream")
            new_source = rtsp_url
        elif source_type == "Video File":
            uploaded = st.file_uploader("Upload Video", type=["mp4", "avi", "mkv"])
            if uploaded is not None:
                import tempfile
                import os
                temp_path = os.path.join(tempfile.gettempdir(), "temp_video.mp4")
                with open(temp_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                new_source = temp_path
        elif source_type == "Image File":
            uploaded = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                import tempfile
                import os
                temp_path = os.path.join(tempfile.gettempdir(), "temp_image.jpg")
                with open(temp_path, "wb") as f:
                    f.write(uploaded.getbuffer())
                new_source = temp_path

        if st.button("Apply Source") and new_source:
            try:
                requests.post(f"{api_url}/api/v1/source", json={"source": new_source}, timeout=2)
                st.success(f"Source changed to {source_type}")
            except Exception as e:
                st.error("Failed to change source")

        st.markdown("---")
        
        st.subheader("⚙️ Risk Thresholds")

        alpha = st.slider("Density Sensitivity (α)", 0.0, 1.0, st.session_state.alpha, 0.05, key="slider_alpha")
        beta = st.slider("Stagnation Sensitivity (β)", 0.0, 1.0, st.session_state.beta, 0.05, key="slider_beta")
        gamma = st.slider("Compression Sensitivity (γ)", 0.0, 1.0, st.session_state.gamma, 0.05, key="slider_gamma")
        delta = st.slider("Turbulence Sensitivity (δ)", 0.0, 1.0, st.session_state.delta, 0.05, key="slider_delta")
        
        if st.button("Update Thresholds"):
            try:
                requests.post(f"{api_url}/api/v1/config", json={
                    "alpha": alpha, "beta": beta, "gamma": gamma, "delta": delta
                }, timeout=2)
                # Save to session state so they persist
                st.session_state.alpha = alpha
                st.session_state.beta = beta
                st.session_state.gamma = gamma
                st.session_state.delta = delta
                st.success("Config updated")
            except Exception as e:
                st.error("Failed to update config")
                
        st.markdown("---")
        st.subheader("👁️ Visualization Mode")
        viz_mode = st.selectbox("View", ["Surveillance & Heatmap", "Segmentation View", "Graph View"])

    # ─── Custom CSS & Theming ─────────────────────────────────
    if theme == "Light":
        bg_color, text_color, card_bg, border_color = "#f0f2f6", "#000000", "#ffffff", "#e6e6e6"
        accent_color = "#0066cc"
    elif theme == "Cyberpunk":
        bg_color, text_color, card_bg, border_color = "#000000", "#00ff00", "#111111", "#ff00ff"
        accent_color = "#00ffff"
    else: # Dark
        bg_color, text_color, card_bg, border_color = "#0e1117", "#ffffff", "#1e1e2e", "#333"
        accent_color = "#00d4ff"

    st.markdown(f"""
    <style>
    .stApp {{ background-color: {bg_color}; color: {text_color}; }}
    .risk-critical {{ background: linear-gradient(135deg, #ff4444, #cc0000); padding: 20px; border-radius: 12px; color: white; text-align: center; font-weight: bold; font-size: 1.2em; }}
    .risk-high {{ background: linear-gradient(135deg, #ff8800, #cc6600); padding: 20px; border-radius: 12px; color: white; text-align: center; font-weight: bold; font-size: 1.2em; }}
    .risk-medium {{ background: linear-gradient(135deg, #ffcc00, #cc9900); padding: 20px; border-radius: 12px; color: black; text-align: center; font-weight: bold; font-size: 1.2em; }}
    .risk-safe {{ background: linear-gradient(135deg, #00cc66, #009944); padding: 20px; border-radius: 12px; color: white; text-align: center; font-weight: bold; font-size: 1.2em; }}
    .metric-card {{ background: {card_bg}; padding: 16px; border-radius: 10px; text-align: center; border: 1px solid {border_color}; margin-bottom: 10px; }}
    .metric-value {{ font-size: 2.2em; font-weight: bold; color: {accent_color}; }}
    .metric-label {{ font-size: 0.9em; color: {text_color}; opacity: 0.8; margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }}
    .alert-card {{ background: rgba(255, 68, 68, 0.2); padding: 15px; border-left: 4px solid #ff4444; border-radius: 5px; margin-bottom: 10px; }}
    </style>
    """, unsafe_allow_html=True)

    # ─── Main Content ─────────────────────────────────────────
    st.title("⚡ Crowd Risk Intelligence Dashboard")
    st.markdown("Real-time intelligent monitoring for predictive crowd safety management.")

    # Fetch data from API
    risk_data = {"overall_risk": 0.0, "risk_level": "SAFE"}
    heatmap_data = None
    stats_data = {"fps": 0.0}
    metrics_data = {}
    prediction_data = {}
    alerts_data = {"active_alerts": []}
    
    try:
        risk_res = requests.get(f"{api_url}/api/v1/risk", timeout=1)
        if risk_res.status_code == 200: risk_data = risk_res.json()
            
        hm_res = requests.get(f"{api_url}/api/v1/risk/heatmap", timeout=1)
        if hm_res.status_code == 200: heatmap_data = hm_res.json()
            
        stats_res = requests.get(f"{api_url}/api/v1/stats", timeout=1)
        if stats_res.status_code == 200: stats_data = stats_res.json()
            
        metrics_res = requests.get(f"{api_url}/api/v1/metrics", timeout=1)
        if metrics_res.status_code == 200: metrics_data = metrics_res.json()
        
        pred_res = requests.get(f"{api_url}/api/v1/prediction", timeout=1)
        if pred_res.status_code == 200: prediction_data = pred_res.json()
        
        alerts_res = requests.get(f"{api_url}/api/v1/alerts", timeout=1)
        if alerts_res.status_code == 200: alerts_data = alerts_res.json()
    except Exception as e:
        st.error(f"Could not connect to backend at {api_url}. Make sure main.py is running with --api flag.")

    # ─── Top Metrics Row ──────────────────────────────────────
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    # All values sourced directly from model inference via API
    total_count = metrics_data.get("estimated_count", metrics_data.get("detections", 0))
    if isinstance(total_count, (float, np.floating)): total_count = int(total_count)
    
    avg_velocity = metrics_data.get("mean_velocity", 0.0)
    fps = stats_data.get("fps", 0.0)
    overall_risk = risk_data.get("overall_risk", 0.0) * 100
    max_risk = risk_data.get("max_risk", 0.0) * 100
    alert_freq = len(alerts_data.get("active_alerts", []))
    processing_ms = metrics_data.get("processing_time_ms", 0.0)
    
    level = risk_data.get("risk_level", "SAFE").upper()
    
    # Override status if there are unacknowledged high-severity alerts
    if alerts_data.get("active_alerts"):
        severities = {"SAFE": 0, "LOW": 1, "INFO": 1, "MEDIUM": 2, "WARNING": 3, "HIGH": 4, "CRITICAL": 5, "EMERGENCY": 6}
        current_sev = severities.get(level, 0)
        
        # Find the highest severity among unacknowledged alerts
        max_alert_level = level
        max_alert_sev = current_sev
        
        for alert in alerts_data.get("active_alerts"):
            alert_sev_str = alert.get("severity", "WARNING").upper()
            alert_sev_val = severities.get(alert_sev_str, 3)
            if alert_sev_val > max_alert_sev:
                max_alert_sev = alert_sev_val
                max_alert_level = alert_sev_str
                
        # If alerts are worse than current frame, the dashboard status should reflect the alert
        if max_alert_sev > current_sev:
            level = max_alert_level

    if level in ["SAFE", "LOW", "INFO"]: color, risk_class = "#00cc66", "risk-safe"
    elif level in ["MEDIUM", "WARNING"]: color, risk_class = "#ffcc00", "risk-medium"
    elif level == "HIGH": color, risk_class = "#ff8800", "risk-high"
    else: color, risk_class = "#ff4444", "risk-critical"

    with col1:
        st.markdown(f'<div class="{risk_class}">STATUS: {level}</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_count}</div><div class="metric-label">Total Count (Model)</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{overall_risk:.1f}%</div><div class="metric-label">Risk Score (α·D+β·V⁻¹+γ·C+δ·σθ)</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_velocity:.2f}</div><div class="metric-label">Avg Velocity (Optical Flow)</div></div>', unsafe_allow_html=True)
    with col5:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{alert_freq}</div><div class="metric-label">Active Alerts</div></div>', unsafe_allow_html=True)
    with col6:
        st.markdown(f'<div class="metric-card"><div class="metric-value">{fps:.1f}</div><div class="metric-label">Pipeline FPS</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ─── Live Video & Heatmap Row ─────────────────────────────
    st.subheader("📹 Live Surveillance & Density Overlay")
    vid_col1, vid_col2 = st.columns(2)

    with vid_col1:
        st.markdown("**Live Video Feed**")
        try:
            frame_res = requests.get(f"{api_url}/api/v1/frame", timeout=1)
            if frame_res.status_code == 200:
                st.image(frame_res.content, use_container_width=True, channels="RGB")
            else:
                st.info("Waiting for video feed...")
        except:
            st.info("Waiting for video feed...")

    with vid_col2:
        st.markdown("**Crowd Density Heatmap Overlay**")
        if heatmap_data and "risk_field" in heatmap_data:
            risk_grid = np.array(heatmap_data["risk_field"])
            fig = go.Figure(data=go.Heatmap(
                z=risk_grid,
                colorscale='Jet',
                showscale=True,
                zmin=0, zmax=1
            ))
            fig.update_layout(
                margin=dict(t=0, b=0, l=0, r=0),
                height=350,
                xaxis=dict(showgrid=False, zeroline=False, visible=False),
                yaxis=dict(showgrid=False, zeroline=False, visible=False, autorange='reversed'),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Waiting for heatmap data...")

    st.markdown("---")

    # ─── Predictive Risk & Forecasting Row ────────────────────
    pred_col1, pred_col2 = st.columns(2)

    with pred_col1:
        st.subheader("🔮 Predictive Risk Visualization")
        st.markdown("Dynamic risk field showing elevated congestion, directional conflict, and compression probabilities.")
        
        if heatmap_data and "risk_field" in heatmap_data:
            # We can show a contour plot for the risk visualization
            risk_grid = np.array(heatmap_data["risk_field"])
            fig2 = go.Figure(data=go.Contour(
                z=risk_grid,
                colorscale='Inferno',
                contours=dict(showlabels=True, labelfont=dict(size=12, color='white')),
            ))
            # Add markers for hotspots
            hotspots = risk_data.get("hotspots", [])
            if hotspots:
                try:
                    hx = [h.get("col", 0) if isinstance(h, dict) else h[1] for h in hotspots]
                    hy = [h.get("row", 0) if isinstance(h, dict) else h[0] for h in hotspots]
                    fig2.add_trace(go.Scatter(
                        x=hx, y=hy, mode='markers',
                        marker=dict(symbol='x', color='white', size=10, line=dict(width=2)),
                        name='Warning Indicators'
                    ))
                except Exception as e:
                    st.warning(f"Could not render hotspots: {e}")
            fig2.update_layout(
                margin=dict(t=0, b=0, l=0, r=0), height=300,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Waiting for risk field data...")

    with pred_col2:
        st.subheader("⏱️ Future Crowd Forecasting (30s - 1m)")
        st.markdown("Predicts upcoming crowd conditions and trends.")
        
        if "risk_trend" in prediction_data:
            trend = prediction_data.get("risk_trend", "stable").upper()
            ttc = prediction_data.get("time_to_critical")
            peak = prediction_data.get("peak_risk", 0.0) * 100
            
            trend_color = "red" if trend == "INCREASING" else ("green" if trend == "DECREASING" else "orange")
            st.markdown(f"**Forecast Trend:** <span style='color:{trend_color}; font-weight:bold;'>{trend}</span>", unsafe_allow_html=True)
            st.markdown(f"**Predicted Peak Risk:** {peak:.1f}%")
            if ttc is not None:
                st.markdown(f"**Estimated Time to Critical:** {ttc:.1f} frames")
            else:
                st.markdown("**Estimated Time to Critical:** N/A (Stable)")
                
            # Line chart for prediction
            mean_risks = prediction_data.get("mean_risks", [])
            if mean_risks:
                fig3 = go.Figure(data=go.Scatter(y=mean_risks, mode='lines+markers', line=dict(color='cyan')))
                fig3.update_layout(
                    title="Forecasted Risk Trajectory",
                    xaxis_title="Time Steps Ahead",
                    yaxis_title="Mean Risk Score",
                    margin=dict(t=30, b=0, l=0, r=0), height=200,
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
                )
                st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Gathering historical data for forecasting...")

    st.markdown("---")

    # ─── Movement Flow & Alerts Row ───────────────────────────
    flow_col, alert_col = st.columns([3, 2])

    with flow_col:
        st.subheader("🌊 Movement Flow Visualization")
        st.markdown("Directional mapping of crowd motion and velocity vectors from optical flow analysis.")
        # Fetch real flow data from backend
        flow_viz_data = None
        try:
            flow_res = requests.get(f"{api_url}/api/v1/flow", timeout=1)
            if flow_res.status_code == 200:
                flow_viz_data = flow_res.json()
        except Exception:
            pass

        if flow_viz_data and "velocity_grid" in flow_viz_data:
            vel_grid = np.array(flow_viz_data["velocity_grid"])
            dir_var_grid = np.array(flow_viz_data.get("direction_variance_grid", np.zeros_like(vel_grid)))
            # Use real velocity and direction data for cone visualization
            rows, cols = vel_grid.shape
            dy, dx = np.gradient(vel_grid)
            fig4 = go.Figure(data=go.Cone(
                x=np.tile(np.arange(cols), rows),
                y=np.repeat(np.arange(rows), cols),
                z=vel_grid.flatten(),
                u=dx.flatten(),
                v=dy.flatten(),
                w=np.zeros(rows * cols),
                colorscale='Blues',
                sizemode="absolute",
                sizeref=0.5
            ))
            fig4.update_layout(
                margin=dict(t=0, b=0, l=0, r=0), height=300,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig4, use_container_width=True)
        elif heatmap_data and "risk_field" in heatmap_data:
            # Fallback: derive visualization from risk field if flow data is not yet available
            risk_grid = np.array(heatmap_data["risk_field"])
            rows, cols = risk_grid.shape
            dy, dx = np.gradient(risk_grid)
            fig4 = go.Figure(data=go.Cone(
                x=np.tile(np.arange(cols), rows),
                y=np.repeat(np.arange(rows), cols),
                z=risk_grid.flatten(),
                u=dx.flatten(),
                v=dy.flatten(),
                w=np.zeros(rows * cols),
                colorscale='Blues',
                sizemode="absolute",
                sizeref=0.5
            ))
            fig4.update_layout(
                margin=dict(t=0, b=0, l=0, r=0), height=300,
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("Waiting for flow data...")

        # ─── Risk Component Breakdown (from model) ────────────
        st.markdown("---")
        st.subheader("📊 Risk Component Breakdown")
        try:
            comp_res = requests.get(f"{api_url}/api/v1/risk/components", timeout=1)
            if comp_res.status_code == 200:
                components = comp_res.json().get("components", {})
                if components:
                    comp_names = []
                    comp_means = []
                    comp_maxes = []
                    label_map = {
                        "density": "Density (D)",
                        "stagnation": "Stagnation (V⁻¹)",
                        "compression": "Compression (C)",
                        "turbulence": "Turbulence (σθ)",
                    }
                    for name, vals in components.items():
                        comp_names.append(label_map.get(name, name))
                        comp_means.append(vals.get("mean", 0.0))
                        comp_maxes.append(vals.get("max", 0.0))
                    fig5 = go.Figure(data=[
                        go.Bar(name='Mean', x=comp_names, y=comp_means, marker_color='#00d4ff'),
                        go.Bar(name='Max', x=comp_names, y=comp_maxes, marker_color='#ff4444'),
                    ])
                    fig5.update_layout(
                        barmode='group', height=250,
                        margin=dict(t=20, b=0, l=0, r=0),
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    )
                    st.plotly_chart(fig5, use_container_width=True)
                else:
                    st.info("Waiting for component data...")
            else:
                st.info("Waiting for component data...")
        except Exception:
            st.info("Waiting for risk component data...")

    with alert_col:
        st.subheader("🚨 Alerts & Escalations")
        active_alerts = alerts_data.get("active_alerts", [])
        if active_alerts:
            # Sort by severity then timestamp
            severities_map = {"SAFE": 0, "LOW": 1, "INFO": 1, "MEDIUM": 2, "WARNING": 3, "HIGH": 4, "CRITICAL": 5, "EMERGENCY": 6}
            active_alerts.sort(key=lambda x: (severities_map.get(x.get("severity", "WARNING").upper(), 3), x.get("timestamp", 0)), reverse=True)
            
            top_alert = active_alerts[0]
            level = top_alert.get("severity", "WARNING").upper()
            msg = top_alert.get("message", "High Congestion Detected")
            
            # Format raw timestamp to human-readable time
            raw_time = top_alert.get("timestamp", "")
            try:
                import datetime
                time_str = datetime.datetime.fromtimestamp(float(raw_time)).strftime('%Y-%m-%d %H:%M:%S')
            except:
                time_str = str(raw_time)

            st.markdown(f"""
            <div class="alert-card">
                <strong>{level}</strong>: {msg}<br>
                <small>Time: {time_str}</small>
            </div>
            """, unsafe_allow_html=True)
            
            if len(active_alerts) > 1:
                st.warning(f"+ {len(active_alerts) - 1} other unacknowledged alerts in queue")

            if st.button("Acknowledge All Alerts", key="ack_all_btn", use_container_width=True):
                requests.post(f"{api_url}/api/v1/alerts/acknowledge_all")
                st.rerun()
        else:
            st.success("No active alerts. Operational conditions are normal.")
            
        st.markdown("---")
        st.markdown("**Historical Activity**")
        try:
            hist_res = requests.get(f"{api_url}/api/v1/alerts/history?limit=5", timeout=1)
            if hist_res.status_code == 200:
                history = hist_res.json().get("history", [])
                for h in history:
                    st.text(f"• {h.get('timestamp')[:19]} - {h.get('level')} ({h.get('status')})")
        except:
            pass

    # ─── Refresh Controls (bottom of page) ────────────────────
    st.markdown("---")
    ref_col1, ref_col2, ref_col3 = st.columns([1, 1, 3])
    with ref_col1:
        if st.button("🔄 Refresh Now"):
            st.rerun()
    with ref_col2:
        auto = st.checkbox("Auto-refresh (5s)", value=st.session_state.auto_refresh, key="auto_ref_cb")
        st.session_state.auto_refresh = auto

    if st.session_state.auto_refresh:
        time.sleep(5.0)
        st.rerun()

if __name__ == "__main__":
    create_dashboard()
