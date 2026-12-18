"""Streamlit dashboard for AI-Based Smart Garbage Classification & Collection System."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from database import (
    ALERT_THRESHOLD_PERCENT,
    BIN_CAPACITY,
    BLUE_BIN,
    RED_BIN,
    clear_all_logs,
    empty_bins,
    get_bin_fill_levels,
    get_category_counts,
    get_recent_logs,
    get_summary_stats,
    init_db,
    log_scan,
)
from utils import (
    CLASS_DISPLAY_META,
    CLASS_NAMES,
    compute_image_digest,
    get_bin_info,
    load_waste_model,
    predict_waste,
)

st.set_page_config(
    page_title="Smart Garbage Classification & Collection System",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_styles() -> None:
    """Apply clean, theme-aware CSS for KPI cards and bin instruction banners."""
    st.markdown(
        """
        <style>
        .hero-header {
            padding: 1.25rem 1.5rem;
            border-radius: 14px;
            border: 1px solid rgba(128, 128, 128, 0.24);
            background: linear-gradient(
                135deg,
                rgba(37, 99, 235, 0.10) 0%,
                rgba(16, 185, 129, 0.10) 100%
            );
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            line-height: 1.25;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            opacity: 0.85;
            margin: 0;
        }
        .kpi-card {
            padding: 1rem 1.15rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background-color: var(--secondary-background-color);
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.8rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            opacity: 0.72;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            line-height: 1.2;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.82rem;
            opacity: 0.78;
        }
        .bin-card {
            padding: 1.1rem 1.25rem;
            border-radius: 12px;
            margin: 0.75rem 0 1rem 0;
        }
        .bin-card-title {
            font-size: 1.08rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .bin-card-desc {
            font-size: 0.92rem;
            line-height: 1.45;
            margin: 0;
        }
        .pipeline-card {
            padding: 1rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.22);
            background-color: var(--secondary-background-color);
            height: 100%;
        }
        .pipeline-step {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #3B82F6;
            margin-bottom: 0.3rem;
        }
        .pipeline-title {
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .pipeline-text {
            font-size: 0.86rem;
            opacity: 0.85;
            line-height: 1.45;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    accent_color: str,
) -> None:
    """Render a styled KPI metric card with a colored top accent bar."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {accent_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header_and_kpis(model_status: dict, stats: dict) -> None:
    """Display the application banner, model status warning, and top KPI cards."""
    mode_badge = (
        "MobileNetV2 Active" if model_status["loaded"] else "Demo Fallback Predictor"
    )
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">♻️ AI-Based Smart Garbage Classification &amp; Collection System</div>
            <p class="hero-subtitle">
                CNN-Powered Municipal Waste Segregation (MobileNetV2) • Smart Bin Telemetry •
                Engine Mode: <strong>{mode_badge}</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not model_status["loaded"]:
        st.warning(model_status["message"], icon="⚠️")

    blue_info = stats["bins"][BLUE_BIN]
    red_info = stats["bins"][RED_BIN]

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        render_kpi_card(
            label="Total Scans Logged",
            value=str(stats["total_scans"]),
            subtitle=f"{stats['active_items']} items currently inside bins",
            accent_color="#10B981",
        )
    with col2:
        blue_alert = " • Dispatch Needed" if blue_info["needs_dispatch"] else ""
        render_kpi_card(
            label="Blue Bin (Recyclable)",
            value=f"{blue_info['raw_percentage']:.0f}%",
            subtitle=f"{blue_info['count']} / {blue_info['capacity']} items{blue_alert}",
            accent_color="#2563EB",
        )
    with col3:
        red_alert = " • Dispatch Needed" if red_info["needs_dispatch"] else ""
        render_kpi_card(
            label="Red Bin (Reject)",
            value=f"{red_info['raw_percentage']:.0f}%",
            subtitle=f"{red_info['count']} / {red_info['capacity']} items{red_alert}",
            accent_color="#DC2626",
        )
    with col4:
        render_kpi_card(
            label="Recyclability Rate",
            value=f"{stats['recyclability_rate']:.1f}%",
            subtitle=f"{stats['recyclable_total']} recyclable items identified",
            accent_color="#8B5CF6",
        )


def _open_uploaded_image(uploaded_source) -> Image.Image | None:
    """Safely open an uploaded or camera-captured image into PIL format."""
    if uploaded_source is None:
        return None
    try:
        uploaded_source.seek(0)
        return Image.open(uploaded_source)
    except (UnidentifiedImageError, OSError) as exc:
        st.error(f"Could not decode image file: {exc}")
        return None


def render_scanner_tab(model, model_status: dict) -> None:
    """Render Tab 1: Live Waste Scanner with File Upload and Camera Input."""
    st.subheader("Live Waste Classification Scanner")
    st.caption(
        "Upload a waste item photo or capture one live from your camera to classify "
        "its material, view municipal bin routing, and log it into the smart bin system."
    )

    if "last_log_confirmation" in st.session_state:
        st.success(st.session_state.pop("last_log_confirmation"), icon="✅")

    input_mode = st.radio(
        "Select Input Method",
        options=["Upload Image", "Live Camera"],
        horizontal=True,
    )

    image_source = None
    if input_mode == "Upload Image":
        image_source = st.file_uploader(
            "Upload a waste item image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG. Images are resized to 224×224 RGB.",
        )
    else:
        image_source = st.camera_input("Capture waste item from camera")

    image = _open_uploaded_image(image_source)
    if image is None:
        st.info(
            "Provide an image via **Upload Image** or **Live Camera** above to run "
            "CNN waste classification."
        )
        return

    digest = compute_image_digest(image)
    cache_key = f"{digest}:{model_status['mode']}"
    if "prediction_cache" not in st.session_state:
        st.session_state["prediction_cache"] = {}

    if cache_key not in st.session_state["prediction_cache"]:
        st.session_state["prediction_cache"][cache_key] = predict_waste(
            image=image,
            model=model,
        )

    result = st.session_state["prediction_cache"][cache_key]
    waste_class = result["waste_class"]
    confidence = result["confidence"]
    bin_info = result["bin_info"]
    class_meta = CLASS_DISPLAY_META[waste_class]

    col_img, col_pred = st.columns([1.0, 1.15], gap="large")

    with col_img:
        st.image(
            image,
            caption=f"Input Image ({image.width} × {image.height} px • {image.mode})",
            width="stretch",
        )

    with col_pred:
        st.markdown(f"### {class_meta['icon']} Predicted Class: `{class_meta['label']}`")
        st.progress(
            confidence,
            text=f"Prediction Confidence: {confidence * 100:.1f}%",
        )

        st.markdown(
            f"""
            <div class="bin-card" style="
                background-color: {bin_info['badge_bg']};
                border: 1.5px solid {bin_info['border_color']};
                border-left: 6px solid {bin_info['color']};
            ">
                <div class="bin-card-title" style="color: {bin_info['color']};">
                    {bin_info['icon']} Assigned Bin: {bin_info['bin_type']}
                </div>
                <p class="bin-card-desc">{bin_info['instruction']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "📥 Log to Collection Bin",
            type="primary",
            width="stretch",
            key="log_scan_button",
        ):
            row_id = log_scan(
                waste_class=waste_class,
                confidence=confidence,
                bin_type=bin_info["bin_type"],
            )
            st.session_state["last_log_confirmation"] = (
                f"Logged Scan #{row_id}: **{class_meta['label']}** "
                f"({confidence * 100:.1f}% confidence) → **{bin_info['bin_type']}**"
            )
            st.rerun()

        with st.expander("View Class Probability Breakdown (6 Classes)", expanded=True):
            prob_rows = [
                {
                    "Waste Class": f"{CLASS_DISPLAY_META[cls]['icon']} {CLASS_DISPLAY_META[cls]['label']}",
                    "Target Bin": get_bin_info(cls)["short_name"],
                    "Probability (%)": round(prob * 100.0, 2),
                }
                for cls, prob in result["probabilities"].items()
            ]
            prob_df = pd.DataFrame(prob_rows)
            st.dataframe(
                prob_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "Probability (%)": st.column_config.ProgressColumn(
                        "Probability (%)",
                        format="%.1f%%",
                        min_value=0.0,
                        max_value=100.0,
                    )
                },
            )


def _render_bin_status_card(
    title: str,
    accepted_classes: str,
    info: dict,
    accent_color: str,
) -> None:
    """Render a municipal bin progress card with status label."""
    if info["is_full"]:
        status_label = "🔴 FULL CAPACITY"
    elif info["needs_dispatch"]:
        status_label = "🟠 DISPATCH ALERT (≥ 80%)"
    else:
        status_label = "🟢 Operating Normally"

    st.markdown(f"#### {title}")
    st.caption(f"Accepted waste: {accepted_classes}")
    m_col1, m_col2 = st.columns([1.4, 1])
    with m_col1:
        st.write(
            f"**Fill Level:** {info['count']} / {info['capacity']} items "
            f"({info['raw_percentage']:.0f}%)"
        )
    with m_col2:
        st.write(f"**Status:** {status_label}")

    st.progress(info["percentage"] / 100.0)


def render_analytics_tab() -> None:
    """Render Tab 2: Municipal Collection Analytics, Dispatch Alerts, and Logs."""
    st.subheader("Municipal Collection Bin Monitoring & Analytics")
    st.caption(
        f"Real-time bin fill tracking (simulated capacity: {BIN_CAPACITY} items = 100%) "
        f"with automated dispatch alerts at ≥ {ALERT_THRESHOLD_PERCENT:.0f}% capacity."
    )

    if "bins_emptied_notice" in st.session_state:
        st.success(st.session_state.pop("bins_emptied_notice"), icon="🚛")

    bin_levels = get_bin_fill_levels()
    alert_bins = [
        f"{bin_name} at {details['raw_percentage']:.0f}% ({details['count']}/{details['capacity']} items)"
        for bin_name, details in bin_levels.items()
        if details["needs_dispatch"]
    ]

    if alert_bins:
        st.error(
            "⚠️ Collection Truck Dispatch Required — Threshold (≥ 80%) reached: "
            + " | ".join(alert_bins),
            icon="🚨",
        )

    blue_col, red_col = st.columns(2, gap="large")
    with blue_col:
        _render_bin_status_card(
            title="♻️ Blue Bin (Dry Recyclable)",
            accepted_classes="Cardboard, Glass, Metal, Paper, Plastic",
            info=bin_levels[BLUE_BIN],
            accent_color="#2563EB",
        )
    with red_col:
        _render_bin_status_card(
            title="🚯 Red Bin (Non-Recyclable / Reject)",
            accepted_classes="Trash / General Reject",
            info=bin_levels[RED_BIN],
            accent_color="#DC2626",
        )

    st.divider()

    chart_col, action_col = st.columns([2.2, 1.0], gap="large")
    counts = get_category_counts(active_only=False)

    with chart_col:
        st.markdown("#### Collected Waste Distribution by Category")
        chart_rows = [
            {
                "Waste Category": CLASS_DISPLAY_META[cls]["label"],
                "Items Logged": counts.get(cls, 0),
                "Bin Type": get_bin_info(cls)["short_name"],
            }
            for cls in CLASS_NAMES
        ]
        chart_df = pd.DataFrame(chart_rows)
        st.bar_chart(
            chart_df,
            x="Waste Category",
            y="Items Logged",
            color="Bin Type",
            width="stretch",
        )

    with action_col:
        st.markdown("#### Municipal Staff Controls")
        st.write(
            "Empty active bins after a municipal collection truck pickup to reset "
            "live bin capacity back to **0%** while preserving scan history."
        )
        if st.button(
            "🚛 Empty Bins (Reset)",
            type="primary",
            width="stretch",
            key="empty_bins_button",
        ):
            cleared_count = empty_bins()
            st.session_state["bins_emptied_notice"] = (
                f"Bins emptied successfully ({cleared_count} active item(s) collected). "
                "Blue Bin and Red Bin fill levels are now reset to 0%."
            )
            st.rerun()

        if st.button(
            "🗑️ Clear All Scan History",
            type="secondary",
            width="stretch",
            key="clear_history_button",
        ):
            removed = clear_all_logs()
            st.session_state["bins_emptied_notice"] = (
                f"Cleared {removed} historical scan record(s) from SQLite database."
            )
            st.rerun()

    st.divider()
    st.markdown("#### Recent Waste Scan History")
    recent_logs = get_recent_logs(limit=50, active_only=False)
    if not recent_logs:
        st.info(
            "No scan logs recorded yet. Go to the **Live Waste Scanner** tab to "
            "classify and log your first item."
        )
    else:
        formatted_rows = [
            {
                "ID": row["id"],
                "Timestamp": row["timestamp"],
                "Waste Class": CLASS_DISPLAY_META.get(
                    row["waste_class"], {"label": row["waste_class"].title()}
                )["label"],
                "Confidence (%)": round(float(row["confidence"]) * 100.0, 1),
                "Assigned Bin": row["bin_type"],
                "Collection Status": "Collected" if row["is_emptied"] else "In Bin",
            }
            for row in recent_logs
        ]
        logs_df = pd.DataFrame(formatted_rows)
        st.dataframe(
            logs_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Confidence (%)": st.column_config.NumberColumn(
                    "Confidence (%)",
                    format="%.1f%%",
                )
            },
        )


def render_viva_tab() -> None:
    """Render Tab 3: MobileNetV2 Architecture Summary & B.Tech Viva Guide."""
    st.subheader("MobileNetV2 CNN Pipeline & Evaluation Guide")
    st.caption(
        "Technical overview of image preprocessing, transfer learning design, "
        "municipal bin routing, and architectural trade-offs for project evaluation."
    )

    p1, p2, p3, p4 = st.columns(4, gap="medium")
    pipeline_steps = [
        (
            p1,
            "Step 1 • Acquisition",
            "Image Input & EXIF Fix",
            "Accepts JPG/JPEG/PNG uploads or live webcam frames via Streamlit, applies "
            "EXIF orientation correction, and converts to 3-channel RGB.",
        ),
        (
            p2,
            "Step 2 • Preprocessing",
            "Resize & [0, 1] Scaling",
            "Resizes each frame to (224, 224, 3), divides uint8 pixel values by 255.0 "
            "for [0, 1] normalization, and builds a (1, 224, 224, 3) float32 tensor.",
        ),
        (
            p3,
            "Step 3 • Inference",
            "MobileNetV2 CNN",
            "Extracts hierarchical visual features using depthwise separable convolutions "
            "and outputs softmax probabilities across 6 waste classes.",
        ),
        (
            p4,
            "Step 4 • Action",
            "Bin Routing & Telemetry",
            "Routes recyclables to Blue Bin and trash to Red Bin, persists records to "
            "SQLite, and fires dispatch alerts at ≥ 80% bin fill.",
        ),
    ]
    for col, step_tag, title, text in pipeline_steps:
        with col:
            st.markdown(
                f"""
                <div class="pipeline-card">
                    <div class="pipeline-step">{step_tag}</div>
                    <div class="pipeline-title">{title}</div>
                    <p class="pipeline-text">{text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    left_info, right_info = st.columns([1.15, 1], gap="large")

    with left_info:
        st.markdown("#### Model & Preprocessing Specifications")
        st.markdown(
            """
            - **Base Architecture:** MobileNetV2 (ImageNet pre-trained backbone) with Transfer Learning
            - **Input Tensor Shape:** `(1, 224, 224, 3)` (`float32`, RGB color space)
            - **Pixel Normalization:** Rescaled linearly from `[0, 255]` to `[0.0, 1.0]` (`pixel / 255.0`)
            - **Classification Head:** `GlobalAveragePooling2D` → `Dropout(0.2–0.3)` → `Dense(6, activation='softmax')`
            - **Target Classes (6):** `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`
            - **Model Artifact Path:** `model/waste_classifier.h5` (cached once via `@st.cache_resource`)
            """
        )

    with right_info:
        st.markdown("#### Municipal Bin Mapping Rules")
        for bin_key, classes_text in (
            (BLUE_BIN, "Cardboard, Glass, Metal, Paper, Plastic"),
            (RED_BIN, "Trash (General Non-Recyclable Reject)"),
        ):
            details = get_bin_info("plastic" if bin_key == BLUE_BIN else "trash")
            st.markdown(
                f"""
                <div class="bin-card" style="
                    background-color: {details['badge_bg']};
                    border: 1px solid {details['border_color']};
                    border-left: 5px solid {details['color']};
                    margin: 0.45rem 0;
                    padding: 0.85rem 1rem;
                ">
                    <div class="bin-card-title" style="color: {details['color']}; font-size: 0.98rem;">
                        {details['icon']} {details['bin_type']}
                    </div>
                    <p class="bin-card-desc" style="font-size: 0.88rem;">
                        <strong>Classes:</strong> {classes_text}<br>
                        <strong>Stream:</strong> {details['category']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Architecture Comparison: Custom 3-Layer CNN vs. MobileNetV2 Transfer Learning")
    comparison_df = pd.DataFrame(
        [
            {
                "Evaluation Parameter": "Feature Extraction",
                "Custom 3-Layer CNN (From Scratch)": "Learns low-level edges/colors only from small dataset",
                "MobileNetV2 Transfer Learning": "Reuses rich ImageNet representations (textures, shapes, reflections)",
            },
            {
                "Evaluation Parameter": "Convolution Mechanism",
                "Custom 3-Layer CNN (From Scratch)": "Standard 2D convolutions (higher MAC operations per filter)",
                "MobileNetV2 Transfer Learning": "Depthwise Separable Convolutions + Inverted Residual Bottlenecks",
            },
            {
                "Evaluation Parameter": "Training Data Needed",
                "Custom 3-Layer CNN (From Scratch)": "High; prone to overfitting on ~2,500 TrashNet images",
                "MobileNetV2 Transfer Learning": "Low–Moderate; converges rapidly with frozen backbone + fine-tuning",
            },
            {
                "Evaluation Parameter": "Expected Validation Accuracy",
                "Custom 3-Layer CNN (From Scratch)": "Moderate (~65% – 75% on multi-class waste images)",
                "MobileNetV2 Transfer Learning": "High (~88% – 94%+ with data augmentation)",
            },
            {
                "Evaluation Parameter": "Model Size & CPU Inference",
                "Custom 3-Layer CNN (From Scratch)": "Small, but dense flatten layers can inflate parameters",
                "MobileNetV2 Transfer Learning": "Lightweight (~3.5M params), fast CPU inference on edge & Cloud",
            },
            {
                "Evaluation Parameter": "Deployment Suitability",
                "Custom 3-Layer CNN (From Scratch)": "Good baseline for academic comparison",
                "MobileNetV2 Transfer Learning": "Production-ready for smart bins, Raspberry Pi & Streamlit Cloud",
            },
        ]
    )
    st.dataframe(comparison_df, width="stretch", hide_index=True)

    with st.expander("Viva Defense Quick Notes (Key Design Decisions)", expanded=False):
        st.markdown(
            """
            1. **Why Depthwise Separable Convolutions in MobileNetV2?**
               Standard convolution filters spatial and channel dimensions simultaneously. Depthwise separable convolution splits this into a **depthwise spatial filter** followed by a **1×1 pointwise convolution**, cutting compute cost by roughly 8–9× while preserving accuracy.
            2. **Why `@st.cache_resource` for Loading the Model?**
               Streamlit reruns `app.py` from top to bottom on every widget click. Caching the loaded Keras model in memory guarantees it loads only once per server lifecycle instead of reloading on every scan.
            3. **Why `tensorflow-cpu` in `requirements.txt`?**
               Streamlit Community Cloud runs on CPU-only Linux containers. Using `tensorflow-cpu` eliminates heavy CUDA/NVIDIA GPU libraries, keeping cloud builds fast and within free-tier RAM/disk limits.
            4. **Why SQLite (`waste_logs.db`)?**
               SQLite is serverless, zero-configuration, ACID-compliant, and embedded directly in Python's standard library — ideal for persistent bin telemetry without external database hosting overhead.
            """
        )


def main() -> None:
    """Application entrypoint."""
    init_db()
    inject_custom_styles()
    model, model_status = load_waste_model()
    stats = get_summary_stats()

    render_header_and_kpis(model_status=model_status, stats=stats)

    tab1, tab2, tab3 = st.tabs(
        [
            "📸 Live Waste Scanner",
            "📊 Municipal Collection Analytics",
            "🧠 Model Architecture & Viva Info",
        ]
    )

    with tab1:
        render_scanner_tab(model=model, model_status=model_status)
    with tab2:
        render_analytics_tab()
    with tab3:
        render_viva_tab()


if __name__ == "__main__":
    main()
