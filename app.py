import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from PIL import Image
import os
from predictor import execute_pipeline_prediction, MARKET_METRICS_REGISTRY

st.set_page_config(
    page_title="Beniwal Real Estate Analytics", 
    page_icon="🏙️", 
    layout="wide"  
)

@st.cache_data
def load_historical_data():
    try:
        return pd.read_csv("HousingData.csv")
    except Exception:
        return None

housing_df = load_historical_data()

with st.sidebar:
    st.markdown("## 🧭 Navigation Portal")
    navigation_page = st.radio(
        "Select an analytical module:",
        options=[
            "🔮 Price Predictor", 
            "📊 Market Analytics", 
            "📋 Dataset Explorer",
            "📞 Contact & Support"
        ],
        index=0
    )
    st.divider()
    st.markdown("### 👨‍💻 Lead System Engineer")
    st.markdown("**Mahesh Singh Beniwal**")
    st.caption("Machine Learning Pipeline Engineering")
    st.divider()
    st.info("System architecture refactored into modular interface layers. Front-end components communicate via custom decoupled functions.")

header_col1, header_col2 = st.columns([1, 4])
with header_col1:
    try:
        # Discover precise absolute directory path where app.py lives
        current_script_dir = os.path.dirname(os.path.abspath(__file__))
        logo_absolute_path = os.path.join(current_script_dir, "image_18be15.png")
        
        # Load and render logo asset safely
        company_logo_image = Image.open(logo_absolute_path)
        st.image(company_logo_image, use_container_width=True)
    except Exception as e:
        st.warning(f"⚠️ Logo fallback trigger active. Context: {e}")

with header_col2:
    st.markdown("# 🏙️ Beniwal Real Estate Predictive Analytics")
    st.markdown("### Welcome to the Enterprise Asset Valuation Portal")
    st.write("Welcome, Operator! This cloud environment runs optimized predictive pipelines designed to model municipal property valuations, extract feature importance behaviors, and explore historical market baselines.")

st.divider()

if navigation_page == "🔮 Price Predictor":
    st.markdown("## 🔮 Dynamic Property Valuation Module")
    st.write("Adjust the slider features below to generate immediate real estate estimations via our Random Forest engine.")
    
    user_selected_metrics = st.multiselect(
        "Choose targeted property/neighborhood parameters to configure manually:",
        options=list(MARKET_METRICS_REGISTRY.keys()),
        default=["Average Rooms Per House (RM)", "Lower Status Population % (LSTAT)", "Town Crime Rate (CRIM)"],
        key="predictor_metrics"
    )

    st.divider()
    active_inputs = {}
    
    if user_selected_metrics:
        st.markdown("#### ⚙️ Valuation Controls Workspace")
        col1, col2 = st.columns(2)
        for idx, metric_name in enumerate(user_selected_metrics):
            target_col = col1 if idx % 2 == 0 else col2
            with target_col:
                active_inputs[metric_name] = st.slider(
                    label=f"{metric_name}",
                    min_value=0.0 if "CRIM" in metric_name or "CHAS" in metric_name else 1.0, 
                    max_value=100.0 if "ZN" in metric_name or "AGE" in metric_name else 40.0,
                    value=float(MARKET_METRICS_REGISTRY[metric_name]["default"]),
                    key=f"slider_{metric_name}"
                )
    else:
        st.warning("Please select at least one feature from the menu above to execute the valuation logic.")

    st.divider()

    if st.button("Run Valuation Analytics", type="primary"):
        try:
            final_price_dollars = execute_pipeline_prediction(active_inputs)
            st.session_state['latest_pred'] = final_price_dollars
            
            st.markdown("### 📊 Operational Valuation Vector")
            st.metric(
                label="Estimated Median Asset Value (MEDV)", 
                value=f"${final_price_dollars:,.2f}",
                delta=f"{(final_price_dollars - 22530):+,.2f} vs Regional Baseline Mean"
            )
            
            st.markdown("### 💡 Strategic Property Observations")
            recommendations = []
            user_rm = active_inputs.get("Average Rooms Per House (RM)", 6.28)
            user_crim = active_inputs.get("Town Crime Rate (CRIM)", 3.61)
            
            if user_rm >= 7.5:
                recommendations.append("👑 **Luxury Structural Asset:** This configuration targets premium market tiers with exceptional geometric volumes.")
            elif user_rm < 5.0:
                recommendations.append("📦 **High-Density Utility Model:** Optimized parameters suggest compact urban configurations ideal for micro-rental profiles.")
            if user_crim > 15.0:
                recommendations.append("⚠️ **Depreciated Valuation Context:** Safety factors show structural divergence, indicating potential risk premiums or high yield opportunities.")
            elif user_crim < 0.5:
                recommendations.append("🛡️ **Elite Security Ranking:** Exceptional regional safety indices anchor long-term capitalization stability.")
                
            if not recommendations:
                recommendations.append("⚖️ **Balanced Asset Profile:** All metrics stay within optimal standard deviations of regional baselines.")
                
            for tip in recommendations:
                st.info(tip)
            st.balloons()
            
        except FileNotFoundError:
            st.error("Operational Exception: 'housing_predictor.pkl' pipeline asset missing from server root.")
        except Exception as e:
            st.error(f"Execution Context Interrupted: {e}")

elif navigation_page == "📊 Market Analytics":
    st.markdown("## 📊 Explainable AI & Market Distribution Space")
    st.write("Inspect how features scale inside decision trees and map live evaluations against global market densities.")
    
    try:
        compiled_estimator = joblib.load("housing_predictor.pkl")
        if hasattr(compiled_estimator, "feature_importances_"):
            st.markdown("### 🔮 Feature Weight Allocations (Explainable AI)")
            importances = compiled_estimator.feature_importances_
            raw_labels = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"]
            feat_imp_df = pd.DataFrame({"Feature": raw_labels, "Weight": importances}).sort_values(by="Weight", ascending=True)
            
            fig1, ax1 = plt.subplots(figsize=(8, 3.5))
            ax1.barh(feat_imp_df["Feature"], feat_imp_df["Weight"], color="#22a6b3", edgecolor="#130cb7")
            ax1.set_title("Random Forest Regressor Architecture Weights Profile", fontsize=10, fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig1)
    except Exception:
        st.warning("Feature importance matrix visualization unavailable.")

    if housing_df is not None and "MEDV" in housing_df.columns:
        st.markdown("### 📈 Live Valuation Overlay vs Market Curve")
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        sns.kdeplot(housing_df["MEDV"] * 1000, fill=True, color="#2b5c8f", ax=ax2, label="Historical Population Spectrum")
        
        if 'latest_pred' in st.session_state:
            ax2.axvline(st.session_state['latest_pred'], color="#be2edd", linestyle="--", linewidth=2.5, label="Your Predicted Property")
            st.write("Your active valuation calculation state from Tab 1 has been successfully mapped below:")
        else:
            st.write("_Run an initial estimation workspace process in **Price Predictor** to map your property across this dataset range._")
            
        plt.tight_layout()
        st.pyplot(fig2)

elif navigation_page == "📋 Dataset Explorer":
    st.markdown("## 📋 Historical Records Matrix View")
    st.write("Inspect, query, and search parts of the historical matrix compiled during initial research operations.")
    
    if housing_df is not None:
        max_price_filter = st.slider("Filter records matching price caps ($1000s):", 5.0, 50.0, 50.0, step=1.0)
        filtered_df = housing_df[housing_df["MEDV"] <= max_price_filter]
        st.dataframe(filtered_df, use_container_width=True)

elif navigation_page == "📞 Contact & Support":
    st.markdown("## 📞 Systems Engineering Contact Desk")
    st.write("Get in touch for model re-training integration, API scaling, or pipeline feature updates.")
    
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.info(
            """
            ### 📬 Communication Coordinates
            * **Primary Email:** [maheshbeniwal74@gmail.com](mailto:maheshbeniwal74@gmail.com)
            * **Response Window:** Within 24-48 Engineering Hours
            """
        )
    with info_col2:
        st.success(
            """
            ### 🐙 Production Repositories
            * **GitHub Footprint:** [github.com/maheshsingh-74](https://github.com/maheshsingh-74)
            * **Project Source:** `housing-price-pipeline`
            """
        )

st.write("") # Fixed keyword argument bug path
st.divider()

footer_col1, footer_col2 = st.columns([3, 1])
with footer_col1:
    st.markdown("💡 *Thank you for utilizing the Beniwal Real Estate Predictive Analytics platform! Data workflows are continuously managed for processing accuracy.*")
with footer_col2:
    st.markdown("<p style='text-align: right; color: gray;'>© 2026 Mahesh Singh Beniwal. All Rights Reserved.</p>", unsafe_allow_html=True)