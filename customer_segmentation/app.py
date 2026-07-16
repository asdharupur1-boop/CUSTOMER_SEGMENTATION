"""
IIT Jammu - Data Science & AI Internship Individual Project
Name: Ayush Shukla
Domain: Data Science & Artificial Intelligence
Project: Customer Segmentation for Targeted Marketing

Professional Customer Segmentation Dashboard
With Interactive Visualizations, Manual Entry, and Documentation
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, confusion_matrix, roc_curve, auc, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import plotly.express as px
from datetime import datetime
import warnings
import pickle
import textwrap
from math import pi
warnings.filterwarnings('ignore')

# ============================================================================
# HELPER: render HTML safely (avoids Markdown treating indented HTML as a
# code block, which was causing raw tags to show up as literal text)
# ============================================================================
def html_block(html: str):
    """Dedent an HTML string before passing it to st.markdown so that
    Streamlit's Markdown parser doesn't mistake indented lines for a
    fenced/indented code block and print them as literal text."""
    st.markdown(textwrap.dedent(html), unsafe_allow_html=True)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Customer Segmentation Dashboard - Ayush Shukla",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
html_block("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        font-size: 2.2rem;
        margin: 0;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .main-header h3 {
        font-size: 1.1rem;
        margin: 0.3rem 0;
        font-weight: 300;
        opacity: 0.95;
    }
    .main-header p {
        font-size: 0.9rem;
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        border-top: 4px solid #667eea;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #7f8c8d;
        margin-top: 0.2rem;
    }
    .cluster-card {
        background: #f8f9fa;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .doc-section {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin: 1rem 0;
    }
    .footer {
        text-align: center;
        padding: 1.5rem 0;
        margin-top: 2rem;
        border-top: 1px solid #ecf0f1;
        color: #95a5a6;
        font-size: 0.85rem;
    }
    .footer strong {
        color: #667eea;
    }
    </style>
""")

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'df' not in st.session_state:
    st.session_state.df = None
if 'clustered' not in st.session_state:
    st.session_state.clustered = False
if 'kmeans_model' not in st.session_state:
    st.session_state.kmeans_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'manual_entries' not in st.session_state:
    st.session_state.manual_entries = []
if 'selected_features' not in st.session_state:
    st.session_state.selected_features = []
if 'n_clusters' not in st.session_state:
    st.session_state.n_clusters = 4
if 'X_scaled' not in st.session_state:
    st.session_state.X_scaled = None
if 'silhouette_score' not in st.session_state:
    st.session_state.silhouette_score = None
if 'inertia' not in st.session_state:
    st.session_state.inertia = None
if 'cluster_means' not in st.session_state:
    st.session_state.cluster_means = None

# ============================================================================
# HEADER
# ============================================================================
html_block(f"""
    <div class="main-header">
        <h1>🎯 Customer Segmentation Dashboard</h1>
        <h3>IIT Jammu - Data Science & AI Internship | Ayush Shukla</h3>
        <p>📅 {datetime.now().strftime('%B %d, %Y')} | 📊 AI-Powered Customer Intelligence</p>
    </div>
""")

# ============================================================================
# SIDEBAR - Model Configuration
# ============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Model Configuration")
    st.markdown("---")

    with st.expander("👤 Project Info", expanded=False):
        st.markdown("""
        **Name:** Ayush Shukla
        **Domain:** Data Science & AI
        **Institute:** IIT Jammu
        **Project:** Individual Project
        """)

    st.markdown("---")

    st.markdown("#### 🎯 Clustering Parameters")

    current_data_size = 0
    if st.session_state.df is not None:
        current_data_size = len(st.session_state.df)

    max_clusters = min(8, max(2, current_data_size // 10)) if current_data_size > 0 else 8

    n_clusters = st.slider(
        "Number of Clusters (k)",
        min_value=2,
        max_value=max_clusters,
        value=min(st.session_state.n_clusters, max_clusters),
        help=f"Select the number of customer segments (max {max_clusters} based on data size)"
    )
    st.session_state.n_clusters = n_clusters

    if current_data_size > 0 and n_clusters > current_data_size // 10:
        st.warning(f"⚠️ With only {current_data_size} samples, consider using fewer clusters (recommended: {current_data_size//10})")

    st.markdown("#### 📊 Feature Selection")
    default_features = ['age', 'annual_income', 'spending_score',
                       'purchase_frequency', 'avg_order_value',
                       'days_since_last_purchase', 'loyalty_years']

    if st.session_state.df is not None:
        available_features = [col for col in default_features if col in st.session_state.df.columns]
        if available_features:
            selected_features = st.multiselect(
                "Select Features for Clustering",
                options=available_features,
                default=available_features[:4] if len(available_features) >= 4 else available_features,
                help="Choose the attributes to use for customer segmentation"
            )
            st.session_state.selected_features = selected_features

    st.markdown("---")

    run_button = False
    if st.session_state.df is not None and st.session_state.selected_features:
        data_size = len(st.session_state.df)
        if data_size >= n_clusters:
            run_button = st.button("🚀 Run Segmentation", use_container_width=True, type="primary")
        else:
            st.error(f"❌ Not enough data! Need at least {n_clusters} samples, but have {data_size}")
            st.info(f"💡 Add more data or reduce the number of clusters to {data_size}")
            run_button = False
    else:
        if st.session_state.df is None:
            st.info("📂 Please add data first (Upload, Manual Entry, or Sample Data)")
        elif not st.session_state.selected_features:
            st.warning("⚠️ Please select at least one feature for clustering")

# ============================================================================
# SECTION 1: DATA INPUT
# ============================================================================
html_block('<div class="section-header">📊 Data Input</div>')

input_tab1, input_tab2, input_tab3 = st.tabs(["📁 Upload CSV", "✏️ Manual Entry", "📊 Sample Data"])

# Tab 1: Upload CSV
with input_tab1:
    st.markdown("### Upload Customer Data File")
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload a CSV file with customer demographic and behavioral data",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)

            if len(df_upload) < 2:
                st.error("❌ Data file must have at least 2 rows for clustering!")
            else:
                st.session_state.df = df_upload
                st.success(f"✅ Data loaded successfully! **{len(df_upload)}** customers found.")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Customers", len(df_upload))
                with col2:
                    st.metric("Features", len(df_upload.columns))

                with st.expander("📋 Data Preview", expanded=False):
                    st.dataframe(df_upload.head(10), use_container_width=True)

                    col_info = pd.DataFrame({
                        'Column': df_upload.columns,
                        'Type': df_upload.dtypes.values,
                        'Non-Null': df_upload.notnull().sum().values,
                        'Null %': (df_upload.isnull().sum() / len(df_upload) * 100).round(2).values
                    })
                    st.dataframe(col_info, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")

# Tab 2: Manual Entry
with input_tab2:
    st.markdown("### ✏️ Manual Customer Entry")
    st.markdown("Enter customer details individually to build your dataset.")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", 18, 80, 35, key="manual_age")
        annual_income = st.number_input("Annual Income ($)", 15000, 150000, 50000, key="manual_income", step=1000)
        spending_score = st.slider("Spending Score (1-100)", 1, 100, 50, key="manual_spending")

    with col2:
        purchase_frequency = st.number_input("Purchase Frequency (per month)", 0, 20, 5, key="manual_freq")
        avg_order_value = st.number_input("Avg Order Value ($)", 10, 300, 100, key="manual_order", step=5)
        days_since_purchase = st.number_input("Days Since Last Purchase", 0, 180, 30, key="manual_days")

    with col3:
        loyalty_years = st.number_input("Loyalty Years", 0, 15, 3, key="manual_loyalty", step=1)
        satisfaction_score = st.slider("Satisfaction Score (1-5)", 1.0, 5.0, 4.0, 0.1, key="manual_satisfaction")
        customer_id = len(st.session_state.manual_entries) + 1

    if st.button("➕ Add Customer to Dataset", use_container_width=True):
        customer = {
            'customer_id': customer_id,
            'age': age,
            'annual_income': annual_income,
            'spending_score': spending_score,
            'purchase_frequency': purchase_frequency,
            'avg_order_value': avg_order_value,
            'days_since_last_purchase': days_since_purchase,
            'loyalty_years': loyalty_years,
            'satisfaction_score': satisfaction_score
        }
        st.session_state.manual_entries.append(customer)
        st.success(f"✅ Customer #{customer_id} added successfully!")

    if st.session_state.manual_entries:
        st.markdown("### 📋 Manual Entries")
        manual_df = pd.DataFrame(st.session_state.manual_entries)
        st.dataframe(manual_df, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Manual Entries", len(manual_df))

        with col2:
            if st.button("📊 Use Manual Data for Analysis", use_container_width=True, type="primary"):
                if len(manual_df) >= 2:
                    st.session_state.df = manual_df
                    st.success(f"✅ Using {len(manual_df)} manually entered customers for analysis!")
                    st.rerun()
                else:
                    st.error("❌ Need at least 2 customers for clustering! Please add more.")

        if st.button("🗑️ Clear All Manual Entries", use_container_width=True):
            st.session_state.manual_entries = []
            st.success("✅ All manual entries cleared!")
            st.rerun()

# Tab 3: Sample Data
with input_tab3:
    st.markdown("### 📊 Generate Sample Data")
    st.markdown("Generate synthetic customer data for testing and demonstration.")

    col1, col2, col3 = st.columns(3)
    with col1:
        sample_size = st.number_input("Number of Customers", 50, 2000, 500, step=50, key="sample_size")

    with col2:
        random_seed = st.number_input("Random Seed", 1, 100, 42, key="sample_seed")

    with col3:
        st.markdown("####")
        if st.button("📊 Generate Sample Data", use_container_width=True, type="primary"):
            with st.spinner("Generating sample data..."):
                np.random.seed(random_seed)
                n = sample_size

                # Generate data with correct types
                age = np.random.normal(40, 15, n).astype(int).clip(18, 80)
                annual_income = np.random.normal(50000, 20000, n).astype(int).clip(15000, 150000)
                spending_score = np.random.normal(50, 25, n).astype(int).clip(1, 100)
                purchase_frequency = np.random.poisson(5, n).clip(0, 20).astype(int)
                avg_order_value = np.random.normal(100, 50, n).astype(int).clip(10, 300)
                days_since_last_purchase = np.random.exponential(30, n).astype(int).clip(0, 180)
                loyalty_years = np.random.exponential(3, n).astype(int).clip(0, 15)
                satisfaction_score = np.random.normal(4, 1, n).clip(1, 5)

                sample_data = {
                    'customer_id': range(1, n + 1),
                    'age': age,
                    'annual_income': annual_income,
                    'spending_score': spending_score,
                    'purchase_frequency': purchase_frequency,
                    'avg_order_value': avg_order_value,
                    'days_since_last_purchase': days_since_last_purchase,
                    'loyalty_years': loyalty_years,
                    'satisfaction_score': satisfaction_score
                }

                df_sample = pd.DataFrame(sample_data)

                # Create realistic correlations (ensuring int type)
                spending_score_corr = (df_sample['annual_income'] / 1000 +
                                      df_sample['purchase_frequency'] * 5 +
                                      np.random.normal(0, 10, n)).astype(int).clip(1, 100)
                df_sample['spending_score'] = spending_score_corr

                avg_order_value_corr = (df_sample['annual_income'] / 500 +
                                       np.random.normal(0, 20, n)).astype(int).clip(10, 300)
                df_sample['avg_order_value'] = avg_order_value_corr

                # Create distinct segments (with proper int conversion)
                mask1 = (df_sample['annual_income'] > 60000) & (df_sample['purchase_frequency'] > 7)
                df_sample.loc[mask1, 'spending_score'] = (df_sample.loc[mask1, 'spending_score'] * 1.3).astype(int).clip(1, 100)

                mask2 = (df_sample['annual_income'] < 40000) & (df_sample['purchase_frequency'] < 3)
                df_sample.loc[mask2, 'spending_score'] = (df_sample.loc[mask2, 'spending_score'] * 0.7).astype(int).clip(1, 100)

                st.session_state.df = df_sample

                st.success(f"✅ Sample data generated successfully! **{n}** customers created.")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Customers", n)
                with col2:
                    st.metric("Features", len(df_sample.columns))

                with st.expander("📋 Sample Data Preview", expanded=True):
                    st.dataframe(df_sample.head(10), use_container_width=True)

                    csv = df_sample.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Sample Data (CSV)",
                        data=csv,
                        file_name=f"sample_customer_data_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

# ============================================================================
# SECTION 2: DATA EXPLORATION
# ============================================================================
if st.session_state.df is not None:
    df = st.session_state.df.copy()

    html_block('<div class="section-header">📈 Data Exploration</div>')

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        html_block(f"""
            <div class="metric-card">
                <div class="metric-value">{len(df)}</div>
                <div class="metric-label">Total Customers</div>
            </div>
        """)
    with col2:
        numeric_cols = len(df.select_dtypes(include=[np.number]).columns)
        html_block(f"""
            <div class="metric-card">
                <div class="metric-value">{numeric_cols}</div>
                <div class="metric-label">Numeric Features</div>
            </div>
        """)
    with col3:
        missing = df.isnull().sum().sum()
        html_block(f"""
            <div class="metric-card">
                <div class="metric-value">{missing}</div>
                <div class="metric-label">Missing Values</div>
            </div>
        """)
    with col4:
        memory = df.memory_usage(deep=True).sum() / 1024
        html_block(f"""
            <div class="metric-card">
                <div class="metric-value">{memory:.1f} KB</div>
                <div class="metric-label">Memory Usage</div>
            </div>
        """)

    with st.expander("📊 Data Summary", expanded=False):
        st.dataframe(df.describe(), use_container_width=True)

    # ============================================================================
    # SECTION 3: CLUSTERING ANALYSIS
    # ============================================================================
    if run_button and st.session_state.selected_features:
        with st.spinner("🔄 Running clustering analysis..."):
            try:
                features = st.session_state.selected_features
                X = df[features].copy()
                X = X.fillna(X.mean())

                if len(X) < n_clusters:
                    st.error(f"❌ Not enough data! Need at least {n_clusters} samples, but have {len(X)}")
                    st.stop()

                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                st.session_state.X_scaled = X_scaled
                st.session_state.scaler = scaler

                try:
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
                    df['cluster'] = kmeans.fit_predict(X_scaled)
                    st.session_state.kmeans_model = kmeans
                except ValueError as e:
                    if "n_samples" in str(e) and "n_clusters" in str(e):
                        st.error(f"❌ Error: Not enough samples for {n_clusters} clusters. Please reduce the number of clusters or add more data.")
                        st.info(f"💡 Current data size: {len(df)} samples. Recommended clusters: {max(2, len(df)//10)}")
                        st.stop()
                    else:
                        raise e

                silhouette = silhouette_score(X_scaled, df['cluster'])
                inertia = kmeans.inertia_

                st.session_state.silhouette_score = silhouette
                st.session_state.inertia = inertia
                st.session_state.df = df
                st.session_state.clustered = True

                html_block('<div class="section-header">🎯 Segmentation Results</div>')

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    html_block(f"""
                        <div class="metric-card">
                            <div class="metric-value">{n_clusters}</div>
                            <div class="metric-label">Clusters</div>
                        </div>
                    """)
                with col2:
                    html_block(f"""
                        <div class="metric-card">
                            <div class="metric-value">{silhouette:.3f}</div>
                            <div class="metric-label">Silhouette Score</div>
                        </div>
                    """)
                with col3:
                    html_block(f"""
                        <div class="metric-card">
                            <div class="metric-value">{inertia:,.0f}</div>
                            <div class="metric-label">Inertia</div>
                        </div>
                    """)
                with col4:
                    html_block(f"""
                        <div class="metric-card">
                            <div class="metric-value">{len(df)}</div>
                            <div class="metric-label">Customers</div>
                        </div>
                    """)

                st.success("✅ Clustering completed successfully!")

                cluster_means = df.groupby('cluster')[features].mean()
                st.session_state.cluster_means = cluster_means

                # ============================================================================
                # SECTION 4: VISUALIZATIONS
                # ============================================================================
                html_block('<div class="section-header">📊 Visualizations</div>')

                viz_tabs = st.tabs([
                    "📊 Cluster Distribution",
                    "📈 Cluster Profiles",
                    "🎨 PCA Visualization",
                    "🔥 Correlation Analysis",
                    "📊 ROC & Confusion Matrix",
                    "📋 Cluster Details"
                ])

                # Tab 1: Cluster Distribution
                with viz_tabs[0]:
                    st.markdown("### Cluster Distribution")

                    cluster_counts = df['cluster'].value_counts().sort_index()

                    col1, col2 = st.columns(2)

                    with col1:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a']
                        bars = ax.bar(cluster_counts.index, cluster_counts.values,
                                    color=colors[:len(cluster_counts)], alpha=0.8,
                                    edgecolor='black', linewidth=1.5)
                        ax.set_title('Number of Customers per Cluster', fontsize=14, fontweight='bold')
                        ax.set_xlabel('Cluster', fontsize=12)
                        ax.set_ylabel('Number of Customers', fontsize=12)
                        ax.grid(True, alpha=0.3)

                        for bar in bars:
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')

                        st.pyplot(fig)
                        plt.close()

                    with col2:
                        fig, ax = plt.subplots(figsize=(8, 8))
                        wedges, texts, autotexts = ax.pie(
                            cluster_counts.values,
                            labels=[f'Cluster {i}' for i in cluster_counts.index],
                            autopct='%1.1f%%',
                            colors=colors[:len(cluster_counts)],
                            startangle=90,
                            textprops={'fontsize': 12}
                        )
                        for autotext in autotexts:
                            autotext.set_color('white')
                            autotext.set_fontweight('bold')
                        ax.set_title('Customer Distribution by Cluster', fontsize=14, fontweight='bold')
                        st.pyplot(fig)
                        plt.close()

                    st.markdown("### 📋 Cluster Summary")
                    summary_df = pd.DataFrame({
                        'Cluster': cluster_counts.index,
                        'Count': cluster_counts.values,
                        'Percentage': (cluster_counts.values / len(df) * 100).round(1)
                    })
                    summary_df['Percentage'] = summary_df['Percentage'].astype(str) + '%'
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)

                # Tab 2: Cluster Profiles
                with viz_tabs[1]:
                    st.markdown("### Cluster Profiles - Radar Chart")

                    cluster_means = df.groupby('cluster')[features].mean()

                    categories = features
                    N = len(categories)
                    angles = [n / float(N) * 2 * pi for n in range(N)]
                    angles += angles[:1]

                    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))

                    cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())

                    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a']
                    for cluster in range(n_clusters):
                        values = cluster_means_norm.iloc[cluster].values.flatten().tolist()
                        values += values[:1]
                        ax.plot(angles, values, 'o-', linewidth=2,
                               label=f'Cluster {cluster}', color=colors[cluster % len(colors)])
                        ax.fill(angles, values, alpha=0.15, color=colors[cluster % len(colors)])

                    ax.set_xticks(angles[:-1])
                    ax.set_xticklabels([c.replace('_', ' ').title() for c in categories], size=10)
                    ax.set_ylim(0, 1)
                    ax.set_title('Cluster Profiles Comparison (Normalized)', size=14, fontweight='bold', pad=20)
                    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

                    st.pyplot(fig)
                    plt.close()

                    st.markdown("### 📊 Feature Distribution by Cluster")
                    display_features = features[:3] if len(features) > 3 else features
                    for feature in display_features:
                        fig, ax = plt.subplots(figsize=(10, 5))
                        df.boxplot(column=feature, by='cluster', ax=ax)
                        ax.set_title(f'{feature.replace("_", " ").title()} by Cluster', fontsize=12)
                        ax.set_xlabel('Cluster')
                        ax.set_ylabel(feature.replace('_', ' ').title())
                        plt.suptitle('')
                        st.pyplot(fig)
                        plt.close()

                # Tab 3: PCA Visualization
                with viz_tabs[2]:
                    st.markdown("### PCA - Dimensionality Reduction")

                    pca = PCA(n_components=2)
                    X_pca = pca.fit_transform(X_scaled)
                    df['pca1'] = X_pca[:, 0]
                    df['pca2'] = X_pca[:, 1]

                    col1, col2 = st.columns(2)

                    with col1:
                        fig, ax = plt.subplots(figsize=(10, 8))
                        scatter = ax.scatter(df['pca1'], df['pca2'],
                                           c=df['cluster'], cmap='viridis',
                                           alpha=0.6, s=60)
                        ax.set_xlabel('First Principal Component', fontsize=12)
                        ax.set_ylabel('Second Principal Component', fontsize=12)
                        ax.set_title('Customer Segmentation - PCA Visualization', fontsize=14, fontweight='bold')
                        plt.colorbar(scatter, label='Cluster')
                        st.pyplot(fig)
                        plt.close()

                    with col2:
                        fig = px.scatter(
                            df, x='pca1', y='pca2',
                            color='cluster',
                            title='Interactive PCA Visualization',
                            labels={'pca1': 'PC1', 'pca2': 'PC2'},
                            color_continuous_scale='viridis',
                            hover_data=['customer_id'] if 'customer_id' in df.columns else None
                        )
                        fig.update_traces(marker=dict(size=12, opacity=0.7))
                        fig.update_layout(height=500)
                        st.plotly_chart(fig, use_container_width=True)

                    st.markdown("### 📊 Explained Variance Ratio")
                    explained_variance = pca.explained_variance_ratio_

                    fig, ax = plt.subplots(figsize=(8, 5))
                    ax.bar(['PC1', 'PC2'], explained_variance, color=['#667eea', '#764ba2'])
                    ax.set_ylabel('Explained Variance Ratio')
                    ax.set_title('Variance Explained by Principal Components', fontsize=12)
                    for i, v in enumerate(explained_variance):
                        ax.text(i, v + 0.01, f'{v:.2%}', ha='center', fontweight='bold')
                    st.pyplot(fig)
                    plt.close()

                # Tab 4: Correlation Analysis
                with viz_tabs[3]:
                    st.markdown("### Feature Correlation Matrix")

                    fig, ax = plt.subplots(figsize=(12, 10))
                    corr_matrix = df[features].corr()
                    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm',
                               center=0, fmt='.2f', square=True, linewidths=0.5, ax=ax)
                    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
                    st.pyplot(fig)
                    plt.close()

                    st.markdown("### 📊 Pairplot - Feature Relationships")
                    if len(features) <= 5:
                        fig = sns.pairplot(df[features + ['cluster']],
                                         hue='cluster', palette='viridis', height=3,
                                         diag_kind='kde')
                        st.pyplot(fig)
                        plt.close()
                    else:
                        st.info("Showing first 5 features for pairplot")
                        fig = sns.pairplot(df[features[:5] + ['cluster']],
                                         hue='cluster', palette='viridis', height=3,
                                         diag_kind='kde')
                        st.pyplot(fig)
                        plt.close()

                # Tab 5: ROC & Confusion Matrix
                with viz_tabs[4]:
                    st.markdown("### Classification Validation")

                    st.info("""
                    ℹ️ **Understanding the Metrics Below**

                    While clustering is unsupervised, we create a classifier to validate the quality
                    of our segments. This helps us understand how well-separated the clusters are.
                    """)

                    X_class = X_scaled
                    y_class = df['cluster']

                    X_train, X_test, y_train, y_test = train_test_split(
                        X_class, y_class, test_size=0.3, random_state=42, stratify=y_class
                    )

                    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                    rf.fit(X_train, y_train)
                    y_pred = rf.predict(X_test)
                    y_prob = rf.predict_proba(X_test)

                    col1, col2 = st.columns(2)

                    with col1:
                        cm = confusion_matrix(y_test, y_pred)
                        fig, ax = plt.subplots(figsize=(8, 6))
                        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                                   xticklabels=[f'Cluster {i}' for i in range(n_clusters)],
                                   yticklabels=[f'Cluster {i}' for i in range(n_clusters)])
                        ax.set_xlabel('Predicted', fontsize=12)
                        ax.set_ylabel('Actual', fontsize=12)
                        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
                        st.pyplot(fig)
                        plt.close()

                    with col2:
                        st.markdown("#### Classification Report")
                        report = classification_report(y_test, y_pred,
                                                      target_names=[f'Cluster {i}' for i in range(n_clusters)],
                                                      output_dict=True)
                        report_df = pd.DataFrame(report).transpose()
                        st.dataframe(report_df.round(3), use_container_width=True)

                    st.markdown("#### ROC Curves (One-vs-Rest)")

                    fig, ax = plt.subplots(figsize=(10, 7))
                    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a']

                    for i in range(n_clusters):
                        y_binary = (y_test == i).astype(int)
                        fpr, tpr, _ = roc_curve(y_binary, y_prob[:, i])
                        roc_auc = auc(fpr, tpr)

                        ax.plot(fpr, tpr, label=f'Cluster {i} (AUC = {roc_auc:.2f})',
                               linewidth=2, color=colors[i % len(colors)])

                    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
                    ax.set_xlabel('False Positive Rate', fontsize=12)
                    ax.set_ylabel('True Positive Rate', fontsize=12)
                    ax.set_title('ROC Curves - Cluster Classification', fontsize=14, fontweight='bold')
                    ax.legend(loc='lower right')
                    ax.grid(True, alpha=0.3)

                    st.pyplot(fig)
                    plt.close()

                    st.markdown("#### Feature Importance")
                    feature_importance = pd.DataFrame({
                        'Feature': features,
                        'Importance': rf.feature_importances_
                    }).sort_values('Importance', ascending=True)

                    fig, ax = plt.subplots(figsize=(10, 6))
                    feature_importance.plot(kind='barh', x='Feature', y='Importance',
                                           ax=ax, color='#667eea', legend=False)
                    ax.set_title('Feature Importance for Cluster Prediction', fontsize=14, fontweight='bold')
                    ax.set_xlabel('Importance', fontsize=12)
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    plt.close()

                # Tab 6: Cluster Details
                with viz_tabs[5]:
                    st.markdown("### Detailed Cluster Information")

                    cluster_means = df.groupby('cluster')[features].mean()

                    for cluster in range(n_clusters):
                        with st.expander(f"📊 Cluster {cluster} - Details", expanded=(cluster==0)):
                            profile = cluster_means.iloc[cluster]
                            count = len(df[df['cluster']==cluster])
                            pct = count / len(df) * 100

                            col1, col2 = st.columns([2, 1])

                            with col1:
                                html_block("""
                                    <div class="cluster-card">
                                        <strong>📊 Profile Characteristics</strong>
                                    </div>
                                """)

                                for feature, value in profile.items():
                                    st.metric(
                                        label=feature.replace('_', ' ').title(),
                                        value=f"{value:.2f}",
                                        delta=f"±{df[df['cluster']==cluster][feature].std():.2f}"
                                    )

                            with col2:
                                st.metric("📊 Cluster Size", f"{count} customers", f"{pct:.1f}%")

                                if 'spending_score' in features and 'purchase_frequency' in features:
                                    if profile.get('spending_score', 0) > 70 and profile.get('purchase_frequency', 0) > 5:
                                        segment = "⭐ Premium Loyal"
                                        strategy = "VIP programs, exclusive offers, early access"
                                    elif profile.get('spending_score', 0) > 70:
                                        segment = "💰 High-Value"
                                        strategy = "Premium products, upsell opportunities"
                                    elif profile.get('spending_score', 0) < 40 and profile.get('purchase_frequency', 0) > 3:
                                        segment = "🛍️ Budget Shopper"
                                        strategy = "Value deals, loyalty programs"
                                    else:
                                        segment = "📱 Low Engagement"
                                        strategy = "Re-engagement campaigns, incentives"

                                    st.info(f"**Segment Type:** {segment}")
                                    st.markdown(f"**Strategy:** {strategy}")

                # ============================================================================
                # SECTION 5: DOWNLOAD RESULTS
                # ============================================================================
                html_block('<div class="section-header">💾 Download Results</div>')

                col1, col2, col3 = st.columns(3)

                with col1:
                    download_df = df[['cluster'] + features].copy()
                    if 'customer_id' in df.columns:
                        download_df['customer_id'] = df['customer_id']

                    csv = download_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Cluster Assignments (CSV)",
                        data=csv,
                        file_name=f"customer_clusters_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col2:
                    report = f"""
                    CUSTOMER SEGMENTATION REPORT
                    ================================
                    Generated by: Ayush Shukla
                    Domain: Data Science & AI
                    Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

                    SUMMARY
                    --------
                    Total Customers: {len(df)}
                    Number of Clusters: {n_clusters}
                    Silhouette Score: {silhouette:.3f}
                    Inertia: {inertia:,.2f}

                    CLUSTER DISTRIBUTION
                    --------------------
                    """
                    cluster_counts = df['cluster'].value_counts().sort_index()
                    for cluster, count in cluster_counts.items():
                        pct = count / len(df) * 100
                        report += f"Cluster {cluster}: {count} customers ({pct:.1f}%)\n"

                    report += "\nCLUSTER PROFILES\n"
                    report += "----------------\n"
                    for cluster in range(n_clusters):
                        profile = cluster_means.iloc[cluster]
                        report += f"\nCluster {cluster}:\n"
                        for feature, value in profile.items():
                            report += f"  {feature}: {value:.2f}\n"

                    st.download_button(
                        label="📄 Download Summary Report (TXT)",
                        data=report,
                        file_name=f"segmentation_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )

                with col3:
                    if st.session_state.kmeans_model:
                        model_bytes = pickle.dumps(st.session_state.kmeans_model)
                        st.download_button(
                            label="💾 Download Model (PKL)",
                            data=model_bytes,
                            file_name=f"kmeans_model_{datetime.now().strftime('%Y%m%d_%H%M')}.pkl",
                            mime="application/octet-stream",
                            use_container_width=True
                        )

            except Exception as e:
                st.error(f"❌ An error occurred during clustering: {str(e)}")
                st.info("💡 Please check your data and try again with different parameters.")

# ============================================================================
# SECTION 6: DOCUMENTATION
# ============================================================================
html_block('<div class="section-header">📚 Dashboard Documentation</div>')

doc_tab1, doc_tab2, doc_tab3 = st.tabs(["📖 User Guide", "🔧 Technical Details", "📊 Metrics Explained"])

with doc_tab1:
    # NOTE: no blank lines inside this HTML string. A blank line in the
    # middle of a raw HTML block makes Markdown think the HTML block has
    # ended, so it falls back to treating the remaining indented lines as
    # a plain-text/code block (which is why tags were showing up as text).
    html_block("""
    <div class="doc-section">
        <h4>📖 How to Use This Dashboard</h4>
        <p><strong>Step 1: Input Data</strong></p>
        <ul>
            <li><strong>Upload CSV:</strong> Upload your customer data file with relevant features</li>
            <li><strong>Manual Entry:</strong> Add customers individually with their characteristics</li>
            <li><strong>Sample Data:</strong> Generate synthetic data for testing</li>
        </ul>
        <p><strong>Step 2: Configure Model</strong></p>
        <ul>
            <li>Select number of clusters (k) in the sidebar</li>
            <li>Choose features for clustering from the available columns</li>
            <li>Click "Run Segmentation" to start analysis</li>
        </ul>
        <p><strong>Step 3: Explore Results</strong></p>
        <ul>
            <li>View cluster distribution and metrics</li>
            <li>Explore visualizations in different tabs</li>
            <li>Review cluster profiles and characteristics</li>
            <li>Download results for further analysis</li>
        </ul>
        <p><strong>Step 4: Interpret Insights</strong></p>
        <ul>
            <li>Identify distinct customer segments</li>
            <li>Understand segment characteristics</li>
            <li>Develop targeted marketing strategies</li>
        </ul>
    </div>
    """)

    # Illustrative workflow diagram
    st.markdown("#### 🗺️ Workflow at a Glance")
    fig, ax = plt.subplots(figsize=(11, 2.6))
    steps = ["1. Input Data", "2. Configure\nModel", "3. Explore\nResults", "4. Interpret\nInsights"]
    step_colors = ['#667eea', '#764ba2', '#f093fb', '#43e97b']
    box_w, box_h, gap = 2.2, 1.0, 0.6
    x = 0.2
    centers = []
    for i, (label, color) in enumerate(zip(steps, step_colors)):
        rect = plt.Rectangle((x, 0.3), box_w, box_h, facecolor=color, alpha=0.85,
                              edgecolor='black', linewidth=1.2, zorder=2)
        ax.add_patch(rect)
        ax.text(x + box_w/2, 0.3 + box_h/2, label, ha='center', va='center',
                 fontsize=10, fontweight='bold', color='white', zorder=3)
        centers.append(x + box_w)
        x += box_w + gap
    for cx in centers[:-1]:
        ax.annotate('', xy=(cx + gap, 0.8), xytext=(cx, 0.8),
                     arrowprops=dict(arrowstyle='-|>', color='#2c3e50', linewidth=2))
    ax.set_xlim(0, x)
    ax.set_ylim(0, 1.6)
    ax.axis('off')
    st.pyplot(fig)
    plt.close(fig)

with doc_tab2:
    html_block("""
    <div class="doc-section">
        <h4>🔧 Technical Specifications</h4>
        <p><strong>Algorithm:</strong> K-Means Clustering</p>
        <ul>
            <li><strong>Distance Metric:</strong> Euclidean Distance</li>
            <li><strong>Initialization:</strong> K-Means++ (n_init=10)</li>
            <li><strong>Max Iterations:</strong> 300</li>
            <li><strong>Random State:</strong> 42 (reproducible)</li>
        </ul>
        <p><strong>Preprocessing:</strong></p>
        <ul>
            <li>StandardScaler for feature normalization</li>
            <li>Automatic handling of missing values</li>
            <li>Feature selection based on user input</li>
        </ul>
        <p><strong>Evaluation Metrics:</strong></p>
        <ul>
            <li><strong>Silhouette Score:</strong> Measures cluster cohesion and separation (range: -1 to 1)</li>
            <li><strong>Inertia:</strong> Within-cluster sum of squares (lower is better)</li>
            <li><strong>Elbow Method:</strong> Used to determine optimal k</li>
        </ul>
        <p><strong>Validation:</strong></p>
        <ul>
            <li>Random Forest classifier for cluster validation</li>
            <li>ROC-AUC curves for each cluster</li>
            <li>Confusion matrix for prediction accuracy</li>
        </ul>
    </div>
    """)

    # Illustrative Elbow Method chart (synthetic example, not live data)
    st.markdown("#### 📉 Elbow Method — Example")
    st.caption("Illustrative example showing how inertia typically drops as k increases, with the 'elbow' marking a good choice of k.")
    example_k = np.arange(1, 10)
    example_inertia = 900 * np.exp(-0.45 * (example_k - 1)) + 40
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(example_k, example_inertia, 'o-', color='#667eea', linewidth=2, markersize=7)
    elbow_k = 4
    ax.annotate('Elbow (good k)', xy=(elbow_k, example_inertia[elbow_k - 1]),
                xytext=(elbow_k + 1.7, example_inertia[elbow_k - 1] + 150),
                arrowprops=dict(arrowstyle='-|>', color='#e74c3c', linewidth=1.8),
                fontsize=10, fontweight='bold', color='#e74c3c')
    ax.set_xlabel('Number of Clusters (k)', fontsize=11)
    ax.set_ylabel('Inertia', fontsize=11)
    ax.set_title('Example Elbow Curve', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

with doc_tab3:
    html_block("""
    <div class="doc-section">
        <h4>📊 Metrics Explained</h4>
        <p><strong>Silhouette Score</strong></p>
        <ul>
            <li><strong>Range:</strong> -1 to 1</li>
            <li><strong>Interpretation:</strong></li>
            <li>&gt; 0.5: Good clustering (well-separated clusters)</li>
            <li>0.25 - 0.5: Fair clustering</li>
            <li>&lt; 0.25: Poor clustering (overlapping clusters)</li>
        </ul>
        <p><strong>Inertia</strong></p>
        <ul>
            <li><strong>Definition:</strong> Sum of squared distances to nearest centroid</li>
            <li><strong>Interpretation:</strong> Lower inertia = tighter clusters</li>
            <li><strong>Note:</strong> Inertia decreases with more clusters (use elbow method)</li>
        </ul>
        <p><strong>Confusion Matrix</strong></p>
        <ul>
            <li>Shows how well clusters are separated</li>
            <li>Diagonal values = correctly classified</li>
            <li>Off-diagonal = misclassifications between clusters</li>
        </ul>
        <p><strong>ROC-AUC</strong></p>
        <ul>
            <li><strong>Range:</strong> 0 to 1</li>
            <li><strong>Interpretation:</strong> Higher AUC = better separation</li>
            <li><strong>0.5:</strong> Random guessing</li>
            <li><strong>&gt; 0.8:</strong> Excellent separation</li>
        </ul>
    </div>
    """)

    # Illustrative Silhouette Score scale
    st.markdown("#### 📏 Silhouette Score Scale — Example")
    fig, ax = plt.subplots(figsize=(8, 1.8))
    bounds = [-1, 0.25, 0.5, 1]
    labels = ['Poor', 'Fair', 'Good']
    colors_scale = ['#e74c3c', '#f39c12', '#43e97b']
    for i in range(3):
        ax.barh(0, bounds[i+1] - bounds[i], left=bounds[i], color=colors_scale[i],
                edgecolor='black', height=0.6)
        ax.text((bounds[i] + bounds[i+1]) / 2, 0, labels[i], ha='center', va='center',
                fontsize=10, fontweight='bold', color='white')
    ax.axvline(0.62, color='#2c3e50', linewidth=2, linestyle='--')
    ax.text(0.62, 0.55, 'Example score: 0.62', ha='center', fontsize=9, fontweight='bold')
    ax.set_xlim(-1, 1)
    ax.set_ylim(-0.5, 0.9)
    ax.set_yticks([])
    ax.set_xlabel('Silhouette Score', fontsize=10)
    st.pyplot(fig)
    plt.close(fig)

    # Illustrative ROC curve
    st.markdown("#### 📈 ROC Curve — Example")
    st.caption("Illustrative example of good vs. random separation between two classes.")
    fpr_example = np.linspace(0, 1, 100)
    tpr_good = np.sqrt(fpr_example) ** 0.4
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(fpr_example, tpr_good, color='#667eea', linewidth=2.5, label='Example model (AUC ≈ 0.87)')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.2, label='Random guessing (AUC = 0.5)')
    ax.fill_between(fpr_example, tpr_good, fpr_example, color='#667eea', alpha=0.1)
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.set_title('Example ROC Curve', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

# ============================================================================
# FOOTER
# ============================================================================
html_block("""
    <div class="footer">
        <p>
            <strong>© 2024 Ayush Shukla</strong> |
            Data Science & Artificial Intelligence Internship |
            IIT Jammu
        </p>
        <p style="font-size:0.8rem;opacity:0.7;">
            Built with ❤️ using Python, Streamlit, Scikit-learn | Customer Segmentation for Targeted Marketing
        </p>
    </div>
""")
