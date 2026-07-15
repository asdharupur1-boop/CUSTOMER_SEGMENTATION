"""
IIT Jammu - Data Science & AI Internship Individual Project
Name: Ayush Shukla
Domain: Data Science & Artificial Intelligence
Project: Customer Segmentation for Targeted Marketing
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import pickle
import os
from math import pi
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Page Configuration
st.set_page_config(
    page_title="Customer Segmentation - Ayush Shukla",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    /* Main Header */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .main-header h1 {
        font-size: 2.8rem;
        margin: 0;
        font-weight: 700;
        letter-spacing: 1px;
    }
    .main-header h3 {
        font-size: 1.4rem;
        margin: 0.5rem 0;
        font-weight: 300;
        opacity: 0.95;
    }
    .main-header p {
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
    }
    
    /* Project Info Card */
    .project-info {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
        border-left: 4px solid #667eea;
    }
    
    /* Metric Cards */
    .metric-card {
        background: white;
        padding: 1.2rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
        border-top: 4px solid #667eea;
        transition: transform 0.3s;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
        margin-top: 0.3rem;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #333;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
        margin: 2rem 0 1.5rem 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #e0e0e0;
        color: #666;
        font-size: 0.9rem;
    }
    .footer strong {
        color: #667eea;
    }
    
    /* Sidebar */
    .sidebar-content {
        padding: 1rem 0;
    }
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #667eea;
        margin-bottom: 1rem;
    }
    
    /* Cluster Cards */
    .cluster-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #764ba2;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .cluster-title {
        font-weight: 600;
        color: #333;
    }
    </style>
""", unsafe_allow_html=True)

# Header
st.markdown(f"""
    <div class="main-header">
        <h1>🎯 Customer Segmentation for Targeted Marketing</h1>
        <h3>IIT Jammu - Data Science & AI Internship</h3>
        <p>👨‍🎓 <strong>Name:</strong> Ayush Shukla | 📊 <strong>Domain:</strong> Data Science & Artificial Intelligence</p>
        <p>📅 {datetime.now().strftime('%B %d, %Y')}</p>
    </div>
""", unsafe_allow_html=True)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'clustered' not in st.session_state:
    st.session_state.clustered = False
if 'kmeans_model' not in st.session_state:
    st.session_state.kmeans_model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None

# Sidebar
with st.sidebar:
    st.markdown("""
        <div class="sidebar-content">
            <div class="sidebar-header">👤 Project Information</div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("**Student Details**")
    st.info("""
    👨‍🎓 **Name:** Ayush Shukla  
    🎓 **Program:** Data Science & AI Internship  
    🏫 **Institute:** IIT Jammu  
    📊 **Project:** Individual Project
    """)
    
    st.markdown("---")
    
    st.markdown("**📁 Data Upload**")
    uploaded_file = st.file_uploader(
        "Upload Customer Data (CSV)",
        type=['csv'],
        help="Upload a CSV file with customer demographic and behavioral data"
    )
    
    st.markdown("---")
    
    st.markdown("**⚙️ Model Parameters**")
    n_clusters = st.slider(
        "Number of Clusters (k)",
        min_value=2,
        max_value=8,
        value=4,
        help="Select the number of customer segments to create"
    )
    
    # Feature selection
    st.markdown("**🔧 Feature Selection**")
    default_features = ['age', 'annual_income', 'spending_score', 
                       'purchase_frequency', 'avg_order_value', 
                       'days_since_last_purchase', 'loyalty_years']
    
    run_clustering = st.button("🚀 Run Customer Segmentation", use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("**📊 Quick Links**")
    st.markdown("""
    - [📈 Dashboard](#)
    - [📊 Cluster Analysis](#)
    - [🎯 Marketing Strategies](#)
    - [📥 Download Results](#)
    """)

# Main content area
if uploaded_file is not None:
    try:
        # Load data
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        
        # Display success message
        st.success(f"✅ Data loaded successfully! {len(df)} customers found.")
        
        # Show project info
        with st.container():
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.markdown(f"""
                    <div class="project-info">
                        <strong>📊 Dataset Overview</strong><br>
                        Customers: {len(df)} | Features: {len(df.columns)}<br>
                        Memory Usage: {df.memory_usage(deep=True).sum() / 1024:.2f} KB
                    </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                    <div class="project-info">
                        <strong>🎯 Target</strong><br>
                        Customer Segmentation<br>
                        K-Means Clustering
                    </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                    <div class="project-info">
                        <strong>👨‍💻 Developer</strong><br>
                        Ayush Shukla<br>
                        DS & AI Intern
                    </div>
                """, unsafe_allow_html=True)
        
        # Data preview
        with st.expander("📋 Data Preview", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
            st.caption(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
            
            # Show column info
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.values,
                'Non-Null': df.notnull().sum().values,
                'Null %': (df.isnull().sum() / len(df) * 100).values
            })
            st.dataframe(col_info, use_container_width=True)
        
        # Feature selection
        available_features = [col for col in default_features if col in df.columns]
        
        if not available_features:
            st.warning("⚠️ No default features found. Please check your data columns.")
            st.stop()
        
        selected_features = st.multiselect(
            "Select features for clustering",
            options=available_features,
            default=available_features[:4] if len(available_features) >= 4 else available_features,
            help="Choose the features that will be used for customer segmentation"
        )
        
        if run_clustering and selected_features:
            with st.spinner("🔄 Running clustering algorithm... Please wait..."):
                # Prepare data
                X = df[selected_features].copy()
                
                # Handle missing values
                X = X.fillna(X.mean())
                
                # Scale features
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)
                st.session_state.scaler = scaler
                
                # Apply K-Means
                kmeans = KMeans(
                    n_clusters=n_clusters,
                    random_state=42,
                    n_init=10,
                    max_iter=300
                )
                df['cluster'] = kmeans.fit_predict(X_scaled)
                st.session_state.kmeans_model = kmeans
                
                # Calculate metrics
                silhouette = silhouette_score(X_scaled, df['cluster'])
                inertia = kmeans.inertia_
                
                st.session_state.df = df
                st.session_state.clustered = True
                
                # Display metrics
                st.markdown("### 📊 Clustering Performance Metrics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{n_clusters}</div>
                            <div class="metric-label">Number of Clusters</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{silhouette:.3f}</div>
                            <div class="metric-label">Silhouette Score</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{inertia:,.0f}</div>
                            <div class="metric-label">Inertia</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                with col4:
                    st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{len(df)}</div>
                            <div class="metric-label">Customers Segmented</div>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.success("✅ Clustering completed successfully!")
                
                # Tabs for different views
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📊 Cluster Distribution",
                    "🎨 Visualizations",
                    "📈 Cluster Profiles",
                    "🎯 Marketing Strategies",
                    "💾 Download Results"
                ])
                
                # Tab 1: Cluster Distribution
                with tab1:
                    st.markdown('<div class="section-header">📊 Cluster Distribution</div>', unsafe_allow_html=True)
                    
                    cluster_counts = df['cluster'].value_counts().sort_index()
                    
                    col1, col2 = st.columns([2, 1])
                    
                    with col1:
                        # Bar chart
                        fig, ax = plt.subplots(figsize=(10, 6))
                        colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a']
                        bars = ax.bar(cluster_counts.index, cluster_counts.values, 
                                    color=colors[:len(cluster_counts)], alpha=0.8)
                        ax.set_title('Number of Customers per Cluster', fontsize=16, fontweight='bold')
                        ax.set_xlabel('Cluster', fontsize=12)
                        ax.set_ylabel('Number of Customers', fontsize=12)
                        ax.grid(True, alpha=0.3)
                        
                        # Add value labels on bars
                        for bar in bars:
                            height = bar.get_height()
                            ax.text(bar.get_x() + bar.get_width()/2., height,
                                   f'{int(height)}', ha='center', va='bottom', fontweight='bold')
                        
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        # Pie chart
                        fig, ax = plt.subplots(figsize=(8, 8))
                        wedges, texts, autotexts = ax.pie(
                            cluster_counts.values,
                            labels=[f'Cluster {i}' for i in cluster_counts.index],
                            autopct='%1.1f%%',
                            colors=colors[:len(cluster_counts)],
                            startangle=90,
                            textprops={'fontsize': 12}
                        )
                        ax.set_title('Customer Distribution by Cluster', fontsize=16, fontweight='bold')
                        st.pyplot(fig)
                        plt.close()
                    
                    # Cluster summary table
                    st.markdown("### 📋 Cluster Summary")
                    summary_df = pd.DataFrame({
                        'Cluster': cluster_counts.index,
                        'Count': cluster_counts.values,
                        'Percentage': (cluster_counts.values / len(df) * 100).round(1)
                    })
                    summary_df['Percentage'] = summary_df['Percentage'].astype(str) + '%'
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)
                
                # Tab 2: Visualizations
                with tab2:
                    st.markdown('<div class="section-header">🎨 Cluster Visualizations</div>', unsafe_allow_html=True)
                    
                    # PCA Visualization
                    st.markdown("### 🔍 PCA - 2D Visualization")
                    pca = PCA(n_components=2)
                    X_pca = pca.fit_transform(X_scaled)
                    df['pca1'] = X_pca[:, 0]
                    df['pca2'] = X_pca[:, 1]
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig, ax = plt.subplots(figsize=(10, 8))
                        scatter = ax.scatter(df['pca1'], df['pca2'], 
                                           c=df['cluster'], cmap='viridis', 
                                           alpha=0.6, s=50)
                        ax.set_xlabel('First Principal Component', fontsize=12)
                        ax.set_ylabel('Second Principal Component', fontsize=12)
                        ax.set_title('Customer Segmentation (PCA)', fontsize=14, fontweight='bold')
                        plt.colorbar(scatter, label='Cluster')
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        # Interactive plot with Plotly
                        fig = px.scatter(
                            df, x='pca1', y='pca2', 
                            color='cluster', 
                            title='Interactive PCA Visualization',
                            labels={'pca1': 'PC1', 'pca2': 'PC2'},
                            color_continuous_scale='viridis'
                        )
                        fig.update_traces(marker=dict(size=10, opacity=0.7))
                        st.plotly_chart(fig, use_container_width=True)
                    
                    # Feature correlation heatmap
                    st.markdown("### 🔥 Feature Correlation Heatmap")
                    fig, ax = plt.subplots(figsize=(12, 10))
                    corr_matrix = df[selected_features].corr()
                    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                               center=0, fmt='.2f', square=True, linewidths=0.5, ax=ax)
                    ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
                    st.pyplot(fig)
                    plt.close()
                
                # Tab 3: Cluster Profiles
                with tab3:
                    st.markdown('<div class="section-header">📈 Cluster Profiles</div>', unsafe_allow_html=True)
                    
                    cluster_means = df.groupby('cluster')[selected_features].mean()
                    
                    # Display profiles as cards
                    for cluster in range(n_clusters):
                        with st.expander(f"📊 Cluster {cluster} Profile", expanded=(cluster==0)):
                            profile = cluster_means.iloc[cluster]
                            
                            col1, col2 = st.columns([2, 1])
                            
                            with col1:
                                st.markdown(f"""
                                    <div class="cluster-card">
                                        <div class="cluster-title">🎯 Segment Characteristics</div>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                # Display metrics in grid
                                cols = st.columns(3)
                                for idx, (feature, value) in enumerate(profile.items()):
                                    with cols[idx % 3]:
                                        st.metric(
                                            label=feature.replace('_', ' ').title(),
                                            value=f"{value:.2f}",
                                            delta=f"±{df[df['cluster']==cluster][feature].std():.2f}"
                                        )
                            
                            with col2:
                                # Cluster size
                                count = len(df[df['cluster']==cluster])
                                pct = count / len(df) * 100
                                st.metric("📊 Cluster Size", f"{count} customers", f"{pct:.1f}%")
                    
                    # Radar Chart
                    st.markdown("### 🎯 Radar Chart - Cluster Comparison")
                    
                    # Normalize for radar chart
                    cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
                    
                    categories = selected_features
                    N = len(categories)
                    angles = [n / float(N) * 2 * pi for n in range(N)]
                    angles += angles[:1]
                    
                    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
                    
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
                    ax.set_title('Cluster Profiles Comparison (Normalized)', size=16, fontweight='bold', pad=20)
                    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
                    
                    st.pyplot(fig)
                    plt.close()
                
                # Tab 4: Marketing Strategies
                with tab4:
                    st.markdown('<div class="section-header">🎯 Marketing Strategies</div>', unsafe_allow_html=True)
                    
                    st.info("""
                        💡 **AI-Powered Marketing Strategy Recommendations**
                        
                        Based on the cluster analysis, here are personalized marketing strategies for each customer segment.
                    """)
                    
                    for cluster in range(n_clusters):
                        profile = cluster_means.iloc[cluster]
                        
                        # Determine segment type and strategy
                        if 'spending_score' in selected_features and 'purchase_frequency' in selected_features:
                            if profile.get('spending_score', 0) > 70 and profile.get('purchase_frequency', 0) > 5:
                                segment_type = "⭐ Premium Loyal Customers"
                                strategy = "Loyalty rewards, VIP programs, early access"
                                focus = "Retention and Loyalty Rewards"
                                channels = ["Email", "Mobile App", "SMS", "Personalized Offers"]
                                messaging = "Exclusive VIP offers, early access to new products, loyalty points"
                                offers = "Premium membership, referral bonuses, birthday rewards"
                            elif profile.get('spending_score', 0) > 70:
                                segment_type = "💰 High-Value Occasional Buyers"
                                strategy = "Increase frequency with special promotions"
                                focus = "Increase Purchase Frequency"
                                channels = ["Email", "Social Media", "Retargeting Ads"]
                                messaging = "Special promotions, limited-time offers, product recommendations"
                                offers = "Combo deals, free shipping on next purchase"
                            elif profile.get('spending_score', 0) < 40 and profile.get('purchase_frequency', 0) > 3:
                                segment_type = "🛍️ Budget-Conscious Frequent Shoppers"
                                strategy = "Upsell with bundles and loyalty points"
                                focus = "Upsell and Cross-sell"
                                channels = ["Email", "In-app notifications", "WhatsApp"]
                                messaging = "Affordable options, bundle offers, loyalty points"
                                offers = "Discount coupons, membership points, referral program"
                            else:
                                segment_type = "📱 Low Engagement Customers"
                                strategy = "Re-engagement campaigns and special offers"
                                focus = "Re-engagement and Reactivation"
                                channels = ["SMS", "Push Notifications", "Email"]
                                messaging = "We miss you! Special comeback offers"
                                offers = "First purchase discount, free trial, limited-time deals"
                        else:
                            segment_type = f"📊 Segment {cluster}"
                            strategy = "Standard marketing approach"
                            focus = "General Marketing"
                            channels = ["Email", "Social Media", "Website"]
                            messaging = "Standard promotional messages"
                            offers = "Standard discounts and promotions"
                        
                        with st.expander(f"🎯 Cluster {cluster}: {segment_type}", expanded=(cluster==0)):
                            col1, col2 = st.columns([2, 1])
                            
                            with col1:
                                st.markdown(f"""
                                    <div style="background:#f8f9fa;padding:1rem;border-radius:8px;border-left:4px solid #667eea;">
                                        <h4>📊 Segment Profile</h4>
                                """, unsafe_allow_html=True)
                                for feature, value in profile.items():
                                    st.markdown(f"- **{feature.replace('_', ' ').title()}:** {value:.2f}")
                                st.markdown("</div>", unsafe_allow_html=True)
                                
                                st.markdown(f"""
                                    <div style="background:#e8f5e9;padding:1rem;border-radius:8px;border-left:4px solid #43a047;margin-top:1rem;">
                                        <h4>🎯 Marketing Strategy</h4>
                                        <p><strong>Focus:</strong> {focus}</p>
                                        <p><strong>Strategy:</strong> {strategy}</p>
                                        <p><strong>Messaging:</strong> {messaging}</p>
                                        <p><strong>Offers:</strong> {offers}</p>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            with col2:
                                count = len(df[df['cluster']==cluster])
                                pct = count / len(df) * 100
                                st.markdown(f"""
                                    <div style="background:#e3f2fd;padding:1rem;border-radius:8px;text-align:center;border-left:4px solid #1e88e5;">
                                        <h4>📊 Segment Size</h4>
                                        <p style="font-size:2rem;font-weight:bold;color:#1e88e5;">{count}</p>
                                        <p>Customers ({pct:.1f}%)</p>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                st.markdown(f"""
                                    <div style="background:#fff3e0;padding:1rem;border-radius:8px;text-align:center;border-left:4px solid #fb8c00;margin-top:1rem;">
                                        <h4>📢 Recommended Channels</h4>
                                        <p>{', '.join(channels)}</p>
                                    </div>
                                """, unsafe_allow_html=True)
                    
                    # Download strategies
                    strategy_df = pd.DataFrame({
                        'Cluster': list(range(n_clusters)),
                        'Segment_Type': [f"Segment {i}" for i in range(n_clusters)],
                        'Focus': [focus for _ in range(n_clusters)],
                        'Strategy': [strategy for _ in range(n_clusters)],
                        'Channels': [', '.join(channels) for _ in range(n_clusters)]
                    })
                    
                    csv_strategy = strategy_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Marketing Strategies (CSV)",
                        data=csv_strategy,
                        file_name=f"marketing_strategies_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                # Tab 5: Download Results
                with tab5:
                    st.markdown('<div class="section-header">💾 Download Results</div>', unsafe_allow_html=True)
                    
                    st.info("""
                        📥 **Download your segmentation results**
                        
                        You can download the cluster assignments and analysis results for further use.
                    """)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Prepare download data
                        download_df = df[['cluster'] + selected_features].copy()
                        if 'customer_id' in df.columns:
                            download_df['customer_id'] = df['customer_id']
                        
                        csv = download_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Cluster Assignments (CSV)",
                            data=csv,
                            file_name=f"customer_clusters_{datetime.now().strftime('%Y%m%d')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    
                    with col2:
                        # Download summary report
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
                            file_name=f"segmentation_report_{datetime.now().strftime('%Y%m%d')}.txt",
                            mime="text/plain",
                            use_container_width=True
                        )
                    
                    # Visualizations download
                    st.markdown("### 📊 Download Visualizations")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        cluster_counts.plot(kind='bar', ax=ax, color='skyblue')
                        ax.set_title('Cluster Distribution')
                        ax.set_xlabel('Cluster')
                        ax.set_ylabel('Count')
                        st.pyplot(fig)
                        plt.close()
                    
                    with col2:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        corr_matrix = df[selected_features].corr()
                        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
                        ax.set_title('Correlation Matrix')
                        st.pyplot(fig)
                        plt.close()
                    
                    with col3:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        for cluster in range(n_clusters):
                            cluster_data = df[df['cluster'] == cluster][selected_features[0] if selected_features else 'age']
                            ax.hist(cluster_data, alpha=0.5, label=f'Cluster {cluster}', bins=20)
                        ax.set_title(f'Distribution by Cluster')
                        ax.set_xlabel(selected_features[0] if selected_features else 'Feature')
                        ax.legend()
                        st.pyplot(fig)
                        plt.close()
                
    except Exception as e:
        st.error(f"❌ Error processing data: {str(e)}")
        st.info("Please check your data format and try again.")
        
else:
    # Welcome screen when no data is uploaded
    st.markdown("""
        <div style="text-align:center;padding:3rem;background:#f8f9fa;border-radius:10px;margin:2rem 0;">
            <h2 style="color:#667eea;">🚀 Welcome to Customer Segmentation Dashboard</h2>
            <p style="font-size:1.2rem;color:#666;">Upload your customer data to get started with AI-powered segmentation</p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
            <div style="background:white;padding:2rem;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,0.1);">
                <h3 style="text-align:center;">📋 How It Works</h3>
                <ol>
                    <li><strong>Upload Data</strong> - Upload your customer CSV file</li>
                    <li><strong>Select Features</strong> - Choose attributes for clustering</li>
                    <li><strong>Run Segmentation</strong> - K-Means clustering algorithm</li>
                    <li><strong>Analyze Results</strong> - Explore clusters and insights</li>
                    <li><strong>Get Strategies</strong> - AI-powered marketing recommendations</li>
                </ol>
            </div>
        """, unsafe_allow_html=True)
    
    # Sample data generation
    st.markdown("### 🎲 Generate Sample Data")
    if st.button("📊 Generate Sample Customer Data", use_container_width=True):
        with st.spinner("Generating sample data..."):
            np.random.seed(42)
            n_samples = 500
            
            sample_data = {
                'customer_id': range(1, n_samples + 1),
                'age': np.random.normal(40, 15, n_samples).astype(int),
                'annual_income': np.random.normal(50000, 20000, n_samples).astype(int),
                'spending_score': np.random.normal(50, 25, n_samples).astype(int),
                'purchase_frequency': np.random.poisson(5, n_samples),
                'avg_order_value': np.random.normal(100, 50, n_samples).astype(int),
                'days_since_last_purchase': np.random.exponential(30, n_samples).astype(int),
                'loyalty_years': np.random.exponential(3, n_samples).astype(int)
            }
            
            df_sample = pd.DataFrame(sample_data)
            df_sample['spending_score'] = (df_sample['annual_income'] / 1000 + 
                                          df_sample['purchase_frequency'] * 5 + 
                                          np.random.normal(0, 10, n_samples)).astype(int)
            df_sample['spending_score'] = df_sample['spending_score'].clip(1, 100)
            df_sample['avg_order_value'] = (df_sample['annual_income'] / 500 + 
                                           np.random.normal(0, 20, n_samples)).astype(int)
            df_sample['avg_order_value'] = df_sample['avg_order_value'].clip(10, 300)
            
            st.session_state.df = df_sample
            
            # Create download button for sample data
            csv = df_sample.to_csv(index=False)
            st.download_button(
                label="📥 Download Sample Data (CSV)",
                data=csv,
                file_name=f"sample_customer_data_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            st.success(f"✅ Sample data generated! {len(df_sample)} customers.")
            st.dataframe(df_sample.head(10), use_container_width=True)

# Footer
st.markdown("""
    <div class="footer">
        <p>
            <strong>© 2024 Ayush Shukla</strong> | 
            Data Science & Artificial Intelligence Internship | 
            IIT Jammu
        </p>
        <p style="font-size:0.8rem;opacity:0.7;">
            Built with ❤️ using Streamlit | Customer Segmentation for Targeted Marketing
        </p>
    </div>
""", unsafe_allow_html=True)