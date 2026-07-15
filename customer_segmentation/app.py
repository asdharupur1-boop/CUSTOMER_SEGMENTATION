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
from sklearn.metrics import silhouette_score, confusion_matrix, roc_curve, auc, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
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

# Custom CSS
st.markdown("""
    <style>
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
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #333;
        border-bottom: 3px solid #667eea;
        padding-bottom: 0.5rem;
        margin: 2rem 0 1.5rem 0;
    }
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
    .cluster-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #667eea;
    }
    .footer {
        text-align: center;
        padding: 2rem 0;
        margin-top: 3rem;
        border-top: 1px solid #e0e0e0;
        color: #666;
        font-size: 0.9rem;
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
if 'manual_entry' not in st.session_state:
    st.session_state.manual_entry = []

# Sidebar
with st.sidebar:
    st.markdown("### 👤 Project Information")
    st.info("""
    👨‍🎓 **Name:** Ayush Shukla  
    🎓 **Program:** Data Science & AI Internship  
    🏫 **Institute:** IIT Jammu  
    📊 **Project:** Individual Project
    """)
    
    st.markdown("---")
    
    # Data Source Selection
    st.markdown("### 📊 Data Input")
    data_source = st.radio(
        "Select Data Source",
        ["Upload CSV", "Manual Entry", "Sample Data"],
        help="Choose how to input customer data"
    )
    
    st.markdown("---")
    
    if data_source == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload Customer Data (CSV)",
            type=['csv'],
            help="Upload a CSV file with customer data"
        )
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.session_state.df = df
            st.success(f"✅ Loaded {len(df)} customers")
    
    elif data_source == "Manual Entry":
        st.markdown("### ✏️ Manual Customer Entry")
        st.markdown("Enter customer details manually:")
        
        # Input fields
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", 18, 80, 35)
            annual_income = st.number_input("Annual Income ($)", 15000, 150000, 50000)
            spending_score = st.slider("Spending Score (1-100)", 1, 100, 50)
            purchase_frequency = st.number_input("Purchase Frequency (per month)", 0, 20, 5)
        with col2:
            avg_order_value = st.number_input("Avg Order Value ($)", 10, 300, 100)
            days_since_purchase = st.number_input("Days Since Last Purchase", 0, 180, 30)
            loyalty_years = st.number_input("Loyalty Years", 0, 15, 3)
            satisfaction_score = st.slider("Satisfaction Score (1-5)", 1.0, 5.0, 4.0, 0.1)
        
        if st.button("➕ Add Customer", use_container_width=True):
            customer = {
                'age': age,
                'annual_income': annual_income,
                'spending_score': spending_score,
                'purchase_frequency': purchase_frequency,
                'avg_order_value': avg_order_value,
                'days_since_last_purchase': days_since_purchase,
                'loyalty_years': loyalty_years,
                'satisfaction_score': satisfaction_score
            }
            st.session_state.manual_entry.append(customer)
            st.success(f"✅ Customer added! Total: {len(st.session_state.manual_entry)}")
        
        # Show manual entries
        if st.session_state.manual_entry:
            st.markdown("### 📋 Manual Entries")
            manual_df = pd.DataFrame(st.session_state.manual_entry)
            st.dataframe(manual_df, use_container_width=True)
            
            if st.button("📊 Use Manual Data", use_container_width=True):
                st.session_state.df = manual_df
                st.success(f"✅ Using {len(manual_df)} manually entered customers")
    
    else:  # Sample Data
        if st.button("📊 Generate Sample Data", use_container_width=True):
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
                'loyalty_years': np.random.exponential(3, n_samples).astype(int),
                'satisfaction_score': np.random.normal(4, 1, n_samples).clip(1, 5)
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
            st.success(f"✅ Generated {len(df_sample)} sample customers")
    
    st.markdown("---")
    
    # Model Parameters
    if st.session_state.df is not None:
        st.markdown("### ⚙️ Model Parameters")
        n_clusters = st.slider(
            "Number of Clusters (k)",
            min_value=2,
            max_value=8,
            value=4,
            help="Select the number of customer segments"
        )
        
        # Feature selection
        default_features = ['age', 'annual_income', 'spending_score', 
                           'purchase_frequency', 'avg_order_value', 
                           'days_since_last_purchase', 'loyalty_years']
        
        available_features = [col for col in default_features if col in st.session_state.df.columns]
        
        if available_features:
            selected_features = st.multiselect(
                "Select Features",
                options=available_features,
                default=available_features[:4] if len(available_features) >= 4 else available_features
            )
        
        run_clustering = st.button("🚀 Run Segmentation", use_container_width=True)

# Main Content
if st.session_state.df is not None:
    df = st.session_state.df.copy()
    
    # Display dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📊 Total Customers", len(df))
    with col2:
        st.metric("📈 Features", len(df.columns))
    with col3:
        st.metric("🔢 Data Points", df.size)
    
    # Data preview
    with st.expander("📋 Data Preview", expanded=False):
        st.dataframe(df.head(10), use_container_width=True)
    
    # Run clustering
    if 'run_clustering' in locals() and run_clustering and selected_features:
        with st.spinner("🔄 Running clustering algorithm..."):
            # Prepare data
            X = df[selected_features].copy()
            X = X.fillna(X.mean())
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            st.session_state.scaler = scaler
            
            # Apply K-Means
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            df['cluster'] = kmeans.fit_predict(X_scaled)
            st.session_state.kmeans_model = kmeans
            
            # Calculate metrics
            silhouette = silhouette_score(X_scaled, df['cluster'])
            inertia = kmeans.inertia_
            
            st.session_state.df = df
            st.session_state.clustered = True
            
            # Display metrics
            st.markdown("### 📊 Performance Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{n_clusters}</div>
                        <div class="metric-label">Clusters</div>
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
                        <div class="metric-label">Customers</div>
                    </div>
                """, unsafe_allow_html=True)
            
            st.success("✅ Clustering completed successfully!")
            
            # Create tabs for all visualizations
            tabs = st.tabs([
                "📊 Cluster Distribution",
                "📈 Cluster Analysis",
                "🎨 Visualizations",
                "🎯 Marketing Strategies",
                "📊 ROC & Confusion Matrix",
                "💾 Download Results"
            ])
            
            # Tab 1: Cluster Distribution
            with tabs[0]:
                st.markdown('<div class="section-header">📊 Cluster Distribution</div>', unsafe_allow_html=True)
                
                cluster_counts = df['cluster'].value_counts().sort_index()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Bar chart
                    fig, ax = plt.subplots(figsize=(10, 6))
                    colors = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a']
                    bars = ax.bar(cluster_counts.index, cluster_counts.values, 
                                color=colors[:len(cluster_counts)], alpha=0.8,
                                edgecolor='black', linewidth=1.5)
                    ax.set_title('Number of Customers per Cluster', fontsize=16, fontweight='bold')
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
                    ax.set_title('Customer Distribution', fontsize=16, fontweight='bold')
                    st.pyplot(fig)
                    plt.close()
                
                # Cluster summary
                summary_df = pd.DataFrame({
                    'Cluster': cluster_counts.index,
                    'Count': cluster_counts.values,
                    'Percentage': (cluster_counts.values / len(df) * 100).round(1)
                })
                summary_df['Percentage'] = summary_df['Percentage'].astype(str) + '%'
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
            
            # Tab 2: Cluster Analysis
            with tabs[1]:
                st.markdown('<div class="section-header">📈 Cluster Analysis</div>', unsafe_allow_html=True)
                
                cluster_means = df.groupby('cluster')[selected_features].mean()
                
                # Radar Chart
                st.markdown("### 🎯 Cluster Profiles (Radar Chart)")
                cluster_means_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
                
                categories = selected_features
                N = len(categories)
                angles = [n / float(N) * 2 * pi for n in range(N)]
                angles += angles[:1]
                
                fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(projection='polar'))
                
                for cluster in range(n_clusters):
                    values = cluster_means_norm.iloc[cluster].values.flatten().tolist()
                    values += values[:1]
                    ax.plot(angles, values, 'o-', linewidth=2, 
                           label=f'Cluster {cluster}', color=colors[cluster % len(colors)])
                    ax.fill(angles, values, alpha=0.15, color=colors[cluster % len(colors)])
                
                ax.set_xticks(angles[:-1])
                ax.set_xticklabels([c.replace('_', ' ').title() for c in categories], size=10)
                ax.set_ylim(0, 1)
                ax.set_title('Cluster Profiles Comparison', size=16, fontweight='bold', pad=20)
                ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
                
                st.pyplot(fig)
                plt.close()
                
                # Detailed cluster profiles
                st.markdown("### 📊 Detailed Cluster Profiles")
                for cluster in range(n_clusters):
                    with st.expander(f"📊 Cluster {cluster} Details", expanded=(cluster==0)):
                        profile = cluster_means.iloc[cluster]
                        count = len(df[df['cluster']==cluster])
                        pct = count / len(df) * 100
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**Size:** {count} customers ({pct:.1f}%)")
                            for feature, value in profile.items():
                                st.metric(
                                    label=feature.replace('_', ' ').title(),
                                    value=f"{value:.2f}",
                                    delta=f"±{df[df['cluster']==cluster][feature].std():.2f}"
                                )
                        
                        with col2:
                            # Distribution plot for this cluster
                            fig, ax = plt.subplots(figsize=(8, 5))
                            for feat in selected_features[:3]:
                                sns.kdeplot(df[df['cluster']==cluster][feat], 
                                          label=feat, ax=ax, fill=True, alpha=0.3)
                            ax.set_title(f'Feature Distribution - Cluster {cluster}')
                            ax.legend()
                            st.pyplot(fig)
                            plt.close()
            
            # Tab 3: Visualizations
            with tabs[2]:
                st.markdown('<div class="section-header">🎨 Advanced Visualizations</div>', unsafe_allow_html=True)
                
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
                    # Interactive Plotly
                    fig = px.scatter(
                        df, x='pca1', y='pca2', 
                        color='cluster', 
                        title='Interactive PCA Visualization',
                        labels={'pca1': 'PC1', 'pca2': 'PC2'},
                        color_continuous_scale='viridis'
                    )
                    fig.update_traces(marker=dict(size=10, opacity=0.7))
                    st.plotly_chart(fig, use_container_width=True)
                
                # Correlation Heatmap
                st.markdown("### 🔥 Correlation Heatmap")
                fig, ax = plt.subplots(figsize=(12, 10))
                corr_matrix = df[selected_features].corr()
                mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
                sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', 
                           center=0, fmt='.2f', square=True, linewidths=0.5, ax=ax)
                ax.set_title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
                st.pyplot(fig)
                plt.close()
                
                # Pairplot
                st.markdown("### 📊 Pairplot Distribution")
                fig = sns.pairplot(df[selected_features[:4] + ['cluster']], 
                                 hue='cluster', palette='viridis', height=3)
                st.pyplot(fig)
                plt.close()
            
            # Tab 4: Marketing Strategies
            with tabs[3]:
                st.markdown('<div class="section-header">🎯 Marketing Strategies</div>', unsafe_allow_html=True)
                
                st.info("💡 AI-Powered Marketing Strategy Recommendations")
                
                for cluster in range(n_clusters):
                    profile = cluster_means.iloc[cluster]
                    
                    # Determine segment type
                    if 'spending_score' in selected_features and 'purchase_frequency' in selected_features:
                        if profile.get('spending_score', 0) > 70 and profile.get('purchase_frequency', 0) > 5:
                            segment_type = "⭐ Premium Loyal Customers"
                            strategy = "VIP programs, early access, exclusive events"
                        elif profile.get('spending_score', 0) > 70:
                            segment_type = "💰 High-Value Occasional Buyers"
                            strategy = "Promotional campaigns, retargeting ads, combo deals"
                        elif profile.get('spending_score', 0) < 40 and profile.get('purchase_frequency', 0) > 3:
                            segment_type = "🛍️ Budget-Conscious Frequent Shoppers"
                            strategy = "Bundle offers, loyalty points, referral programs"
                        else:
                            segment_type = "📱 Low Engagement Customers"
                            strategy = "Re-engagement campaigns, comeback offers"
                    else:
                        segment_type = f"📊 Segment {cluster}"
                        strategy = "Standard marketing approach"
                    
                    with st.expander(f"🎯 Cluster {cluster}: {segment_type}", expanded=(cluster==0)):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.markdown(f"""
                                <div class="cluster-card">
                                    <h4>📊 Segment Profile</h4>
                            """, unsafe_allow_html=True)
                            for feature, value in profile.items():
                                st.markdown(f"- **{feature.replace('_', ' ').title()}:** {value:.2f}")
                            st.markdown("</div>", unsafe_allow_html=True)
                            
                            st.markdown(f"""
                                <div style="background:#e8f5e9;padding:1rem;border-radius:8px;border-left:4px solid #43a047;margin-top:1rem;">
                                    <h4>🎯 Strategy</h4>
                                    <p>{strategy}</p>
                                    <p><strong>Focus:</strong> Retention and engagement</p>
                                    <p><strong>Channels:</strong> Email, Mobile App, Social Media</p>
                                </div>
                            """, unsafe_allow_html=True)
                        
                        with col2:
                            count = len(df[df['cluster']==cluster])
                            pct = count / len(df) * 100
                            st.metric("📊 Segment Size", f"{count} customers", f"{pct:.1f}%")
            
            # Tab 5: ROC & Confusion Matrix (Classification)
            with tabs[4]:
                st.markdown('<div class="section-header">📊 ROC & Confusion Matrix</div>', unsafe_allow_html=True)
                
                st.info("""
                    ℹ️ **Classification Metrics for Customer Segmentation**
                    
                    While clustering is unsupervised, we can create a supervised classifier 
                    to predict cluster assignments. This helps validate the segmentation quality.
                """)
                
                # Create a classifier to predict cluster
                X_class = X_scaled
                y_class = df['cluster']
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(
                    X_class, y_class, test_size=0.3, random_state=42, stratify=y_class
                )
                
                # Train Random Forest
                rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
                rf.fit(X_train, y_train)
                y_pred = rf.predict(X_test)
                y_prob = rf.predict_proba(X_test)
                
                # Confusion Matrix
                cm = confusion_matrix(y_test, y_pred)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🔍 Confusion Matrix")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                               xticklabels=[f'Cluster {i}' for i in range(n_clusters)],
                               yticklabels=[f'Cluster {i}' for i in range(n_clusters)])
                    ax.set_xlabel('Predicted', fontsize=12)
                    ax.set_ylabel('Actual', fontsize=12)
                    ax.set_title('Confusion Matrix - Cluster Prediction', fontsize=14, fontweight='bold')
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    # Classification Report
                    st.markdown("### 📊 Classification Report")
                    report = classification_report(y_test, y_pred, 
                                                  target_names=[f'Cluster {i}' for i in range(n_clusters)],
                                                  output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df.round(3), use_container_width=True)
                
                # ROC Curves (One-vs-Rest)
                st.markdown("### 📈 ROC Curves - One vs Rest")
                
                fig, ax = plt.subplots(figsize=(10, 8))
                
                for i in range(n_clusters):
                    # Convert to binary classification for each class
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
                
                # Feature Importance
                st.markdown("### 🎯 Feature Importance")
                feature_importance = pd.DataFrame({
                    'Feature': selected_features,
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
            
            # Tab 6: Download Results
            with tabs[5]:
                st.markdown('<div class="section-header">💾 Download Results</div>', unsafe_allow_html=True)
                
                st.info("📥 Download your segmentation results and analysis")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Download cluster assignments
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

else:
    # Welcome screen
    st.markdown("""
        <div style="text-align:center;padding:3rem;background:#f8f9fa;border-radius:10px;margin:2rem 0;">
            <h2 style="color:#667eea;">🚀 Welcome to Customer Segmentation Dashboard</h2>
            <p style="font-size:1.2rem;color:#666;">
                Upload data, enter manually, or generate sample data to get started
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
            <div style="background:white;padding:1.5rem;border-radius:10px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.1);">
                <h3>📂 Upload CSV</h3>
                <p>Upload your customer data file</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
            <div style="background:white;padding:1.5rem;border-radius:10px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.1);">
                <h3>✏️ Manual Entry</h3>
                <p>Enter customer data manually</p>
            </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
            <div style="background:white;padding:1.5rem;border-radius:10px;text-align:center;box-shadow:0 2px 10px rgba(0,0,0,0.1);">
                <h3>📊 Sample Data</h3>
                <p>Generate sample customer data</p>
            </div>
        """, unsafe_allow_html=True)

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
