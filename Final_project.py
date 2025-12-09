# ============================================================================
# PREDICTIVE ANALYSIS FOR UTTARAKHAND EMPLOYMENT DATA
# COMPLETE PROJECT WITH STREAMLIT DASHBOARD
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
import os

# Set page configuration
st.set_page_config(
    page_title="Uttarakhand Employment Analysis",
    page_icon="🏔️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #2563EB;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .card {
        background-color: #F8FAFC;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .stProgress > div > div > div > div {
        background-color: #4F46E5;
    }
    .info-box {
        background-color: #E0F2FE;
        border-left: 5px solid #0369A1;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .success-box {
        background-color: #D1FAE5;
        border-left: 5px solid #10B981;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .warning-box {
        background-color: #FEF3C7;
        border-left: 5px solid #F59E0B;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 5px;
    }
    .sidebar-button {
        width: 100%;
        margin: 5px 0;
        padding: 10px;
        text-align: left;
        border: none;
        background: #f0f2f6;
        border-radius: 5px;
        cursor: pointer;
        transition: all 0.3s;
    }
    .sidebar-button:hover {
        background: #e2e6ea;
        transform: translateX(5px);
    }
    .sidebar-button.active {
        background: #2563EB;
        color: white;
        font-weight: bold;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state for navigation
if 'current_test_case' not in st.session_state:
    st.session_state.current_test_case = "Test Case 1: Overview & Data Preprocessing"

# ============================================================================
# TEST CASE 1: DATA PREPROCESSING
# ============================================================================

def test_case_1():
    st.markdown('<div class="sub-header">📊 Test Case 1: Data Preprocessing & Introduction</div>', unsafe_allow_html=True)

    # Display test case info
    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Verify dataset structure, identify missing values, remove inconsistencies, 
        and perform initial cleaning as part of understanding Predictive Analytics and Machine Learning basics.

        **What we'll do:**
        1. Load the dataset from your specified path
        2. Display dataset structure and statistics
        3. Handle missing values and duplicates
        4. Create a composite Development Index
        5. Prepare data for further analysis
        """)

    # Load data from your specific path
    @st.cache_data
    def load_data():
        file_path = r"C:\Users\krish\OneDrive\Desktop\predictive analysis\uttrakhand data.csv"

        # Try different encodings if needed
        try:
            data = pd.read_csv(file_path, encoding='utf-8')
        except:
            try:
                data = pd.read_csv(file_path, encoding='latin-1')
            except:
                data = pd.read_csv(file_path, encoding='ISO-8859-1')

        return data

    try:
        data = load_data()
        st.success(f"✅ Dataset loaded successfully from your specified path!")
    except Exception as e:
        st.error(f"❌ Error loading dataset: {str(e)}")
        st.info("Please make sure the file exists at: C:\\Users\\krish\\OneDrive\\Desktop\\predictive analysis\\uttrakhand data.csv")
        return None

    # Display dataset info
    st.markdown("### 📁 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Total Records", f"{len(data):,}")
        st.metric("Number of Features", len(data.columns))
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.metric("Districts", data['district_name'].nunique() if 'district_name' in data.columns else "N/A")
        st.metric("Financial Years", data['fin_year'].nunique() if 'fin_year' in data.columns else "N/A")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        missing_values = data.isnull().sum().sum()
        duplicate_rows = data.duplicated().sum()
        st.metric("Missing Values", missing_values)
        st.metric("Duplicate Rows", duplicate_rows)
        st.markdown('</div>', unsafe_allow_html=True)

    # Data Overview
    st.markdown("### 🔍 Data Overview")
    st.write(f"**Shape:** {data.shape[0]} rows × {data.shape[1]} columns")

    # Show column information
    with st.expander("📋 Column Information"):
        col_info = pd.DataFrame({
            'Column Name': data.columns,
            'Data Type': data.dtypes.values,
            'Missing Values': data.isnull().sum().values,
            'Unique Values': [data[col].nunique() for col in data.columns]
        })
        st.dataframe(col_info, use_container_width=True)

    # Show first few rows
    with st.expander("👀 Preview Data (First 10 rows)"):
        st.dataframe(data.head(10), use_container_width=True)

    # Data cleaning
    st.markdown("### 🧹 Data Cleaning Process")

    progress_bar = st.progress(0)
    status_text = st.empty()

    # Step 1: Handle missing values
    status_text.text("Step 1/4: Handling missing values...")
    numeric_cols = data.select_dtypes(include=[np.number]).columns

    # Show missing value information
    missing_info = data[numeric_cols].isnull().sum()
    if missing_info.sum() > 0:
        st.warning(f"Found {missing_info.sum()} missing values in numeric columns")
        missing_df = pd.DataFrame({
            'Column': missing_info.index,
            'Missing Count': missing_info.values,
            'Percentage': (missing_info.values / len(data) * 100).round(2)
        }).sort_values('Missing Count', ascending=False)
        st.dataframe(missing_df.head(10), use_container_width=True)

    # Fill missing values
    data[numeric_cols] = data[numeric_cols].fillna(data[numeric_cols].median())
    progress_bar.progress(25)

    # Step 2: Remove duplicates
    status_text.text("Step 2/4: Removing duplicate rows...")
    initial_rows = len(data)
    data = data.drop_duplicates()
    final_rows = len(data)
    duplicates_removed = initial_rows - final_rows

    if duplicates_removed > 0:
        st.info(f"Removed {duplicates_removed} duplicate row(s)")
    progress_bar.progress(50)

    # Step 3: Create Development Index
    status_text.text("Step 3/4: Creating Development Index...")

    # Define the required columns for Development Index
    required_cols = [
        'Average_days_of_employment_provided_per_Household',
        'Average_Wage_rate_per_day_per_person',
        'percentage_payments_gererated_within_15_days',
        'Number_of_Completed_Works'
    ]

    # Check if required columns exist
    missing_req_cols = [col for col in required_cols if col not in data.columns]
    if missing_req_cols:
        st.error(f"Missing required columns: {missing_req_cols}")
        st.info("Please check your dataset columns and adjust the Development Index calculation.")
    else:
        # Create Development Index (Composite Score)
        def calculate_development_index(row):
            try:
                # Normalize key metrics (0-100 scale)
                employment_score = (row['Average_days_of_employment_provided_per_Household'] / 100) * 30
                wage_score = (row['Average_Wage_rate_per_day_per_person'] / 300) * 30
                payment_score = (row['percentage_payments_gererated_within_15_days'] / 100) * 20
                completion_score = (row['Number_of_Completed_Works'] / data['Number_of_Completed_Works'].max()) * 20

                return employment_score + wage_score + payment_score + completion_score
            except:
                return np.nan

        data['Development_Index'] = data.apply(calculate_development_index, axis=1)

        # Remove any rows with NaN in Development Index
        data = data.dropna(subset=['Development_Index'])

        # Display Development Index statistics
        st.markdown("#### 📊 Development Index Statistics")
        dev_stats = data['Development_Index'].describe()
        stats_df = pd.DataFrame({
            'Statistic': dev_stats.index,
            'Value': dev_stats.values.round(2)
        })
        st.dataframe(stats_df, use_container_width=True)

    progress_bar.progress(75)

    # Step 4: Data type conversions
    status_text.text("Step 4/4: Finalizing data types...")

    # Convert month to categorical with proper ordering
    if 'month' in data.columns:
        month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        data['month'] = pd.Categorical(data['month'], categories=month_order, ordered=True)

    # Convert categorical columns
    categorical_cols = ['district_name', 'fin_year', 'state_name']
    for col in categorical_cols:
        if col in data.columns:
            data[col] = data[col].astype('category')

    progress_bar.progress(100)
    status_text.text("✅ Data cleaning completed!")

    # Display cleaned data info
    st.markdown('<div class="success-box">', unsafe_allow_html=True)
    st.markdown(f"""
    **✅ Data Cleaning Summary:**
    - Final dataset: **{len(data)} rows × {len(data.columns)} columns**
    - Missing values handled: **{missing_values} values filled**
    - Duplicates removed: **{duplicates_removed} rows**
    - Development Index created successfully
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    # Show sample of cleaned data
    with st.expander("👀 Preview Cleaned Data (First 5 rows)"):
        st.dataframe(data.head(), use_container_width=True)

    return data

# ============================================================================
# TEST CASE 2: MULTIPLE LINEAR REGRESSION
# ============================================================================

def test_case_2(data):
    st.markdown('<div class="sub-header">📈 Test Case 2: Multiple Linear Regression</div>', unsafe_allow_html=True)

    # Display test case info
    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Build a regression model to predict Development Index using multiple indicators 
        and evaluate performance with MAE, MSE, RMSE, and R² Score.

        **What we'll do:**
        1. Select relevant features for regression
        2. Split data into training and testing sets
        3. Train Multiple Linear Regression model
        4. Evaluate model performance
        5. Analyze feature importance
        """)

    # Check if Development Index exists
    if 'Development_Index' not in data.columns:
        st.error("Development Index not found. Please run Test Case 1 first.")
        return

    # Feature selection for regression
    st.markdown("### 🔍 Feature Selection")

    # Define candidate features
    candidate_features = [
        'Average_Wage_rate_per_day_per_person',
        'Total_Households_Worked',
        'Total_Individuals_Worked',
        'Number_of_Completed_Works',
        'percentage_payments_gererated_within_15_days',
        'SC_persondays',
        'ST_persondays',
        'Women_Persondays',
        'Total_Exp',
        'Wages',
        'Total_No_of_Active_Workers'
    ]

    # Filter available features
    available_features = [f for f in candidate_features if f in data.columns]

    if len(available_features) < 3:
        st.error("Not enough features available for regression analysis.")
        return

    # Let user select features
    selected_features = st.multiselect(
        "Select features for regression:",
        available_features,
        default=available_features[:min(5, len(available_features))]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 features for regression analysis.")
        return

    st.info(f"Selected {len(selected_features)} features: {', '.join(selected_features)}")

    # Prepare data
    X = data[selected_features]
    y = data['Development_Index']

    # Check for missing values
    if X.isnull().any().any():
        st.warning("Found missing values in selected features. Filling with median...")
        X = X.fillna(X.median())

    # Split data
    split_ratio = st.slider("Train-Test Split Ratio", 0.1, 0.5, 0.2, 0.05)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=split_ratio, random_state=42)

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    with st.spinner("Training Linear Regression model..."):
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Display metrics in cards
    st.markdown("### 📊 Model Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("MAE", f"{mae:.2f}")
        st.caption("Mean Absolute Error")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("MSE", f"{mse:.2f}")
        st.caption("Mean Squared Error")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("RMSE", f"{rmse:.2f}")
        st.caption("Root Mean Squared Error")
        st.markdown('</div>', unsafe_allow_html=True)

    with col4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("R² Score", f"{r2:.4f}")
        color = "green" if r2 > 0.7 else "orange" if r2 > 0.5 else "red"
        st.caption(f"<span style='color:{color}'>Higher is better</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Interpretation
    if r2 > 0.7:
        st.success("Excellent! The model explains more than 70% of the variance in Development Index.")
    elif r2 > 0.5:
        st.info("Good! The model explains more than 50% of the variance in Development Index.")
    elif r2 > 0.3:
        st.warning("Fair. The model explains more than 30% of the variance.")
    else:
        st.error("Poor model fit. Consider feature engineering or different model.")

    # Visualization
    st.markdown("### 📈 Model Visualization")

    tab1, tab2, tab3 = st.tabs(["Actual vs Predicted", "Residual Analysis", "Feature Importance"])

    with tab1:
        # Actual vs Predicted
        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=y_test,
            y=y_pred,
            mode='markers',
            name='Predictions',
            marker=dict(color='blue', size=8, opacity=0.6),
            hovertemplate='Actual: %{x:.2f}<br>Predicted: %{y:.2f}<extra></extra>'
        ))

        # Add perfect fit line
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            name='Perfect Fit',
            line=dict(color='red', dash='dash', width=2)
        ))

        fig.update_layout(
            title='Actual vs Predicted Values',
            xaxis_title='Actual Development Index',
            yaxis_title='Predicted Development Index',
            height=400,
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        # Residual plot
        residuals = y_test - y_pred

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Residuals vs Predicted', 'Residual Distribution'),
            column_widths=[0.6, 0.4]
        )

        # Residuals vs Predicted
        fig.add_trace(
            go.Scatter(x=y_pred, y=residuals, mode='markers',
                       marker=dict(color='green', size=8, opacity=0.6),
                       name='Residuals'),
            row=1, col=1
        )
        fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)

        # Residual histogram
        fig.add_trace(
            go.Histogram(x=residuals, nbinsx=30, name='Residual Distribution',
                         marker_color='lightblue'),
            row=1, col=2
        )

        fig.update_layout(height=400, showlegend=True)
        fig.update_xaxes(title_text="Predicted Values", row=1, col=1)
        fig.update_yaxes(title_text="Residuals", row=1, col=1)
        fig.update_xaxes(title_text="Residuals", row=1, col=2)
        fig.update_yaxes(title_text="Count", row=1, col=2)

        st.plotly_chart(fig, use_container_width=True)

        # Check for patterns in residuals
        st.markdown("#### 📊 Residual Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Mean Residual", f"{residuals.mean():.4f}")
        with col2:
            st.metric("Residual Std Dev", f"{residuals.std():.4f}")

        if abs(residuals.mean()) > 0.1:
            st.warning("Residuals have significant bias (non-zero mean)")
        if residuals.std() > y_test.std() * 0.5:
            st.warning("Residuals have high variability")

    with tab3:
        # Feature importance
        coeff_df = pd.DataFrame({
            'Feature': selected_features,
            'Coefficient': model.coef_,
            'Absolute_Value': abs(model.coef_)
        }).sort_values('Absolute_Value', ascending=False)

        fig = px.bar(coeff_df, x='Feature', y='Coefficient',
                     color='Coefficient',
                     color_continuous_scale='RdYlGn',
                     title='Feature Importance (Regression Coefficients)',
                     text='Coefficient')
        fig.update_traces(texttemplate='%{text:.4f}', textposition='outside')
        fig.update_layout(
            height=400,
            xaxis_tickangle=-45,
            yaxis_title="Coefficient Value",
            coloraxis_colorbar_title="Coefficient"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Interpretation of coefficients
        st.markdown("#### 📋 Coefficient Interpretation")
        top_features = coeff_df.head(3)
        for idx, row in top_features.iterrows():
            impact = "Positive" if row['Coefficient'] > 0 else "Negative"
            st.write(f"**{row['Feature']}**: {impact} impact on Development Index (Coefficient: {row['Coefficient']:.4f})")

    # Model equation
    st.markdown("### 🧮 Regression Equation")

    equation = f"Development_Index = {model.intercept_:.4f}"
    for feature, coef in zip(selected_features, model.coef_):
        equation += f" + {coef:.4f} × {feature}"

    st.code(equation, language='text')

    # Prediction example
    st.markdown("### 🔮 Make a Prediction")

    with st.expander("Try making a prediction with custom values"):
        col1, col2 = st.columns(2)
        input_values = {}

        for i, feature in enumerate(selected_features):
            col = col1 if i % 2 == 0 else col2
            with col:
                min_val = float(data[feature].min())
                max_val = float(data[feature].max())
                mean_val = float(data[feature].mean())

                input_values[feature] = st.slider(
                    f"{feature}",
                    min_val,
                    max_val,
                    mean_val,
                    help=f"Range: {min_val:.2f} to {max_val:.2f}"
                )

        if st.button("Predict Development Index"):
            # Prepare input
            input_df = pd.DataFrame([input_values])
            input_scaled = scaler.transform(input_df)

            # Make prediction
            prediction = model.predict(input_scaled)[0]

            st.success(f"**Predicted Development Index: {prediction:.2f}**")

            # Show context
            mean_dev = data['Development_Index'].mean()
            if prediction > mean_dev * 1.2:
                st.info("📈 Above average development potential")
            elif prediction < mean_dev * 0.8:
                st.warning("📉 Below average development potential")
            else:
                st.info("📊 Average development potential")

# ============================================================================
# TEST CASE 3: KNN CLASSIFICATION
# ============================================================================

def test_case_3(data):
    st.markdown('<div class="sub-header">🎯 Test Case 3: KNN Classifier</div>', unsafe_allow_html=True)

    # Display test case info
    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Convert Development Index into Low/Medium/High classes and classify using KNN. 
        Evaluate through Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.

        **What we'll do:**
        1. Create development categories (Low/Medium/High)
        2. Split data into training and testing sets
        3. Train K-Nearest Neighbors classifier
        4. Evaluate classification performance
        5. Analyze confusion matrix and classification report
        """)

    # Check if Development Index exists
    if 'Development_Index' not in data.columns:
        st.error("Development Index not found. Please run Test Case 1 first.")
        return

    # Create development categories
    st.markdown("### 📊 Creating Development Categories")

    # Choose classification method
    classification_method = st.radio(
        "Select classification method:",
        ["Quantile-based (equal frequency)", "Fixed thresholds"],
        horizontal=True
    )

    if classification_method == "Quantile-based (equal frequency)":
        data['Development_Category'] = pd.qcut(
            data['Development_Index'],
            q=3,
            labels=['Low', 'Medium', 'High']
        )
        st.info("Using quantile-based classification (equal frequency in each category)")
    else:
        # Define custom thresholds
        low_threshold = st.slider(
            "Low/Medium threshold",
            float(data['Development_Index'].min()),
            float(data['Development_Index'].max()),
            float(data['Development_Index'].quantile(0.33))
        )

        high_threshold = st.slider(
            "Medium/High threshold",
            low_threshold,
            float(data['Development_Index'].max()),
            float(data['Development_Index'].quantile(0.67))
        )

        # Create categories based on thresholds
        conditions = [
            data['Development_Index'] < low_threshold,
            data['Development_Index'] < high_threshold
        ]
        choices = ['Low', 'Medium']
        data['Development_Category'] = np.select(conditions, choices, default='High')
        st.info(f"Using fixed thresholds: Low < {low_threshold:.1f} ≤ Medium < {high_threshold:.1f} ≤ High")

    # Show category distribution
    st.markdown("#### 📈 Category Distribution")

    category_counts = data['Development_Category'].value_counts()
    category_percent = (category_counts / len(data) * 100).round(1)

    col1, col2, col3 = st.columns(3)
    categories = ['Low', 'Medium', 'High']
    colors = ['#EF4444', '#F59E0B', '#10B981']

    for i, category in enumerate(categories):
        with col1 if i == 0 else col2 if i == 1 else col3:
            count = category_counts.get(category, 0)
            percent = category_percent.get(category, 0)
            st.markdown(f'<div class="metric-card" style="background-color: {colors[i]}">', unsafe_allow_html=True)
            st.metric(f"{category} Development", f"{count:,}", f"{percent}%")
            st.markdown('</div>', unsafe_allow_html=True)

    # Feature selection for classification
    st.markdown("### 🔍 Feature Selection for Classification")

    candidate_features = [
        'Average_Wage_rate_per_day_per_person',
        'Total_Households_Worked',
        'Number_of_Completed_Works',
        'percentage_payments_gererated_within_15_days',
        'Women_Persondays',
        'SC_workers_against_active_workers',
        'ST_workers_against_active_workers',
        'Total_Exp',
        'Wages',
        'Total_No_of_Active_Workers'
    ]

    available_features = [f for f in candidate_features if f in data.columns]

    selected_features = st.multiselect(
        "Select features for classification:",
        available_features,
        default=available_features[:min(5, len(available_features))]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 features for classification.")
        return

    # Prepare data
    X = data[selected_features]
    y = data['Development_Category']

    # Handle missing values
    if X.isnull().any().any():
        X = X.fillna(X.median())

    # Split data with stratification
    split_ratio = st.slider("Train-Test Split Ratio", 0.1, 0.5, 0.2, 0.05, key="knn_split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_ratio, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # KNN Parameters
    st.markdown("### ⚙️ KNN Parameters")

    col1, col2, col3 = st.columns(3)
    with col1:
        n_neighbors = st.slider("Number of Neighbors (k)", 1, 20, 5)
    with col2:
        weights = st.selectbox("Weighting", ["uniform", "distance"])
    with col3:
        algorithm = st.selectbox("Algorithm", ["auto", "ball_tree", "kd_tree", "brute"])

    # Train KNN model
    with st.spinner("Training KNN Classifier..."):
        knn = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            algorithm=algorithm
        )
        knn.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = knn.predict(X_test_scaled)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Display metrics
    st.markdown("### 📊 Classification Performance Metrics")

    col1, col2, col3, col4 = st.columns(4)

    metrics_data = [
        ("Accuracy", accuracy, "#3B82F6"),
        ("Precision", precision, "#10B981"),
        ("Recall", recall, "#F59E0B"),
        ("F1 Score", f1, "#EF4444")
    ]

    for i, (metric_name, metric_value, color) in enumerate(metrics_data):
        with col1 if i == 0 else col2 if i == 1 else col3 if i == 2 else col4:
            st.markdown(f'<div class="metric-card" style="background-color: {color}">', unsafe_allow_html=True)
            st.metric(metric_name, f"{metric_value:.4f}")
            st.markdown('</div>', unsafe_allow_html=True)

    # Interpretation
    if accuracy > 0.8:
        st.success("Excellent classification performance!")
    elif accuracy > 0.6:
        st.info("Good classification performance.")
    elif accuracy > 0.4:
        st.warning("Fair classification performance.")
    else:
        st.error("Poor classification performance. Consider feature engineering or different model.")

    # Visualization
    st.markdown("### 📈 Classification Visualizations")

    tab1, tab2, tab3 = st.tabs(["Confusion Matrix", "Classification Report", "Feature Importance"])

    with tab1:
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])

        fig = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale='Blues',
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=['Low', 'Medium', 'High'],
            y=['Low', 'Medium', 'High'],
            title='Confusion Matrix'
        )

        fig.update_layout(
            height=500,
            xaxis_title="Predicted Category",
            yaxis_title="Actual Category"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Calculate percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        st.markdown("#### 📊 Confusion Matrix Analysis")
        st.write("Percentage of correct predictions per class:")

        for i, actual in enumerate(['Low', 'Medium', 'High']):
            correct_percent = cm_percent[i, i]
            st.write(f"- **{actual}**: {correct_percent:.1f}% correctly classified")

    with tab2:
        # Classification Report
        from sklearn.metrics import classification_report
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()

        # Style the dataframe
        styled_df = report_df.style.background_gradient(
            cmap='YlOrRd',
            subset=['precision', 'recall', 'f1-score']
        ).format({
            'precision': '{:.3f}',
            'recall': '{:.3f}',
            'f1-score': '{:.3f}',
            'support': '{:.0f}'
        })

        st.dataframe(styled_df, use_container_width=True)

        # Summary statistics
        st.markdown("#### 📋 Performance Summary by Class")

        for category in ['Low', 'Medium', 'High']:
            if category in report:
                precision_val = report[category]['precision']
                recall_val = report[category]['recall']
                f1_val = report[category]['f1-score']

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(f"{category} Precision", f"{precision_val:.3f}")
                with col2:
                    st.metric(f"{category} Recall", f"{recall_val:.3f}")
                with col3:
                    st.metric(f"{category} F1-Score", f"{f1_val:.3f}")

    with tab3:
        # Feature importance (using correlation)
        st.info("Feature importance for KNN is shown through model-based importance")

        # Calculate correlation with target (encoded)
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)

        feature_importance = []
        for feature in selected_features:
            correlation = np.corrcoef(data[feature], y_encoded)[0, 1]
            feature_importance.append(abs(correlation))

        importance_df = pd.DataFrame({
            'Feature': selected_features,
            'Importance': feature_importance
        }).sort_values('Importance', ascending=False)

        fig = px.bar(
            importance_df,
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='viridis',
            title='Feature Importance (Correlation with Target)'
        )

        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    # Make predictions
    st.markdown("### 🔮 Make a Classification Prediction")

    with st.expander("Try classifying a new observation"):
        col1, col2 = st.columns(2)
        input_values = {}

        for i, feature in enumerate(selected_features):
            col = col1 if i % 2 == 0 else col2
            with col:
                min_val = float(data[feature].min())
                max_val = float(data[feature].max())
                mean_val = float(data[feature].mean())

                input_values[feature] = st.slider(
                    f"{feature}",
                    min_val,
                    max_val,
                    mean_val,
                    key=f"knn_{feature}",
                    help=f"Range: {min_val:.2f} to {max_val:.2f}"
                )

        if st.button("Classify Development Category"):
            # Prepare input
            input_df = pd.DataFrame([input_values])
            input_scaled = scaler.transform(input_df)

            # Make prediction
            prediction = knn.predict(input_scaled)[0]
            probabilities = knn.predict_proba(input_scaled)[0]

            # Display results
            st.markdown("### 📊 Classification Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown(f"**Predicted Category:**")
                if prediction == 'High':
                    st.success(f"## 🟢 {prediction}")
                elif prediction == 'Medium':
                    st.warning(f"## 🟡 {prediction}")
                else:
                    st.error(f"## 🔴 {prediction}")
                st.markdown('</div>', unsafe_allow_html=True)

            with col2:
                # Show probabilities
                prob_df = pd.DataFrame({
                    'Category': ['Low', 'Medium', 'High'],
                    'Probability': probabilities
                })

                fig = px.bar(
                    prob_df,
                    x='Category',
                    y='Probability',
                    color='Probability',
                    color_continuous_scale='RdYlGn',
                    text='Probability'
                )
                fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
                fig.update_layout(height=200, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TEST CASE 4: K-MEANS CLUSTERING (FIXED - NO KNEED MODULE)
# ============================================================================

def test_case_4(data):
    st.markdown('<div class="sub-header">🔍 Test Case 4: K-Means Clustering</div>', unsafe_allow_html=True)

    # Display test case info
    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Perform clustering of districts using K-Means. Analyze separation quality 
        using Silhouette Score and Group Patterns.

        **What we'll do:**
        1. Select features for clustering
        2. Determine optimal number of clusters using Elbow Method
        3. Perform K-Means clustering
        4. Analyze cluster characteristics
        5. Visualize clusters using PCA
        """)

    # Feature selection for clustering
    st.markdown("### 🔍 Feature Selection for Clustering")

    candidate_features = [
        'Average_Wage_rate_per_day_per_person',
        'Average_days_of_employment_provided_per_Household',
        'Total_Households_Worked',
        'percentage_payments_gererated_within_15_days',
        'Women_Persondays',
        'Development_Index',
        'Total_Exp',
        'Wages',
        'Total_Individuals_Worked'
    ]

    available_features = [f for f in candidate_features if f in data.columns]

    selected_features = st.multiselect(
        "Select features for clustering:",
        available_features,
        default=[f for f in ['Development_Index', 'Average_Wage_rate_per_day_per_person',
                             'Average_days_of_employment_provided_per_Household']
                 if f in available_features]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 features for clustering.")
        return

    # Prepare data
    X = data[selected_features].copy()

    # Handle missing values
    if X.isnull().any().any():
        X = X.fillna(X.median())

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Determine optimal k using elbow method
    st.markdown("### 📊 Determining Optimal Number of Clusters")

    max_clusters = min(10, len(X_scaled) - 1)
    inertia = []
    silhouette_scores = []
    k_range = range(2, max_clusters + 1)

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, k in enumerate(k_range):
        status_text.text(f"Calculating for k={k}...")
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertia.append(kmeans.inertia_)
        if len(set(labels)) > 1:
            silhouette_scores.append(silhouette_score(X_scaled, labels))
        else:
            silhouette_scores.append(-1)
        progress_bar.progress(int((i + 1) / len(k_range) * 100))

    # Plot elbow and silhouette
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Elbow Method (Inertia)", "Silhouette Scores"),
        column_widths=[0.5, 0.5]
    )

    fig.add_trace(
        go.Scatter(x=list(k_range), y=inertia, mode='lines+markers', name='Inertia'),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(x=list(k_range), y=silhouette_scores, mode='lines+markers', name='Silhouette Score', line=dict(color='green', width=2)),
        row=1, col=2
    )

    fig.update_xaxes(title_text="Number of Clusters (k)", row=1, col=1)
    fig.update_yaxes(title_text="Inertia", row=1, col=1)
    fig.update_xaxes(title_text="Number of Clusters (k)", row=1, col=2)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    fig.update_layout(height=400, showlegend=True)

    st.plotly_chart(fig, use_container_width=True)

    # Find optimal k based on silhouette
    optimal_k_silhouette = list(k_range)[int(np.argmax(silhouette_scores))]

    # Custom elbow method (no kneed)
    def find_elbow(inertia_values, k_values):
        n_points = len(inertia_values)
        first_point = np.array([k_values[0], inertia_values[0]])
        last_point = np.array([k_values[-1], inertia_values[-1]])
        distances = []

        for i in range(1, n_points - 1):
            point = np.array([k_values[i], inertia_values[i]])
            numerator = abs((last_point[1] - first_point[1]) * point[0] -
                            (last_point[0] - first_point[0]) * point[1] +
                            last_point[0] * first_point[1] -
                            last_point[1] * first_point[0])
            denominator = np.sqrt((last_point[1] - first_point[1]) ** 2 +
                                  (last_point[0] - first_point[0]) ** 2)
            distances.append(numerator / denominator)

        if len(distances) == 0:
            return k_values[0]

        elbow_idx = int(np.argmax(distances)) + 1  # +1 because we skipped first point
        return k_values[elbow_idx]

    optimal_k_elbow = find_elbow(inertia, list(k_range))

    st.markdown(f"**Recommended k based on Elbow Method:** {optimal_k_elbow}")
    st.markdown(f"**Recommended k based on Silhouette Score:** {optimal_k_silhouette}")

    recommended_k = max(optimal_k_elbow, optimal_k_silhouette)

    # Let user choose k
    st.markdown("### 🔢 Select Number of Clusters")
    n_clusters = st.slider(
        "Number of clusters (k)",
        min_value=2,
        max_value=max_clusters,
        value=recommended_k,
        help=f"Recommended: {recommended_k} based on analysis"
    )

    # Perform clustering
    with st.spinner(f"Performing K-Means clustering with {n_clusters} clusters..."):
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)

    data['Cluster'] = cluster_labels

    # Silhouette score
    silhouette_avg = silhouette_score(X_scaled, cluster_labels)

    # Display clustering results
    st.markdown("### 📊 Clustering Results")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Number of Clusters", n_clusters)
        st.markdown('</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Silhouette Score", f"{silhouette_avg:.4f}")
        quality = "Good" if silhouette_avg > 0.5 else "Fair" if silhouette_avg > 0.25 else "Poor"
        st.caption(f"Quality: {quality}")
        st.markdown('</div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Inertia", f"{kmeans.inertia_:.2f}")
        st.markdown('</div>', unsafe_allow_html=True)

    # Cluster distribution
    st.markdown("### 🧮 Cluster Distribution")
    cluster_counts = data['Cluster'].value_counts().sort_index()
    cluster_percent = (cluster_counts / len(data) * 100).round(1)

    fig = px.pie(
        values=cluster_counts.values,
        names=[f"Cluster {i}" for i in cluster_counts.index],
        title="Cluster Distribution",
        color_discrete_sequence=px.colors.sequential.Viridis
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Visualize clusters using PCA
    st.markdown("### 📉 Cluster Visualization (PCA 2D)")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    viz_df = pd.DataFrame({
        'PC1': X_pca[:, 0],
        'PC2': X_pca[:, 1],
        'Cluster': data['Cluster'],
        'District': data['district_name'] if 'district_name' in data.columns else ['Unknown'] * len(data),
        'Development_Index': data['Development_Index'] if 'Development_Index' in data.columns else [0] * len(data)
    })

    exp_var = pca.explained_variance_ratio_

    fig = px.scatter(
        viz_df,
        x='PC1',
        y='PC2',
        color='Cluster',
        hover_data=['District', 'Development_Index'],
        color_continuous_scale='viridis',
        title=f"K-Means Clusters (PCA Reduced) - Explained Variance: PC1 {exp_var[0]*100:.1f}%, PC2 {exp_var[1]*100:.1f}%"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    # Cluster characteristics
    st.markdown("### 📊 Cluster Characteristics Analysis")
    cluster_stats = data.groupby('Cluster')[selected_features].agg(['mean', 'std']).round(2)

    with st.expander("📋 View Detailed Cluster Statistics"):
        st.dataframe(cluster_stats, use_container_width=True)

    # Feature means by cluster
    st.markdown("### 📊 Feature Means by Cluster")
    cluster_means = data.groupby('Cluster')[selected_features].mean()

    fig = go.Figure()
    for i, feature in enumerate(selected_features):
        fig.add_trace(go.Bar(
            name=feature,
            x=[f"Cluster {c}" for c in cluster_means.index],
            y=cluster_means[feature],
            visible=True if i < 3 else "legendonly"
        ))
    fig.update_layout(
        title="Feature Means by Cluster",
        barmode="group",
        height=400,
        xaxis_title="Cluster",
        yaxis_title="Mean Value",
        showlegend=True
    )
    st.plotly_chart(fig, use_container_width=True)

    # Radar chart for normalized features
    st.markdown("### 🧭 Cluster Comparison (Radar Chart)")

    if len(selected_features) >= 3:
        normalized_means = cluster_means.copy()
        for feature in selected_features:
            feature_min = cluster_means[feature].min()
            feature_max = cluster_means[feature].max()
            if feature_max > feature_min:
                normalized_means[feature] = (cluster_means[feature] - feature_min) / (feature_max - feature_min)
            else:
                normalized_means[feature] = 0.5

        fig = go.Figure()
        for cluster in normalized_means.index:
            fig.add_trace(go.Scatterpolar(
                r=normalized_means.loc[cluster].values.tolist(),
                theta=selected_features,
                fill='toself',
                name=f"Cluster {cluster}"
            ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 1])
            ),
            showlegend=True,
            height=500,
            title="Cluster Comparison (Normalized Features)"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Need at least 3 features for radar chart visualization.")

# ============================================================================
# TEST CASE 5: MODEL IMPROVEMENT (K-FOLD, ENSEMBLES)
# ============================================================================

def test_case_5(data):
    st.markdown('<div class="sub-header">🚀 Test Case 5: Model Improvement (K-Fold & Ensembles)</div>', unsafe_allow_html=True)

    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Use K-Fold Cross Validation, Random Forest Bagging, and Gradient Boosting 
        to enhance model accuracy and reduce error.

        **What we'll do:**
        1. Compare different regression models
        2. Implement K-Fold Cross Validation
        3. Apply ensemble methods (Random Forest, Gradient Boosting)
        4. Analyze feature importance
        5. Compare model performance
        """)

    if 'Development_Index' not in data.columns:
        st.error("Development Index not found. Please run Test Case 1 first.")
        return

    st.markdown("### 🔍 Feature Selection for Advanced Regression")

    candidate_features = [
        'Average_Wage_rate_per_day_per_person',
        'Total_Households_Worked',
        'Total_Individuals_Worked',
        'Number_of_Completed_Works',
        'percentage_payments_gererated_within_15_days',
        'SC_persondays',
        'ST_persondays',
        'Women_Persondays',
        'Total_Exp',
        'Wages',
        'Total_No_of_Active_Workers'
    ]

    available_features = [f for f in candidate_features if f in data.columns]

    if len(available_features) < 3:
        st.error("Not enough features available for advanced regression analysis.")
        return

    selected_features = st.multiselect(
        "Select features for advanced regression:",
        available_features,
        default=available_features[:min(6, len(available_features))]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least 2 features.")
        return

    X = data[selected_features]
    y = data['Development_Index']

    if X.isnull().any().any():
        X = X.fillna(X.median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    st.markdown("### ⚙️ K-Fold & Model Settings")

    col1, col2 = st.columns(2)
    with col1:
        n_splits = st.slider("Number of Folds (K)", 3, 10, 5)
    with col2:
        random_state = st.slider("Random State", 0, 100, 42)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, random_state=random_state
        )
    }

    results = []

    with st.spinner("Running K-Fold Cross Validation for all models..."):
        for name, model in models.items():
            scores = cross_val_score(
                model, X_scaled, y, cv=kf, scoring='r2'
            )
            mae_scores = -cross_val_score(
                model, X_scaled, y, cv=kf, scoring='neg_mean_absolute_error'
            )
            results.append({
                "Model": name,
                "Mean R²": scores.mean(),
                "Std R²": scores.std(),
                "Mean MAE": mae_scores.mean()
            })

    results_df = pd.DataFrame(results).sort_values("Mean R²", ascending=False)

    st.markdown("### 📊 Cross-Validation Results")
    st.dataframe(results_df.style.format({
        "Mean R²": "{:.3f}",
        "Std R²": "{:.3f}",
        "Mean MAE": "{:.3f}"
    }), use_container_width=True)

    fig = px.bar(
        results_df,
        x="Model",
        y="Mean R²",
        error_y="Std R²",
        color="Model",
        title="Model Comparison (Mean R² with Std Dev)",
        text="Mean R²"
    )
    fig.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    best_model_name = results_df.iloc[0]['Model']
    st.success(f"Best model based on cross-validated R²: **{best_model_name}**")

    st.markdown("### 🌲 Feature Importance (Tree-Based Models)")

    tree_models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, random_state=random_state
        )
    }

    for model_name, model in tree_models.items():
        with st.spinner(f"Training {model_name} for feature importance..."):
            model.fit(X_scaled, y)

        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            "Feature": selected_features,
            "Importance": importances
        }).sort_values("Importance", ascending=False)

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Feature",
            orientation='h',
            color="Importance",
            color_continuous_scale="viridis",
            title=f"{model_name} Feature Importance"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TEST CASE 6: CORRELATION HEATMAP & RELATIONSHIPS
# ============================================================================

def test_case_6(data):
    st.markdown('<div class="sub-header">📊 Test Case 6: Correlation & Relationships</div>', unsafe_allow_html=True)

    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Explore relationships between key variables using correlation heatmaps, 
        pair plots, and scatter plots.

        **What we'll do:**
        1. Select numeric features
        2. Compute correlation matrix
        3. Visualize heatmap
        4. Inspect pairwise relationships
        """)

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

    st.markdown("### 🔍 Select Variables for Correlation Analysis")

    selected_vars = st.multiselect(
        "Select numeric variables:",
        numeric_cols,
        default=[c for c in ['Development_Index', 'Average_Wage_rate_per_day_per_person',
                             'Average_days_of_employment_provided_per_Household',
                             'Total_Exp', 'Wages']
                 if c in numeric_cols]
    )

    if len(selected_vars) < 2:
        st.warning("Please select at least 2 numeric variables.")
        return

    corr_method = st.selectbox("Correlation Method", ["pearson", "spearman", "kendall"], index=0)

    corr_matrix = data[selected_vars].corr(method=corr_method)

    st.markdown("### 🔥 Correlation Heatmap")

    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        origin="lower",
        aspect="auto",
        title=f"Correlation Heatmap ({corr_method.title()} method)"
    )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 📈 Pairwise Relationships (Scatter)")

    x_var = st.selectbox("X-axis variable", selected_vars)
    y_var = st.selectbox("Y-axis variable", [v for v in selected_vars if v != x_var])

    color_var = st.selectbox(
        "Color by (optional categorical)",
        ["None"] + [c for c in ['district_name', 'fin_year', 'state_name', 'Development_Category'] if c in data.columns],
        index=0
    )

    if color_var == "None":
        fig = px.scatter(
            data,
            x=x_var,
            y=y_var,
            trendline="ols",
            title=f"{y_var} vs {x_var}"
        )
    else:
        fig = px.scatter(
            data,
            x=x_var,
            y=y_var,
            color=color_var,
            trendline="ols",
            title=f"{y_var} vs {x_var} colored by {color_var}"
        )
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TEST CASE 7: DISTRIBUTION & STATISTICAL ANALYSIS (WITH SAFE KDE)
# ============================================================================

def safe_gaussian_kde_1d(series, bw_method=None):
    """
    Safely compute 1D Gaussian KDE for a pandas Series.
    Returns (x, y) grid or (None, None) if KDE is not reliable.
    """
    data_1d = series.dropna().to_numpy()
    if data_1d.size < 5:
        return None, None  # too few points

    std = np.std(data_1d)
    if not np.isfinite(std) or std == 0:
        return None, None  # constant or invalid data

    # Check for very small spread relative to mean scale
    if std < 1e-8 * max(1.0, abs(data_1d.mean())):
        return None, None

    try:
        kde = stats.gaussian_kde(data_1d, bw_method=bw_method)
        x_min, x_max = data_1d.min(), data_1d.max()
        if x_min == x_max:
            x_min -= 1e-6
            x_max += 1e-6
        x = np.linspace(x_min, x_max, 100)
        y = kde(x)
        return x, y
    except Exception:
        return None, None

def test_case_7(data):
    st.markdown('<div class="sub-header">📊 Test Case 7: Distribution & Statistical Analysis</div>', unsafe_allow_html=True)

    with st.expander("📋 Test Case Information"):
        st.markdown("""
        **Objective:** Analyze the distribution of key variables using histograms, KDE, box plots, 
        and statistical summaries.

        **What we'll do:**
        1. Select numeric variables
        2. Plot histograms and KDE (safely)
        3. Show box plots
        4. Display descriptive statistics
        """)

    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

    if not numeric_cols:
        st.error("No numeric columns found in the dataset.")
        return

    st.markdown("### 🔍 Select Variable(s) for Distribution Analysis")

    selected_variables = st.multiselect(
        "Select numeric variables:",
        numeric_cols,
        default=[c for c in ['Development_Index', 'Average_Wage_rate_per_day_per_person',
                             'Average_days_of_employment_provided_per_Household']
                 if c in numeric_cols]
    )

    if len(selected_variables) == 0:
        st.warning("Please select at least one numeric variable.")
        return

    show_kde = st.checkbox("Overlay KDE (smooth density)", value=True)
    show_rug = st.checkbox("Show rug plot", value=False)
    show_outliers = st.checkbox("Show outliers in box plot", value=True)
    show_stats = st.checkbox("Show descriptive statistics", value=True)

    color_seq = px.colors.qualitative.Set2

    for variable in selected_variables:
        st.markdown(f"### 📈 Distribution of `{variable}`")

        var_data = data[variable].dropna()
        if var_data.empty:
            st.info("No non-missing data for this variable.")
            continue

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Histogram / KDE", "Box Plot"),
            column_widths=[0.6, 0.4],
            specs=[[{"secondary_y": True}, {"secondary_y": False}]]
        )

        # Histogram bin calculation (Freedman–Diaconis with safeguards)
        q75, q25 = np.percentile(var_data, [75, 25])
        iqr = q75 - q25
        if iqr <= 0:
            nbins = 30
        else:
            binwidth = 2 * iqr / (len(var_data) ** (1/3))
            if binwidth <= 0:
                nbins = 30
            else:
                nbins = int((var_data.max() - var_data.min()) / binwidth)
                nbins = max(min(nbins, 50), 10)

        # Histogram
        fig.add_trace(
            go.Histogram(
                x=var_data,
                nbinsx=nbins,
                name="Histogram",
                marker=dict(color=color_seq[4] if len(color_seq) > 4 else color_seq[0]),
                opacity=0.7,
                histnorm="probability density" if show_kde else None,
            ),
            row=1,
            col=1,
            secondary_y=False
        )

        # KDE (safe)
        if show_kde:
            x_kde, y_kde = safe_gaussian_kde_1d(var_data)
            if x_kde is not None:
                fig.add_trace(
                    go.Scatter(
                        x=x_kde,
                        y=y_kde,
                        mode="lines",
                        name="KDE",
                        line=dict(color="red", width=2),
                    ),
                    row=1,
                    col=1,
                    secondary_y=True
                )
            else:
                st.info(f"KDE not plotted for `{variable}` because the data is constant, nearly constant, or too sparse.")

        # Rug plot
        if show_rug:
            fig.add_trace(
                go.Scatter(
                    x=var_data,
                    y=[0] * len(var_data),
                    mode="markers",
                    name="Rug",
                    marker=dict(color="black", size=3, opacity=0.3, symbol="line-ns-open")
                ),
                row=1,
                col=1,
                secondary_y=False
            )

        # Box plot
        fig.add_trace(
            go.Box(
                y=var_data,
                name=variable,
                marker=dict(color=color_seq[6] if len(color_seq) > 6 else color_seq[-1]),
                boxpoints='suspectedoutliers' if show_outliers else False
            ),
            row=1,
            col=2
        )

        # Layout updates
        fig.update_layout(
            height=400,
            showlegend=True,
            barmode="overlay"
        )
        fig.update_xaxes(title_text=variable, row=1, col=1)
        fig.update_yaxes(title_text="Frequency / Density", row=1, col=1)
        fig.update_yaxes(title_text=variable, row=1, col=2)

        st.plotly_chart(fig, use_container_width=True)

        # Additional distribution stats
        skewness = var_data.skew()
        kurtosis = var_data.kurt()

        st.markdown("#### 📊 Distribution Characteristics")
        col1, col2 = st.columns(2)
        with col1:
            if abs(skewness) < 0.5:
                skew_label = "Approximately symmetric"
            elif skewness > 0:
                skew_label = "Right-skewed (positive skew)"
            else:
                skew_label = "Left-skewed (negative skew)"
            st.metric("Skewness", f"{skewness:.3f}", skew_label)

        with col2:
            if kurtosis < 0:
                kurt_label = "Platykurtic (light-tailed)"
            elif kurtosis > 0:
                kurt_label = "Leptokurtic (heavy-tailed)"
            else:
                kurt_label = "Mesokurtic (normal-like)"
            st.metric("Kurtosis", f"{kurtosis:.3f}", kurt_label)

        if show_stats:
            st.markdown("#### 📋 Descriptive Statistics")
            stats_data = var_data.describe()
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Count", f"{stats_data['count']:.0f}")
                st.metric("Mean", f"{stats_data['mean']:.2f}")
            with c2:
                st.metric("Std Dev", f"{stats_data['std']:.2f}")
                st.metric("Variance", f"{(stats_data['std']**2):.2f}")
            with c3:
                st.metric("Min", f"{stats_data['min']:.2f}")
                st.metric("25th Percentile", f"{stats_data['25%']:.2f}")
            with c4:
                st.metric("Median", f"{stats_data['50%']:.2f}")
                st.metric("75th Percentile", f"{stats_data['75%']:.2f}")

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    st.markdown('<div class="main-header">🏔️ Uttarakhand Employment Predictive Analysis Dashboard</div>', unsafe_allow_html=True)

    st.sidebar.title("Navigation")

    test_cases = [
        "Test Case 1: Overview & Data Preprocessing",
        "Test Case 2: Multiple Linear Regression",
        "Test Case 3: KNN Classification",
        "Test Case 4: K-Means Clustering",
        "Test Case 5: Model Improvement (K-Fold & Ensembles)",
        "Test Case 6: Correlation & Relationships",
        "Test Case 7: Distribution & Statistical Analysis"
    ]

    for tc in test_cases:
        if st.sidebar.button(tc, key=tc):
            st.session_state.current_test_case = tc

    st.sidebar.markdown("---")
    st.sidebar.write(f"**Current Test Case:**\n{st.session_state.current_test_case}")

    if 'data' not in st.session_state:
        st.session_state.data = None

    if st.session_state.current_test_case == "Test Case 1: Overview & Data Preprocessing":
        st.session_state.data = test_case_1()
    else:
        if st.session_state.data is None:
            st.warning("Please run Test Case 1 first to load and preprocess the data.")
            return
        data = st.session_state.data

        if st.session_state.current_test_case == "Test Case 2: Multiple Linear Regression":
            test_case_2(data)
        elif st.session_state.current_test_case == "Test Case 3: KNN Classification":
            test_case_3(data)
        elif st.session_state.current_test_case == "Test Case 4: K-Means Clustering":
            test_case_4(data)
        elif st.session_state.current_test_case == "Test Case 5: Model Improvement (K-Fold & Ensembles)":
            test_case_5(data)
        elif st.session_state.current_test_case == "Test Case 6: Correlation & Relationships":
            test_case_6(data)
        elif st.session_state.current_test_case == "Test Case 7: Distribution & Statistical Analysis":
            test_case_7(data)

if __name__ == "__main__":
    main()
