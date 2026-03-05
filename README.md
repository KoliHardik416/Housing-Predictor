# 🏠 Machine Learning Proposal

## Real Estate Price Prediction

---

### 1. Introduction/Background

The real estate market is one of the largest and most dynamic sectors of our economy. Accurately predicting property prices and understanding the underlying market structure is crucial for providing valuable information to buyers, sellers, and investors. Traditionally, appraisals are conducted to gauge property values, but these methods can be time-consuming and subjective. To solve this issue, we decided to utilize machine learning to offer a data-driven approach to uncover complex patterns in real estate data.

#### Past Research in This Sector

Two researches that mainly stand out are written by Kok and Antipov. Kok and his team conducted a research experiment which proved that location is not just a categorical variable but also a source of information. Incorporating the latitude and longitude allowed the model to capture micro-locations which can be helpful for understanding trends that allow us to more accurately predict housing prices [1]. Another research by Antipov and his team says that initially linear regression was utilized for supervised learning, but ensemble methods such as Random Forest and XGBoost have achieved better performances. This is because these models can learn complex, non-linear relationships amongst various features [2].

#### Dataset Description

The dataset we chose to use is from the Zillow API. This API will allow us to collect structured and real-time data directly from a large trusted real estate platform.  
Utilizing Zillow API will provide access to key features such as:

- Price
- Property Attributes
- Location Data
- Property Type
- Market Dynamics Data

**Link to our Dataset:** [Redfin Developer Portal](https://www.redfin.com/news/data-center/)

---

### 2. Problem Definition

The core problem our team is aiming to solve is the inefficiency and lack of foresight in identifying high-potential real estate investments. Current tools like Automated Valuation Models are good for estimating what a property is worth right now, but they don't help us find the next big "hotspot" neighborhoods that are about to grow. This is a major gap in the real estate industry because investing requires a lot of money, and if people invest in the wrong place or when prices are already too high, they can lose a lot. To fix this problem and help both new and current investors, we want to build a tool that uses different machine learning models to intelligently predict these upcoming hotspots and housing prices. Our goal is to give people the information they need to get the best return on their investment possible.

---

### 3. Method 1 (Unsupervised Hierarchical Clustering)

#### 1. Data Preprocessing Methods

We implemented a few different data preprocessing steps to prepare the time series dataset:

**Handling Missing Data:**

- **Dropping Columns:** Columns that were completely missing (100%) such as `CITY`, `PRICE_DROPS`, `MONTHS_OF_SUPPLY`, etc. were removed, as they didnt provide any information.
- **Time Series Interpolation:** We used _linear interpolation_ within each `REGION` group to fill in missing values in numeric time series features (such as the expected MOM and YOY features). This worked well since it estimates missing points based on neighboring values in the time series sequence.
- **Median Imputation:** Any remaining missing values were filled using the median of the feature column. This is a stable method that allows us to fill in data without being sensitive to outliers.

**Feature Engineering:**

- **Rolling Statistics:** Calculated 3 month, 6 month, and 12 month rolling means, medians, and standard deviations for key features like price and volume. This captures the trend and volatility of the market over time
- **Growth Rates and Acceleration:** Calculated `PRICE_GROWTH_QUARTERLY` and `PRICE_MOMENTUM` to understand the velocity and acceleration of the real estate market which is needed for identifying “hot” markets.
- **Log Transformations and Ratios:** Created `LOG_MEDIAN_SALE_PRICE`, `INVENTORY_TURNOVER`, and `LIST_SALE_RATIO`. Log transformations helped us bring skewed data closer to each other, while the other two ratios provided information on meaningful market indicators such as how quickly homes are selling and how much price power do the buyers have compared to the sellers.

**Scaling and Normalization:**

- **StandardScaler:** We scaled all 50 features we selected for clustering using the `StandardScaler`. This standardized the features by scaling them to unit variance. This is necessary for our Hierarchical Clustering algorithm which depends on distance. We wanted to ensure that a single feature (e.g., `MEDIAN_SALE_PRICE`) doesnt dominates the distance calculation only based on its value.

#### 2. Machine Learning Algorithm — Hierarchical Clustering (Agglomerative Clustering)

**Algorithm Implemented:** Agglomerative Clustering
**Methodology:** This is an unsupervised learning method used for exploratory analysis.

**Process Overview:**

- **Dendrogram Analysis:** We used a dendrogram on a sample of the initial data to better understand the structure of the cluster and determine the optimal number of clusters.
- **Silhouette Score Optimization:** The Silhouette Score was calculated for a range of clusters (3 to 10) on a random sample of the data. The optimal number of clusters was determined to be 3 - Hot, Moderate, Cool markets.
- **Final Clustering:** The final `AgglomerativeClustering` model with 3 clusters was fit to the complete final dataset after the initial pre processing and cleaning.

**Why Hierarchical Clustering?**

- **Exploration:** Hierarchical clustering works well for exploratory data analysis for a topic like real estate because it creates groupings without requiring us to specify the number of clusters.
- **Zip Code Segmentation:** The goal was to group similar zip codes based on their overall market features (price, growth, volume, and momentum). Hierarchical clustering groups zipcodes based on these features and creates different intervals for the clusters - hot, moderate, cool markets.
- **Ward Linkage:** The Ward Linkage method minimizes total variance within clusters which helps us create compact and spherical clusters. This is what we need to create clusters of markets that show similar conditions.

#### 3. Custom Algorithm — Hotspot Score

We created a Hotspot Score based on different weights for features.

**Method Implemented:**
We used 5 market indicators for the score:

1. **Price Growth:** (`MEDIAN_SALE_PRICE_YOY`)
2. **Market Velocity:** (Inverse of `MEDIAN_DOM`)
3. **Pricing Power:** (`AVG_SALE_TO_LIST`)
4. **Inventory Scarcity:** (Inverse of `INVENTORY`)
5. **Transaction Activity:** (`HOMES_SOLD`)

**Rationale for Selection:**

- **Market Interpretation:** While clustering helps categorize different types of markets, the Hotspot Score goes a step further by giving each area a score from 0 to 1 to represent its current level of activity. Its an easy way to understand how dynamic a market is.
- **Insights:** By combining factors like growth, speed, pricing, and sales volume, the Hotspot Score removed markets that might just look fast growing but are actually weighted incorrectly. The score values the zip codes with real momentum based on the weights we experimented with. This showed us fast growing markets with a higher reliability and improved the hot markets ranking algorithm.

---

### 3. Method 2 (LSTM)

#### 1. Data Preprocessing Methods

**Feature and Target Selection:**

- **Method:** Selecting relevant features (MEDIAN_SALE_PRICE, MEDIAN_LIST_PRICE, HOMES_SOLD, INVENTORY, etc.) from the larger dataset, which is a form of feature engineering.
- **Reasoning:** Only time series data and related indicators are chosen, which is needed for a time-series model like LSTM. The MEDIAN_SALE_PRICE is selected as the target variable.

**Scaling and Normalization:**

- **StandardScaler:** We used the `StandardScaler`. This standardized the features by scaling them to unit variance. This is necessary for our algorithm. We wanted to ensure that a single feature (e.g., `MEDIAN_SALE_PRICE`) doesnt dominates the calculation only based on its value.

#### 2. Machine Learning Algorithm

**Algorithm Implemented:** LSTM
**Methodology:** This is a supervised learning method.

**Process Overview:**

- **Sequence Transformation:** The historical time series data (15 features) was converted into overlapping sequences using a 12-month look-back window, which is the required input format for the LSTM (samples, time_steps, features).
- **Early Stopping/Learning Rate Scheduling:** The training process used the EarlyStopping callback to stop training when the validation loss stopped improving, and ReduceLROnPlateau to dynamically adjust the learning rate to help with convergence.

**Why LSTM?**

- **Capturing Temporal Dependencies (Long-Term Memory):** LSTMs are a type of Recurrent Neural Network designed to learn from sequential data. Its architecture allows it to effectively remember information from distant time steps, which is necessary to capture long-term trends and seasonality in real estate prices.
- **Time Series Forecasting:** The goal was to predict price using not only past prices but also 14 other market indicators (inventory, sales volume, price momentum, etc). The LSTM handles this multivariate input, integrating data from all features across the 1 year window to make a single prediction.

---

### 3. Method 3: Random Forest 

#### 1. Data Preprocessing Methods

#### Feature and Target Selection:

**Method:** Selecting relevant features (MEDIAN_SALE_PRICE, MEDIAN_LIST_PRICE, MEDIAN_PPSF, HOMES_SOLD, INVENTORY, MEDIAN_DOM, AVG_SALE_TO_LIST, etc.) from the larger dataset, along with engineered features including lag features and rolling statistics.

**Reasoning:** Only time series data and related market indicators are chosen, which is needed for predicting future price growth. Three target variables were created:

- **TARGET_YOY_NEXT**: Next period's year-over-year price growth (1 quarter ahead)
- **TARGET_PRICE_CHANGE**: Next period's price change percentage (1 quarter ahead)
- **TARGET_IS_HOTSPOT**: Binary classification (1 if next period YoY growth > 10%)

#### Feature Engineering:

**Time-Based Features:**

- YEAR, QUARTER, MONTH: Extracted from PERIOD_BEGIN
- PERIODS_SINCE_START: Number of quarters since first observation for each region

**Lag Features:**

- Created 1-period and 2-period lags for key variables (MEDIAN_SALE_PRICE, MEDIAN_SALE_PRICE_YOY, HOMES_SOLD, MEDIAN_DOM)
- Provides historical context for predictions

**Rolling Statistics:**

- 3-quarter and 6-quarter rolling means for prices
- 3-quarter rolling mean for growth rates
- Captures trends and momentum in market data

#### Handling Missing Values:

**Time Series Interpolation:** Applied linear interpolation within each region's time series to fill missing values, preserving temporal relationships.

**Median Imputation:** For remaining missing values, used median imputation to handle static missing data without introducing bias.

#### Data Sampling:

**Method:** Due to large dataset size (7.3M training samples), sampled 1 million training samples using random sampling to enable feasible training times while maintaining data distribution.

**Reasoning:** Random Forest models are computationally expensive with large datasets. Sampling 1M samples (13.6% of data) provides sufficient data for learning patterns while enabling reasonable training times (~7 minutes per model).

#### 2. Machine Learning Algorithm

### Algorithm Implemented: Random Forest

**Methodology:** This is a supervised learning method using ensemble of decision trees.

#### Process Overview:

**Model Architecture:**

- **Model 1 (YoY Growth)**: RandomForestRegressor with 100 trees, max_depth=15
- **Model 2 (Price Change)**: RandomForestRegressor with 100 trees, max_depth=15
- **Model 3 (Hotspot Classification)**: RandomForestClassifier with 100 trees, max_depth=15, class_weight='balanced'

**Training Process:**

- Time-based train/test split (80/20) using chronological split date (December 2022)
- Training on 1,000,000 samples, testing on 1,870,308 samples
- Parallel processing using all CPU cores (n_jobs=-1)
- Verbose output to track training progress

**Why Random Forest?**

1. **Handles Non-Linear Relationships:** Real estate markets have complex, non-linear relationships between features. Random Forest can capture these through ensemble of decision trees.

2. **Feature Importance:** Provides interpretable feature importance scores, showing which market indicators (growth rates, lag features, rolling statistics) are most predictive.

3. **Robust to Outliers:** By aggregating predictions from multiple trees, Random Forest is less sensitive to outliers than single models.

4. **Handles Mixed Data Types:** Works well with both continuous (prices, growth rates) and categorical features (quarter, state).

5. **No Feature Scaling Required:** Unlike neural networks, Random Forest doesn't require feature scaling, making preprocessing simpler.

6. **Multi-Target Prediction:** Can simultaneously predict multiple targets (YoY growth, price change, hotspot classification) using separate models.

---

### 4.Results and Discussion:

### Supervised Model (LSTM):

#### Visualizations

### Predictions vs Actual Prices for a specific region

![Predictions](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/predictionsVSactual.png?raw=true)  
Caption: The actual price of a home vs model predicted price

### Prediction Error Distribution

![Distribution](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/predictionErrors.png?raw=true)  
Caption: Absolute Error in Distribution

### Residual Plot

![Residual](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/residualplots.png?raw=true)  
Caption: Predicted vs Actual - Predicted

#### Quantitative Metrics

- R² Score: -0.2615
- RMSE: $138,592.02
- MAE: $87,201.39
- MAPE: 24.11%

#### Analysis of the Model (Agglomerative / Ward linkage)

The current regression model is performing poorly across all major evaluation metrics:

- A negative R² indicates that the model performs worse than a baseline model that simply predicts the mean of the target variable. This suggests that the model is failing to capture meaningful relationships within the data and may be overfitting, underfitting, or mis-specified.

- The RMSE value is a very high error relative to typical price scales (assuming this is a housing or cost-related model). RMSE heavily penalizes large errors, indicating the model is often making significantly incorrect predictions.

- On average, MAE predictions deviate from actual values by $87K. This further confirms that the model consistently produces large errors and is not learning patterns effectively.

- A MAPE around 20–25% is considered poor for most financial or price forecasting tasks. This implies that predictions are off by roughly a quarter of the actual values.

Overall, all four metrics indicate weak predictive performance, likely due to data being so spread across USA. Therefore, the model is performing poorly on predicting house prices for specific areas.

#### Next Steps

- Important features (location, size, time-based trends, categorical context) may be missing or not encoded properly.
- Outliers, skewed distributions, or incorrect scaling can severely impact regression performance.

### Supervised Models (Random Forest):

#### Visualizations

**1. Predicted vs Actual YoY Growth**
![Predictions](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/predgrowth.png?raw=true)  


**2. Top 10 Feature Importances**
![Distribution](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/topfeauture.png?raw=true) 

**3. Hotspot Probability Distribution**
![Hotspot](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/hotspot.png?raw=true) 

#### Quantitative Metrics

**Model 1: YoY Growth Prediction**

- **R² Score:** 0.0511
- **RMSE:** 1880.8576
- **MAE:** [Run enhanced evaluation cell to get this]
- **MAPE:** [Run enhanced evaluation cell to get this]

**Model 2: Price Change Prediction**

- **R² Score:** 0.1395
- **RMSE:** 442.4422
- **MAE:** [Run enhanced evaluation cell to get this]
- **MAPE:** [Run enhanced evaluation cell to get this]

**Model 3: Hotspot Classification**

- **Accuracy:** 0.7840 (78.4%)
- **Precision (Hotspot):** 0.71
- **Recall (Hotspot):** 0.66
- **F1-Score (Hotspot):** 0.69

#### Analysis of the Models

**Model 1 (YoY Growth Prediction):**

The YoY growth prediction model shows **weak performance** with an R² of 0.0511, indicating it explains only about 5% of the variance in future YoY growth. The high RMSE (1880.86) suggests large prediction errors, particularly for extreme growth values. This is challenging because:

- YoY growth rates can be highly volatile, especially in small markets
- Extreme outliers (e.g., 800%+ growth) are difficult to predict accurately
- The model struggles with very high growth rates, as seen in the scatter plot where predictions don't closely follow the y=x line for large values

**Model 2 (Price Change Prediction):**

The price change prediction model performs **moderately better** with an R² of 0.1395 (13.95% variance explained). While still low, this is nearly 3x better than the YoY growth model. The lower RMSE (442.44) relative to price change scale suggests more reasonable predictions. However, the model still struggles with:

- Capturing the full range of price changes
- Predicting extreme price movements
- Generalizing across diverse market conditions

**Model 3 (Hotspot Classification):**

The hotspot classification model shows **reasonable performance** with 78.4% accuracy. This is the strongest performing model, likely because:

- Binary classification is easier than regression for extreme values
- The model can identify patterns that lead to hotspots without needing exact growth rates
- Class balancing helps handle the imbalanced nature of hotspot markets

The precision of 0.71 and recall of 0.66 indicate the model is reasonably good at identifying true hotspots while minimizing false positives.

#### Top Predicted Hotspots

The model identified several high-potential markets:

- **West Virginia (26141, 25624, 25133)**: Multiple zip codes with 98.7-99.0% hotspot probability, predicted 215-259% YoY growth
- **Texas (79013)**: 98.8% probability, predicted 288.6% YoY growth (actual: 300%)
- **Indiana (46959)**: 98.8% probability, predicted 180% YoY growth (actual: 195%)
- **Arkansas (72072, 72838)**: 98.5% probability, predicted 355-463% YoY growth

**Key Observations:**

- Predictions are reasonably close to actual values (e.g., 237% predicted vs 270% actual)
- Low-cost markets ($18K-$65K) dominate top predictions
- Geographic clustering in lower-cost states (WV, TX, IN, AR, MS, PA)


**Next Steps:**

1. Consider regional-specific models (train separate models for different states/regions)
2. Feature engineering: Add more location-based features (metro area, economic indicators)
3. Handle outliers: Cap extreme growth rates or use robust loss functions
4. Ensemble methods: Combine Random Forest with other algorithms
5. Hyperparameter tuning: Optimize tree depth, number of trees, and other parameters
6. Address class imbalance: Further improve hotspot classification with better sampling strategies


### Unsupervised Hierarchical Clustering:

#### Visualizations

### Dendrogram

![Dendrogram](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/denogram.png?raw=true)  
Caption: truncated dendrogram used to justify cutting tree at 3 clusters.

### PCA 2D scatter (clusters)

![PCA Scatter](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/pca_clusters.png?raw=true)  
Caption: 2-component PCA projection colored by cluster — shows overlap vs separation.

### Cluster centers heatmap

![Cluster Heatmap](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/cluster_heatmap.png?raw=true)  
Caption: mean feature values per cluster (price, YoY, homes sold, sale-to-list).

### Hotspot score distribution / top hotspots

![Hotspots](https://github.gatech.edu/dgowda6/HousingPredictor/blob/main/images/hotspot_scores.png?raw=true)  
Caption: distribution of composite Hotspot_Score and top 15 regions.

#### Quantitative Metrics

- Chosen clusters: 3
- Silhouette score (n=3): 0.5634
- Cluster sizes: Cluster 0: 5801, Cluster 1: 1, Cluster 2: 18783

Interpretation: higher silhouette indicates better separation

#### Analysis of the Model (Agglomerative / Ward linkage)

- Model Summary: Utilized Agglomerative clustering with Ward linkage (bottom-up apprach of hierarchical clustering). The dendrogram was used determine that 3 clusters was most optimal.
- Performance: Silhouette Score was approximatley 0.56 indicating moderate separation. One cluster contained a single observation, suggesting possible sensitivity to outliers or insufficient separation in feature space.
- Limitations: We randomly sampled observations from 2012–2025 to determine cluster count. While this reduces single-date bias, mixing observations from different market regimes increases heterogeneity and variance across features, which can blur cluster boundaries and make the model sensitive to outliers.
- Practical implication: The Hotspot_Score aligns with clusters that show higher price growth and lower Days on Market (DOM), so the score is useful for ranking markets even when clusters overlap.

#### Next Steps

- Report additional metrics and stability: Compute additional clustering metrics such as Davies–Bouldin (DB) and Calinski–Harabasz (CH) scores.
- Feature work: Apply PCA or feature selection to reduce noise.
- Algorithm experiments: KMeans, GMM, and HDBSCAN for comparison and assess if they improve scores for the unsupervised model.

---

### 5. References

[1] N. Kok, E. L. Koponen, and C. A. Martínez-Barbosa, “Big data in real estate? From manual appraisal to automated valuation,” _J. Portfolio Manag._, vol. 43, no. 6, pp. 202–211, 2017. [Online]. Available: https://sustainable-finance.nl/upload/researches/Kok-et-al_Big-Data-in-Real-Estate.pdf

[2] E. A. Antipov and E. B. Pokryshevskaya, “Mass appraisal of residential apartments using an artificial neural network to estimate hedonic prices,” _Expert Syst. Appl._, vol. 39, no. 2, pp. 1772–1778, 2012. [Online]. Available: https://www.sciencedirect.com/science/article/abs/pii/S0957417411011894

[3] R. K. Pace and J. P. Lesage, “Spatial statistics and real estate,” _J. Real Estate Finance Econ._, vol. 29, no. 2, pp. 147–148, 2004. [Online]. Available: https://www.spatial-statistics.com/pace_manuscripts/spatial_statistics_real_estate/html/web_intro_index.html

[4] Redfin, “Redfin Data Center,” 2025. [Online]. Available: https://www.redfin.com/news/data-center/

---

### 6. Gantt Chart

[Link](https://gtvault-my.sharepoint.com/:x:/g/personal/dgowda6_gatech_edu/EQLE4c2s-9NPvc4WWGHcATwBhUMp5VfhzQpUkTRwm-c7Sg)

---

### 7. Contribution Table

| Name                     | Proposal Contributions                                                                                 |
| ------------------------ | ------------------------------------------------------------------------------------------------------ |
| Rudra Amin               | Worked on implementing the algorithms and experimented different parameters to fine tune               |
| Aryan Chokshi            | Optimized the models and also worked on data pre-procesing. He also worked on the website              |
| Dhruv Gowda              | Calculating rolling features for the dataset and analyzing how each impacts the final model            |
| Hardik Kolisetty         | Worked on data cleaning and feature engineering. He also contributed to the model implementation       |
| Sanjjithsaai Dineshkumar | Evaluated the final algorithm, created visualizations, and compared the methods                        |

---

### 8. Repo Structue

- **/.environment.yml**: The environment with the required dependencies
- **/Hierarchical_model.ipynb:** The notebook with the data cleaning and model training for Hierarchical Clustering
- **/LSTM_model.ipynb:** The notebook for the LSTM model and its visualizations 
- **/images:** The folder with the visualizations for the website/README file
- **/random_forest_prediction.ipynb:** The notebook for the Random Forest model and its visualizations 

---
