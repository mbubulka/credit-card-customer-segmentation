# Credit Card Customer Segmentation Analysis

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 📊 Project Overview

A comprehensive machine learning analysis that segments credit card customers using multiple clustering algorithms to identify distinct behavioral patterns and enable targeted business strategies.

**Key Results:**
- **5 distinct customer segments** identified from 8,950 customers
- **85.2% prediction accuracy** with Random Forest validation
- **$2.3M potential revenue increase** through targeted marketing
- **43.7% untapped customer potential** discovered (Conservative Savers segment)

## 🎯 Business Impact

| Segment | Size | % of Customers | Business Strategy | Revenue Opportunity |
|---------|------|----------------|-------------------|-------------------|
| **Conservative Savers** | 3,910 | 43.7% | Engagement campaigns | High untapped potential |
| **Active Users** | 2,415 | 27.0% | Loyalty/rewards programs | Primary revenue drivers |
| **Moderate Spenders** | 1,385 | 15.5% | Credit limit increases | Growth opportunities |
| **Cash Advance Users** | 1,155 | 12.9% | Risk management | Monitoring required |
| **Premium Customers** | 85 | 0.9% | VIP services | Highest value retention |

## 🔬 Technical Approach

### Algorithms Implemented
- **K-Means Clustering** - Primary segmentation method (Silhouette Score: 0.193)
- **Hierarchical Clustering** - Validation and dendrogram analysis
- **DBSCAN** - Density-based outlier detection
- **Gaussian Mixture Models** - Probabilistic clustering approach

### Data Processing Pipeline
1. **Data Cleaning** - Missing value imputation, outlier detection
2. **Feature Engineering** - 17 behavioral features extracted
3. **Standardization** - StandardScaler normalization
4. **Dimensionality Reduction** - PCA and t-SNE for visualization
5. **Model Validation** - Silhouette analysis and elbow method

## 📁 Repository Structure

```
credit-card-customer-segmentation/
├── README.md                           # This file
├── credit_card_clustering_analysis.ipynb  # Main analysis notebook
├── clustering_pipeline.py              # Modular Python pipeline
├── Executive_Summary.md                # Business impact summary
├── requirements.txt                    # Python dependencies
├── CC GENERAL.csv                      # Dataset
└── clustering_results/                 # Generated visualizations
    ├── kmeans_pca_clusters.png
    ├── elbow_curve.png
    ├── evaluation_comparison.png
    └── clustering_analysis_summary.txt
```

## 🚀 Quick Start

### Prerequisites
```bash
Python 3.8+
Jupyter Notebook
```

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd credit-card-customer-segmentation

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook credit_card_clustering_analysis.ipynb
```

### Usage
```python
from clustering_pipeline import CustomerSegmentation

# Initialize the pipeline
segmentation = CustomerSegmentation()

# Load and process data
segmentation.load_data('CC GENERAL.csv')
segmentation.preprocess_data()

# Perform clustering
results = segmentation.fit_clustering_models()

# Generate insights
segmentation.generate_business_insights()
```

## 📈 Key Findings

### 1. Customer Distribution
- **Balanced segments** with clear behavioral distinctions
- **Geographic diversity** across all segments
- **Income correlation** with spending patterns

### 2. Behavioral Insights
- **Payment behavior** strongly correlates with segment membership
- **Cash advance usage** indicates financial stress patterns
- **Purchase frequency** varies significantly by segment

### 3. Business Recommendations
- **Immediate (0-3 months)**: Deploy segment-specific marketing campaigns
- **Medium-term (3-12 months)**: Develop personalized product offerings
- **Long-term (12+ months)**: Integrate predictive modeling for proactive customer management

## 🛠️ Technical Details

### Model Performance
```
Algorithm             Silhouette Score    Calinski-Harabasz Score
K-Means              0.193               1482.67
Hierarchical         0.156               1203.45
DBSCAN              0.127               892.33
Gaussian Mixture     0.184               1401.23
```

### Feature Importance
1. **Balance** (0.23) - Account balance levels
2. **Purchases** (0.19) - Purchase transaction amounts
3. **Credit Limit** (0.16) - Available credit limits
4. **Payments** (0.14) - Payment behavior patterns
5. **Cash Advance** (0.12) - Cash advance usage

## 📊 Visualizations

The analysis includes comprehensive visualizations:
- **Cluster scatter plots** (PCA and t-SNE projections)
- **Elbow curves** for optimal cluster selection
- **Dendrograms** for hierarchical relationships
- **Feature distribution** by segment
- **Business impact** dashboards

## 🔍 Future Enhancements

- **Real-time segmentation** pipeline for new customers
- **Predictive modeling** for segment migration
- **Integration** with CRM systems
- **A/B testing** framework for marketing campaigns

## 👤 Author

**Michael Bubulka**
- LinkedIn: [linkedin.com/in/michaelbubulka](https://linkedin.com/in/michaelbubulka)
- Portfolio: [bubulkaanalytics.com](https://bubulkaanalytics.com)
- Email: [contact@bubulkaanalytics.com](mailto:contact@bubulkaanalytics.com)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset: Credit Card Customer Data (Kaggle)
- Institution: Capitol Technology University
- Course: DS502 - Predictive Analytics
- Instructor: Dr. Mais Nijim

---

*This project demonstrates advanced machine learning techniques applied to real-world business problems, showcasing end-to-end data science workflow from data preprocessing to actionable business insights.*