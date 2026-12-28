# 🏡 Boston House Price Prediction

### Machine Learning | Multiple Linear Regression | Python | Streamlit

A Machine Learning project that predicts historical Boston house values using Multiple Linear Regression. The project covers the complete Data Science workflow, from data understanding and exploratory analysis to model development, evaluation, and an interactive prediction application.

---

## 📌 Project Overview

The objective of this project is to develop a Regression model that estimates historical house values based on housing characteristics and neighborhood information.

The project explores how different features relate to house prices and compares Simple Linear Regression with Multiple Linear Regression to evaluate their predictive performance.

An interactive web application was also developed using Streamlit, allowing users to enter housing information and generate predictions using the trained model.

## 🎯 Project Objectives

- Understand and investigate the housing dataset.
- Perform data quality assessment and exploratory data analysis.
- Identify relationships between housing features and house prices.
- Prepare data for Machine Learning.
- Build Simple and Multiple Linear Regression models.
- Evaluate model performance using regression metrics.
- Investigate residuals and multicollinearity.
- Compare feature selection strategies.
- Apply 5-Fold Cross Validation.
- Develop an interactive prediction application using Streamlit.

---

## 📂 Dataset Description

This project uses the **Boston Housing Dataset**.

| Dataset Information | Description |
|---|---|
| Total Observations | 506 |
| Original Columns | 14 |
| Original Predictors | 13 |
| Target Variable | PRICE |
| Selected Model Features | 12 |
| Machine Learning Type | Supervised Learning |
| Task | Regression |

### Target Variable

**PRICE:** Median value of owner-occupied homes, measured in thousands of US dollars.

### Input Features

| Feature | Description |
|---|---|
| CRIM | Per capita crime rate |
| ZN | Residential land proportion |
| INDUS | Non-retail business land proportion |
| CHAS | Charles River proximity indicator |
| NOX | Nitric oxide concentration |
| RM | Average number of rooms per dwelling |
| AGE | Proportion of older owner-occupied units |
| DIS | Distance to employment centers |
| RAD | Highway accessibility index |
| TAX | Property tax rate |
| PTRATIO | Pupil-teacher ratio |
| LSTAT | Historical socioeconomic indicator |

**Ethical consideration:** The original dataset includes a variable named `B`, derived from racial composition. This variable was excluded from the selected model because of its sensitive and problematic historical construction. LSTAT was retained for educational analysis, with recognition that it is also a socioeconomic indicator requiring careful interpretation.

---

## 🛠️ Technologies & Libraries

The project was developed using:

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and evaluation |
| Statsmodels | Variance Inflation Factor analysis |
| Joblib | Model saving and loading |
| Streamlit | Interactive web application |
| Jupyter Notebook | Data Science workflow |
| Git & GitHub | Version control and project hosting |

---

## 🔍 Project Workflow

### 1. Data Understanding

- Loaded and inspected the dataset.
- Examined rows, columns and data types.
- Generated statistical summaries.
- Identified input features and target variable.

### 2. Data Quality Assessment

Investigated:
- Missing values.
- Duplicate records.
- Data types.
- Unique values.
- Invalid values.
- Potential data quality issues.

The initial assessment found no missing values or duplicate rows.

### 3. Exploratory Data Analysis (EDA)

**Univariate Analysis**
- Distribution of house prices.
- Feature distributions.
- Histograms and boxplots.
- Skewness and potential outliers.

**Bivariate Analysis**
- Relationships between individual features and PRICE.
- Scatter plots.
- Correlation analysis.
- Categorical feature comparisons.

**Multivariate Analysis**
- Correlation heatmap.
- Pairplot.
- Relationships among multiple features.

### 4. Data Preprocessing

- Selected relevant input features.
- Separated independent variables (X) and target variable (y).
- Divided the dataset into training and testing sets.

**Train-Test Split:**
- Training: 80% (404 observations).
- Testing: 20% (102 observations).
- Random state: 42.

### 5. Simple Linear Regression

Developed a baseline model using one input feature:

`RM → PRICE`

The model was used to understand the relationship between average rooms and house prices.

### 6. Multiple Linear Regression

Developed a model using 12 selected input features to predict PRICE.

The performance was compared against the Simple Linear Regression model.

### 7. Model Evaluation

The following metrics were used:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### 8. Model Diagnostics

- Residual analysis.
- Prediction error investigation.
- Multicollinearity assessment using VIF.
- Feature selection experiments.
- Training and testing performance comparison.

### 9. Cross Validation

Applied 5-Fold Cross Validation to investigate model stability and compare alternative feature sets using training data.

### 10. Model Application

- Created a reusable prediction function.
- Saved the trained model using Joblib.
- Loaded the saved model for future predictions.
- Developed an interactive Streamlit application.

---

## 📊 Model Performance

Two regression models were developed and compared.

### Simple vs Multiple Linear Regression

| Metric | Simple Linear Regression | Multiple Linear Regression |
|---|---:|---:|
| MAE | 4.4783 | **3.1114** |
| MSE | 46.1448 | **22.7777** |
| RMSE | 6.7930 | **4.7726** |
| R² | 0.3708 | **0.6894** |

### Final Model Results

The Multiple Linear Regression model achieved the following results on the 20% test split:

| Evaluation Metric | Result |
|---|---:|
| MAE | 3.1114 |
| MSE | 22.7777 |
| RMSE | 4.7726 |
| R² Score | 0.6894 |

The model explains approximately 68.94% of the variation in house prices within the test dataset.

### Cross Validation Results

The selected model also achieved the following results during 5-Fold Cross Validation on the training data:

| Metric | Result |
|---|---:|
| Mean MAE | 3.5580 |
| Mean RMSE | 4.9736 |
| Mean R² | 0.7069 |
| Standard Deviation of R² | 0.0727 |

These results provide additional information about model performance across different data splits.

---

## 💻 Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/rayansalah-27/Boston-House-Price-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd Boston-House-Price-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Jupyter Notebook

Open the notebook inside VS Code or launch Jupyter:

```bash
jupyter notebook
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your web browser.

**Important:** The Streamlit application requires the trained model file at:

```text
outputs/models/boston_house_price_model.joblib
```

---

## 📁 Project Structure

```text
Boston-House-Price-Prediction/
│
├── data/
│   └── raw/
│       └── Boston House Price Data (1).csv
│
├── notebooks/
│   └── Boston_House_Price_Regression.ipynb
│
├── outputs/
│   ├── figures/
│   └── models/
│       └── boston_house_price_model.joblib
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚠️ Limitations & Ethical Considerations

This project is intended for educational purposes.

- The Boston Housing dataset is historical and does not represent current housing market conditions.
- The target variable PRICE was capped at 50 (thousand dollars), which limits the model's ability to learn higher house values.
- Ordinary Linear Regression can produce negative predictions.
- Some input features have multicollinearity, which can affect coefficient interpretation.
- The dataset contains historically problematic socioeconomic and race-related variables.
- The model has not been validated for real-world property valuation.
- The test set was used during preliminary model comparisons and feature selection, so the reported test performance should not be interpreted as a completely untouched final evaluation.

Predictions from this model should not be used for real estate investment, lending, or professional property valuation decisions.

---

## 🚀 Future Improvements

Potential improvements include:

- Experimenting with Ridge and Lasso Regression.
- Investigating nonlinear regression models.
- Applying more robust cross-validation strategies.
- Exploring additional datasets.
- Improving prediction reliability.
- Enhancing the interactive application.
- Deploying the application online.

---

## 👩‍💻 Project Author

**Data Science & Machine Learning Project**

Developed as a practical project to explore the end-to-end Machine Learning workflow, understand Regression techniques, and gain hands-on experience in building predictive applications.

---

## 📜 Acknowledgment

This project uses the historical Boston Housing Dataset for educational and Machine Learning practice purposes.

**Thank you for exploring this project!**
