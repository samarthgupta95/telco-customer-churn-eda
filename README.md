# Customer Churn: Data Preparation and EDA

A Python notebook that cleans the Telco customer churn dataset, builds new features, encodes it for modelling and explores which customers leave. Built as Task 3 of the Month 3 project of a Data Science program, and written up in an 8-page PDF report.

The project follows the path a customer dataset needs before any model is trained: look at the data, find what is wrong with it, fix it with a reason for each choice, build useful features, encode it, and then check each finding against the factors it overlaps with. The aim was a clean file and findings that are honest about what they can and cannot show.

## Objective

Prepare customer data for modelling using cleaning, feature engineering and EDA, then answer two questions: **which customers churn, and which differences hold up when checked against each other?** The target is the `Churn` column (Yes or No).

The task brief asks for these steps, and the notebook covers each of them:
- Load the data, print `.info()` and `.describe()`, and find missing or strange values (like a space instead of NaN)
- Fix data types, handle missing values and flag invalid rows
- Create `TenureGroup` and `AvgMonthlySpend`, convert yes/no columns to 1/0 and one-hot encode `Contract` and `InternetService`
- Label encoding and correlation analysis
- Countplot for churn, barplot of contract vs churn, correlation heatmap, boxplot of monthly charges by churn, and a pairplot
- Deliverables: a notebook, a top 5 insights summary and a cleaned CSV

## Project structure

```
.
├── analysis/
│   └── Telco_Churn_Data_Preparation_EDA.ipynb   # main notebook (outputs included)
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv     # raw data
│   └── telco_churn_cleaned.csv                  # cleaned, encoded output
├── images/                                      # charts saved by the notebook
├── Telco_Churn_Insights_Report.pdf              # 8-page written report
├── requirements.txt
└── README.md
```

## Dataset

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` holds 7,043 customers and 21 columns (source: [Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)). 1,869 customers churned (26.5%) and 5,174 stayed.

| Group | Columns |
|---|---|
| Identity | customerID |
| Profile | gender, SeniorCitizen, Partner, Dependents |
| Account | tenure, Contract, PaperlessBilling, PaymentMethod |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Billing | MonthlyCharges, TotalCharges |
| Target | Churn (Yes or No) |

There is no date column, no churn reason and no cost data. I added five features: `TenureGroup`, `AvgMonthlySpend`, `MonthlySpendGroup`, `NumAddOns` and `AutoPay`.

## What the notebook covers

**Cleaning**
- Checks for NaN values, duplicate rows, duplicate customer IDs, hidden blanks and impossible values
- Found 11 blank `TotalCharges` cells that made the column text. All 11 are new customers (tenure 0) with no bill yet, so they were kept, set to 0 and flagged with `NoBillYet`
- Merged "No internet service" and "No phone service" into "No" for seven service columns
- Checked that `TotalCharges` is within 10% of `tenure x MonthlyCharges` for 94.6% of customers

**Feature engineering and encoding**
- 12-month tenure bands, average monthly spend, four monthly spend bands, number of add-ons and an auto-pay flag
- Yes/No to 1/0, `gender` to `IsMale`, one-hot for `Contract`, `InternetService` and `PaymentMethod`, label code for `Contract`
- A cleaned file with 7,043 rows, 37 columns and no missing values

**EDA**
- Churn rates by contract, tenure, internet service, payment method, support add-ons and number of add-ons
- Correlation heatmap and correlation of every feature with churn
- Chi-square tests and Cramér's V for 18 categorical columns, with a Bonferroni correction
- Churn split by contract to check whether the main effects survive overlap
- A plain logistic regression on the cleaned file, as a check that it is model-ready

## Key findings

- **Contract is the strongest signal.** Churn is 42.7% month-to-month, 11.3% one year and 2.8% two year. Month-to-month customers are 55% of the base but 88.6% of churners.
- **The first year is the danger window.** Churn is 47.4% for 0-12 months of tenure and 6.6% for 61-72 months. 55.5% of churners left within 12 months.
- **Fiber optic customers churn at 41.9%** against 19.0% for DSL. The gap holds inside every contract type.
- **Support and security matter.** Among internet customers, churn is 41.6% without tech support against 15.2% with it, and 41.8% without online security against 14.6% with it.
- **Electronic check payers churn at 45.3%**, against 15.2% to 19.1% for the other three methods.
- **Gender and phone service show no link** with churn (p = 0.47 and p = 0.32).
- Month-to-month, fiber and electronic check together cover 1,307 customers with a **60.4%** churn rate and 42.2% of all churners.
- A plain logistic regression on the cleaned file reaches a ROC-AUC of about **0.84**, so the file is ready for modelling.

## Selected visuals

![Churn overview](images/01_churn_overview.png)
![Contract vs churn](images/02_contract_vs_churn.png)
![Services and payment](images/05_services_payment.png)
![Confounding check](images/09_confounding_check.png)

## Limitations

- The file is one snapshot with no dates, so timing, seasonality and the exact meaning of "churn" cannot be checked.
- Everything is association, not cause. The data shows who leaves, not why.
- The overlap checks split by contract type only. A model with all factors together could change the relative sizes.
- Two-year customers show 0% churn in their first two years partly because of contract lock-in, not loyalty.
- Add-on and tech support patterns may reflect customers who were already likely to stay.
- The file is unusually clean and the company and currency are not stated, so findings describe this file, not a specific real business.
- The logistic regression is a readiness check with default settings, not a final model. `TotalCharges`, `tenure` and `AvgMonthlySpend` overlap, so its coefficients should not be read one by one.

## How to run

```bash
git clone https://github.com/samarthgupta95/telco-customer-churn-eda.git
cd telco-customer-churn-eda/analysis
pip install -r ../requirements.txt
jupyter notebook Telco_Churn_Data_Preparation_EDA.ipynb
```

Run the cells from top to bottom. The notebook reads the raw data from `data/`, writes the charts to `images/` and saves the cleaned file to `data/telco_churn_cleaned.csv`. The random seed is fixed (42), so the numbers match this README and the report.

## Tech stack

Python 3, NumPy, Pandas, Matplotlib, Seaborn, SciPy, Scikit-learn, Jupyter

## Author

Samarth Gupta ([GitHub](https://github.com/samarthgupta95))
