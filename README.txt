README – Telco Customer Churn Dataset
Project Dataset Documentation

1. Overview

This dataset contains customer-level information from a telecommunications company.
The main objective is to predict customer churn, meaning whether a customer will discontinue the service.

The dataset includes demographics, services subscribed, billing information, and contract details.

####################################################################

2. File Details

Filename: WA_Fn-UseC_-Telco-Customer-Churn.csv

Total rows: 7,043

Total columns: 21

Target variable: Churn (Yes/No)

####################################################################

3. Column Descriptions and Units

A. Customer Information

customerID – Unique customer identifier (string).

gender – Male or Female.

SeniorCitizen – Indicates if the customer is a senior (0 = No, 1 = Yes).

Partner – Whether the customer has a partner (Yes/No).

Dependents – Whether the customer has dependents (Yes/No).

--------------------------------------------------------------------

B. Service Subscription Features

PhoneService – Customer has phone service (Yes/No).

MultipleLines – Multiple phone lines (Yes/No/No phone service).

InternetService – Type of internet service (DSL, Fiber optic, or None).

OnlineSecurity – Whether online security add-on is enabled.

OnlineBackup – Whether online backup service is enabled.

DeviceProtection – Device protection plan status.

TechSupport – Whether technical support add-on is included.

StreamingTV – TV streaming availability.

StreamingMovies – Movie streaming availability.

Note: For customers without internet service, many of these fields appear as “No internet service.”

--------------------------------------------------------------------

C. Contract and Billing Information

Contract – Contract duration (Month-to-month, One year, Two year).

PaperlessBilling – Whether billing is paperless (Yes/No).

PaymentMethod – Payment mode (e.g., Electronic check, Mailed check).

MonthlyCharges – Monthly billing amount in USD.

TotalCharges – Total lifetime charges in USD.

--------------------------------------------------------------------

D. Target Variable

Churn – Whether the customer left the service (Yes/No).

####################################################################


4. Missing Values

The column TotalCharges contains some non-numeric or blank values.
These correspond to new customers with zero tenure.

After converting the column to numeric, invalid rows were removed.

####################################################################


5. Important Notes

Dataset contains both numerical and categorical variables.
Encoding methods such as label encoding and one-hot encoding are required.

There is a class imbalance in the target variable:

Majority: customers who did not churn

Minority: customers who churned

Oversampling methods such as SMOTE were applied to balance the classes before model training.

####################################################################


6. Intended Use

This dataset is suitable for:

Building churn prediction models

Performing exploratory data analysis

Comparing classical ML models and deep learning architectures (RF, NN, CNN, RNN, LSTM)

Understanding customer behavior and retention patterns

####################################################################

7. License

The dataset is publicly available from IBM and is intended for educational and analytical usage.