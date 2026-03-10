#importing libraries

import numpy as  np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from xgboost import XGBClassifier
import pickle



#Load the dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

#Basic exploration
print("Shape of dataset:", df.shape)
print("\nColumns in dataset:\n", df.columns)
print("\nPreview of data:\n", df.head())
print("\nInfo\n", df.info())

#Check for missing values
print("\nMissing values per column:\n", df.isnull().sum())

#Check data types
print("\nData types:\n", df.dtypes)

#check for churn distribution
print("\nChurn distribution:\n", df['Churn'].value_counts())


#handling missing values in TotalCharges column
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

#missing values after converting into numericals
print("\nMissing values\n", df["TotalCharges"].isnull().sum())

#dropping the rows with missing values
df = df.dropna(subset=['TotalCharges'])


print("\nMissing values for TotalCharges\n", df["TotalCharges"].isnull().sum())


#dropping customer ID column
df = df.drop("customerID", axis=1)

#checking the shape of cleaned data
print("\nShape of data\n", df.shape)
print("\nTypes of Data Columns\n", df.dtypes)


#printing the unique values in all the columns
print(df.columns)

print(df["gender"].unique())

print(df["SeniorCitizen"].unique())

#same thing in
numerical_features = ["tenure", "MonthlyCharges", "TotalCharges"]

for col in df.columns:
    if col not in numerical_features:
        print(col, df[col].unique())
        print("-"*50)



print(df.isnull().sum())


#class imbalance for target
print(df["Churn"].value_counts()) #there is clear imbalance but we will cater this later

#****Insights******
# 1) removed customer ID
# 2) no missing values in dataset
# 3) converted the total charges column to numerical and dropped the missing values
# 4) class imbalance identified in the target column


#Exploratory Data Analysis
print(df.shape)
print(df.head(2))
print(df.describe())


#first analyze the numerical features first then we will analyze the categorical features

# understanding the distribution of numerical features through histogram

def plot_histogram(df, column_name):
    plt.figure(figsize=(5, 3))
    sns.histplot(df[column_name], kde=True)
    plt.title(f"distribution of {column_name}")

# calculate the mean and median values for columns
    col_mean = df[column_name].mean()
    col_median = df[column_name].median()

# adding vertical lines for mean and median
    plt.axvline(col_mean, color="red", linestyle="--", label="Mean")
    plt.axvline(col_median, color="green", linestyle="-", label="Median")

    plt.legend()

    plt.show()



plot_histogram(df, "tenure")
plot_histogram(df, "MonthlyCharges")
plot_histogram(df, "TotalCharges")




#drawing the boxplot for numerical features

def draw_boxplot(df, column_name):
    plt.figure(figsize=(5, 3))
    sns.boxplot(df[column_name])
    plt.title(f"boxplot of {column_name}")
    plt.ylabel(column_name)
    plt.show()




draw_boxplot(df, "tenure")

draw_boxplot(df, "MonthlyCharges")

draw_boxplot(df, "TotalCharges")



#Correlation Heatmap for Numerical Columns

#correlation matrix - heatmap
plt.figure(figsize=(5, 3))
sns.heatmap(df[["tenure", "MonthlyCharges", "TotalCharges"]].corr(), annot=True, cmap="YlGnBu", fmt=".2f")
plt.show()




# analysis of categorial features

print("\nColumns\n", df.columns)
print("\nData Info\n", df.info)

print("\nData Types\n", df.dtypes)

# for categorical, normally we draw count plot


object_cols = df.select_dtypes(include="object").columns.to_list()


print(object_cols)

# count plot for categorical columns

for col in object_cols:
    plt.figure(figsize=(5, 3))
    sns.countplot(df[col])
    plt.title(f"Count Plot of {col}")
    plt.show()




# so if we are using tree based model and there is imbalance in the features - the model is not affected that much
# but if there is imbalance in target column - it is affected not matter what model we use

# ****** Data Preprocessing *******

#print(df.head(3))

# label encoding of target column
#df["Churn"] = df["Churn"].replace({"Yes":1, "No":0})

#print(df.head(3))

#print(df["Churn"].value_counts())


# label encoding for categorical features

# identifying columns with object data type

#object_columns = df.select_dtypes(include="object").columns
#print(object_columns)

# initialize a dictionary to save the encoders
#encoders = {}

# apply label encoding and store the encoders
#for column in object_columns:
    #label_encoder = LabelEncoder()
    #df[column] = label_encoder.fit_transform(df[column])
    #encoders[column] = label_encoder


# save the encoders to a pickle file
#with open("encoder.pkl", "wb") as f:
    #pickle.dump(encoders, f)

#encoders


#pd.set_option('display.max_columns', None)
#print(df.head())


####### label encoding for binary columns #####

binary_cols = ['Partner','Dependents','PhoneService','PaperlessBilling','Churn']

for col in binary_cols:
    df[col] = df[col].map({'Yes':1,'No':0})


df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})

print(df.head())

pd.set_option('display.max_columns', None)
print(df.head())


# One hot-encoding the other categorical colums

#creating the variable for categorical object columns
cat_cols = df.select_dtypes(include='object').columns
print(cat_cols)


df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

pd.set_option('display.max_columns', None)
print(df_encoded.head())
print(df_encoded.shape)
print(df_encoded.dtypes)

#Training and Test Data Split
#now that the data is ready for modelling, we will do the training and test data split

#splitting the feature and target
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']

print(X.head())
print("checking Y", y.head())

#splitting training and test data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(y_train.shape)
print(y_train.value_counts())


#Synthetic minority oversampling technique
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(y_train_smote.shape)
print(y_train_smote.value_counts())

###Training with default hyperparameters

#Training Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train_smote, y_train_smote)

y_pred_dt = dt_model.predict(X_test)

#Evaluate
print("Decision Tree Results")
print(classification_report(y_test, y_pred_dt))
print("Accuracy:", accuracy_score(y_test, y_pred_dt))


#Training Random Forest

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

y_pred_rf = rf_model.predict(X_test)
print("Random Forest Results")
print(classification_report(y_test, y_pred_rf))
print("Accuracy:", accuracy_score(y_test, y_pred_rf))



#Training XGBoost
xgb_model = XGBClassifier(random_state=42)
xgb_model.fit(X_train_smote, y_train_smote)

y_pred_xgb = xgb_model.predict(X_test)

print("XGB Results")
print(classification_report(y_test, y_pred_xgb))
print("Accuracy:", accuracy_score(y_test, y_pred_xgb))


#Lets go with the random forest

# Model evaluation
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_smote, y_train_smote)

y_pred_rf = rf_model.predict(X_test)
print("Random Forest Results\n")
print("Classification Report\n", classification_report(y_test, y_pred_rf))
print("Accuracy:\n", accuracy_score(y_test, y_pred_rf))
print("Confusion Matrix\n", confusion_matrix(y_test, y_pred_rf))



