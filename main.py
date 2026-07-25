import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

import joblib

plt.style.use("ggplot")

###Loading the Dataset
df = pd.read_csv("data/Medical_appointment_data.csv")

print("###############")

print(df["no_show"].unique())
print(df["no_show"].value_counts(dropna=False))

print("###############")

###Basic Dataset Inspection

# print("Rows :", df.shape[0])
# print("Columns :", df.shape[1])
# print(df.info())
# print(df.columns.tolist())

###Missing Value Analysis
#Identify which columns require imputation.
#Decide whether to drop or retain columns.
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
missing

missing_percent = (df.isnull().sum()/len(df))*100
missing_percent = missing_percent.sort_values(ascending=False)
missing_percent

###Missing Value Bar Chart

missing_percent = missing_percent[missing_percent > 0]
plt.figure(figsize=(12,6))
missing_percent.plot(kind='bar')
plt.title("Missing Value Percentage")
plt.ylabel("Percentage")
plt.show()

###Duplicate Records
duplicates = df.duplicated().sum()

print("Duplicate Rows :", duplicates)
#If duplicates exist
df = df.drop_duplicates()

### Identify unique values in each column
for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

#Target Variable Distribution
#Measure the imbalance between show and no-show appointments.
#Confirm the need for techniques such as SMOTE or class weighting.
df["no_show"].value_counts()    
df["no_show"].value_counts(normalize=True)*100 #???
px.pie(
    df,
    names="no_show",
    title="Appointment Attendance Distribution"
)



###Numerical Feature Analysis
numerical_columns = df.select_dtypes(include=np.number).columns
numerical_columns

#Median is generally preferred because healthcare data often contains skewed distributions and outliers.
num_imputer = SimpleImputer(strategy="median")

df[numerical_columns] = num_imputer.fit_transform(df[numerical_columns])

#Histogram
for col in numerical_columns:
    plt.figure(figsize=(8,4))
    plt.hist(df[col].dropna(), bins=30)
    plt.title(col)
    plt.show()

#Boxplots
#for col in numerical_columns:
    #plt.figure(figsize=(8,3))
    #plt.boxplot(df[col].dropna(), vert=False)
    #plt.title(col)
    #plt.show()

#Age Analysis
#Which age groups visit most frequently?
#Are there elderly patient clusters?
plt.figure(figsize=(10,5))
plt.hist(df["age"].dropna(), bins=40)
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age Distribution")
plt.show()

###Categorical Feature Analysis

categorical_columns = df.select_dtypes(include="object").columns
categorical_columns
#Fill missing values with a consistent placeholder:

cat_imputer = SimpleImputer(strategy="constant", fill_value="Unknown")

df[categorical_columns] = cat_imputer.fit_transform(df[categorical_columns])

#Verify
#df.isnull().sum().sum() #Expected 0
 
#Count Plots
#for col in categorical_columns:
    #counts = df[col].value_counts()
    #plt.figure(figsize=(12,5))
    #counts.plot(kind="bar")
    #plt.title(col)
    #plt.show()

#Specialty Analysis
#Which specialties receive the highest appointment volume?
#Are some specialties consistently underutilized?

specialty = df["specialty"].value_counts().head(15)
specialty.plot(kind="bar")

#Gender Distribution
#Are appointments evenly distributed between genders?
df["gender"].value_counts().plot(kind="bar")

###Appointment Shift Analysis
#Which shift experiences the highest appointment load?
df["appointment_shift"].value_counts().plot(kind="bar")

###Geographic Analysis
#Which cities contribute the highest patient volume?
#Are resources evenly distributed across locations?
df["place"].value_counts().head(20).plot(kind="bar")

###Health Condition Analysis
#For each binary health feature: Hypertension, Diabetes, Alcoholism, Handicap, Scholarship, SMSreceived

health_columns = ["Hipertension","Diabetes","Alcoholism","Handcap","Scholarship","SMSreceived"]

#for col in health_columns:
    #df[col].value_counts().plot(kind="bar")
    #plt.title(col)
    #plt.show()

###Weather Analysis
#Rain, Average Temperature, Maximum Temperature, Heat Intensity, Rain Intensity
weather_cols = [
    "avg_temp",
    "max_temp",
    "rain"
]

#for col in weather_cols:
    #plt.hist(df[col].dropna(), bins=30)
    #plt.title(col)
    #plt.show()

###Outlier Detection using IQR
Q1 = df["age"].quantile(.25)
Q3 = df["age"].quantile(.75)
IQR = Q3-Q1

lower = Q1 - 1.5*IQR
upper = Q3 + 1.5*IQR

outliers = df[(df["age"] < lower) | (df["age"] > upper)]
print(outliers.shape)
######Repeat for important numerical features.

###Correlation Analysis
#Which variables move together?
#Are there redundant features?

corr = df.corr(numeric_only=True)
corr

#Visualization
fig = px.imshow(
    corr,
    text_auto=True,
    aspect="auto",
    title="Correlation Matrix"
)
fig.show()

###Bivariate Analysis with Target (no_show)

#Age vs No-show
px.box(df,x="no_show",y="age",color="no_show")

#Gender vs No-show
pd.crosstab(df["gender"], df["no_show"])
px.histogram(df,x="gender",color="no_show",barmode="group")

#Specialty vs No-show
#table = pd.crosstab(
    #df["specialty"],
    #df["no_show"]
#)
#table.plot(kind="bar", figsize=(15,6))

#SMS Reminder vs No-show
#pd.crosstab(
    #df["SMSreceived"],
    #df["no_show"]
#) #Do SMS reminders improve attendance?

#Hypertension vs No-show
#pd.crosstab(
    #df["Hipertension"],
    #df["no_show"]
#)

####Repeat for: Diabetes, Alcoholism, Handicap, Scholarship

#Time-Based Analysis
#Which weekday has the highest appointments?
#Are weekends less busy?
#Are there seasonal demand patterns?

#If appointment_date_continuous is available:
df["appointment_date_continuous"] = pd.to_datetime(
    df["appointment_date_continuous"]
)
#Extract:
df["Year"] = df["appointment_date_continuous"].dt.year
df["Month"] = df["appointment_date_continuous"].dt.month
#df["Quarter"] = df["appointment_date_continuous"].dt.quarter
#df["Week"] = df["appointment_date_continuous"].dt.isocalendar().week.astype(int) #Week number
#df["Day"] = df["appointment_date_continuous"].dt.day
df["Weekday"] = df["appointment_date_continuous"].dt.day_name()
#df["Weekend"] = df["Weekday"].isin(
    #["Saturday","Sunday"]
#).astype(int)

#Visualize:

df["Weekday"].value_counts().plot(kind="bar")

###Age Grouping
bins = [0,12,18,35,50,65,120]
labels = [
    "Child",
    "Teen",
    "Young Adult",
    "Adult",
    "Senior",
    "Elderly"
]
df["Age_Group"] = pd.cut(df["age"],bins=bins,labels=labels,include_lowest=True)

###Chronic Disease Count
#This assumes binary columns are encoded as 0/1.
disease_cols = [
    "Hipertension",
    "Diabetes",
    "Alcoholism",
    "Handcap"
]

df["Disease_Count"] = df[disease_cols].sum(axis=1)

###Chronic Patient Flag
df["Chronic_Patient"] = (df["Disease_Count"] >= 1).astype(int)


###Temperature Category
def temperature_category(temp):
    if temp < 20:
        return "Cold"

    elif temp < 30:
        return "Moderate"

    else:
        return "Hot"

df["Temperature_Category"] = df["average_temp_day"].apply(temperature_category)

###Rain Category

def rain_category(r):

    if r == 0:
        return "No Rain"

    elif r < 10:
        return "Light"

    elif r < 30:
        return "Moderate"

    else:
        return "Heavy"

df["Rain_Category"] = df["average_rain_day"].apply(rain_category)

###Drop Unnecessary Columns
#Remove identifiers or redundant columns if present.

drop_columns = [
    "appointment_date_continuous"
]

df.drop(
    columns=drop_columns,
    inplace=True
)

###Encode Target Variable
df["no_show"] = (
    df["no_show"]
      .astype(str)
      .str.strip()
      .str.lower()
)

df["no_show"] = df["no_show"].map({
    "no": 0,     # Patient attended
    "yes": 1     # Patient did not attend (No-show)
}) #0 = Attended ,1 = No-show


###Encode Categorical Variables
#Label Encoding (Binary Categories)

binary_cols = [
    "gender"
]

le = LabelEncoder()

for col in binary_cols:
    df[col] = le.fit_transform(df[col])

#One-Hot Encoding (Multi-Class Categories)

multi_cols = [
    "specialty",
    #"place",
    "appointment_shift",
    "Weekday",
    "Age_Group",
    "Temperature_Category",
    "Rain_Category"
]
print("Before Encoding:", df.shape) 
df = pd.get_dummies(
    df,
    columns=multi_cols,
    drop_first=True,
    dtype=np.uint8
)
print("After Encoding:", df.shape)


###Feature Scaling
#Separate features and target.

X = df.drop("no_show", axis=1)
y = df["no_show"]

###Scale only numerical columns.

numeric_cols = X.select_dtypes(include=np.number).columns
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(
    X[numeric_cols]
)

#save the scaler

#joblib.dump(
    #scaler,
    #"models/scaler.pkl"
#)

#Save Feature Names
#joblib.dump(
    #X.columns.tolist(),
    #"models/features.pkl"
#)

###Save Processed Dataset

processed = X.copy()

processed["no_show"] = y
#print(processed)

processed.to_csv(
    "data/processed_data.csv",
    index=False,
    float_format="%.2f"
)

print("Processed Dataset Saved")

