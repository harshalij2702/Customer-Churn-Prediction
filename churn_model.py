# -------------------------------
# Import Libraries
# -------------------------------
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, roc_auc_score

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

# -------------------------------
# Task 1: Data Preparation
# -------------------------------
df = pd.read_csv("Telco_Customer_Churn_Dataset.csv")

df = df.drop(columns=["customerID"])
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

df = pd.get_dummies(df, drop_first=True)

df.to_csv("filter_data.csv", index=False)

print("Data prepared successfully")

# -------------------------------
# Task 2: Exploratory Data Analysis
# -------------------------------
churn_rate = df["Churn_Yes"].mean() * 100
print("Churn Rate:", churn_rate)

# Churn Distribution
plt.figure(figsize=(6,4))
sns.countplot(x="Churn_Yes", data=df)
plt.title("Churn Distribution")
plt.savefig("outputs/churn_distribution.png")
plt.close()

# Gender vs Churn
plt.figure(figsize=(6,4))
sns.countplot(x="gender_Male", hue="Churn_Yes", data=df)
plt.title("Gender vs Churn")
plt.savefig("outputs/gender_vs_churn.png")
plt.close()

# Partner vs Churn
plt.figure(figsize=(6,4))
sns.countplot(x="Partner_Yes", hue="Churn_Yes", data=df)

plt.savefig("outputs/partner_vs_churn.png")
plt.close()

# Tenure Distribution
plt.figure(figsize=(6,4))
sns.histplot(df["tenure"], bins=30)

plt.savefig("outputs/tenure_distribution.png")
plt.close()

# Tenure vs Churn
plt.figure(figsize=(6,4))
sns.boxplot(x="Churn_Yes", y="tenure", data=df)

plt.savefig("outputs/tenure_vs_churn.png")
plt.close()

# -------------------------------
# Task 3: Customer Segmentation
# -------------------------------
df['TenureGroup'] = pd.cut(df['tenure'],
                          bins=[0,12,24,48,72,100],
                          labels=['0-1yr','1-2yr','2-4yr','4-6yr','6yr+'])

df['ChargeGroup'] = pd.cut(df['MonthlyCharges'],
                          bins=[0,30,60,90,120],
                          labels=['Low','Medium','High','Very High'])

print("Segmentation done")

# -------------------------------
# Task 4: Model Training
# -------------------------------
# Remove categorical segmentation columns
df = df.drop(['TenureGroup', 'ChargeGroup'], axis=1)

X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

params = {
    'C': [0.01, 0.1, 1, 10],
    'solver': ['lbfgs', 'liblinear']
}

model = LogisticRegression(max_iter=2000)

grid = GridSearchCV(model, params, cv=5)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# -------------------------------
# Task 5: Model Evaluation
# -------------------------------
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:,1]

print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.savefig("outputs/roc_curve.png")
plt.close()

# AUC Score
auc = roc_auc_score(y_test, y_prob)
print("\nAUC Score:", auc)

# -------------------------------
# Save Results
# -------------------------------
with open("outputs/results.txt", "w") as f:
    f.write("Model Evaluation Results\n")
    f.write("========================\n")

    f.write(f"Accuracy: {accuracy_score(y_test, y_pred)}\n")
    f.write(f"AUC Score: {auc}\n\n")

    f.write("Confusion Matrix:\n")
    f.write(str(confusion_matrix(y_test, y_pred)) + "\n\n")

    f.write("Classification Report:\n")
    f.write(classification_report(y_test, y_pred))

print("Results saved successfully")

# -------------------------------
# Task 6: Business Recommendations
# -------------------------------
# Insights:
# - Customers with low tenure are more likely to churn
# - Customers with month-to-month contracts show higher churn rates
# - Customers with high monthly charges tend to churn more

# Problems:
# - New customers are leaving early
# - Month-to-month plans increase churn
# - High pricing leads to churn

# Recommendations:
# - Provide onboarding support for new customers
# - Encourage long-term contracts with offers
# - Provide discounts for high-paying customers

# High-Value Customers:
# - Customers with high charges and long tenure
# - Should be targeted with retention strategies

# Business Impact:
# - Reducing churn increases revenue and retention