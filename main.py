# import dependencies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier

# load the dataset and overview the data
data = pd.read_csv("C:/Users/Smit Kumavat/Downloads/Loan_Default.csv")
print("Dataset shape:\n", data.shape)

# Show all columns
pd.set_option('display.max_columns', None)
print("Data overview:")
print(data.head())

# Check dtypes and unique values for object columns
print("\nUnique values in categorical features:")
for col in data.select_dtypes(include='object').columns:
    print(col, ":", data[col].unique())

# Separate features and labels
X = data.drop("Status", axis=1)
y = data["Status"]

# Define feature types
numeric_features = ['loan_amount', 'rate_of_interest', 'Interest_rate_spread',
                    'Upfront_charges', 'term', 'property_value', 'income',
                    'Credit_Score', 'LTV', 'dtir1']

ordinal_features = [
    'Credit_Worthiness', 'open_credit', 'business_or_commercial',
    'Neg_ammortization', 'interest_only', 'lump_sum_payment',
    'age', 'submission_of_application']

onehot_features = [
    'loan_limit', 'Gender', 'approv_in_adv', 'loan_type', 'loan_purpose',
    'construction_type', 'occupancy_type', 'Secured_by', 'total_units',
    'credit_type', 'co-applicant_credit_type', 'Region', 'Security_Type']

# Fill NaNs
X[ordinal_features] = X[ordinal_features].fillna('Unknown')
X[onehot_features] = X[onehot_features].fillna('Unknown')
X[numeric_features] = X[numeric_features].fillna(0)

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('ord', OrdinalEncoder(), ordinal_features),
        ('one', OneHotEncoder(handle_unknown='ignore'), onehot_features)
    ]
)

# Final pipeline (without PCA)
pipeline = Pipeline(steps=[
    ('preprocessing', preprocessor),
    ('model', RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1
    ))
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the pipeline
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]  # For ROC AUC

# Evaluation
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print(f"\nROC AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

# Feature importance (only if PCA is not used)
model = pipeline.named_steps['model']
feature_names = (
    numeric_features +
    ordinal_features +
    list(pipeline.named_steps['preprocessing']
         .named_transformers_['one']
         .get_feature_names_out(onehot_features))
)
importances = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

# Display top 10 features
print("\nTop 10 Most Important Features:")
print(feature_importance_df.head(10))

# Plot feature importances
# plt.figure(figsize=(10, 6))
# plt.barh(range(10), feature_importance_df.head(10)['importance'])
# plt.yticks(range(10), feature_importance_df.head(10)['feature'])
# plt.xlabel('Feature Importance')
# plt.title('Top 10 Feature Importances - Random Forest')
# plt.gca().invert_yaxis()
# plt.tight_layout()
# plt.show()
