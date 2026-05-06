import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.metrics import accuracy_score 
from sklearn.preprocessing import StandardScaler 
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
import warnings 
warnings.filterwarnings('ignore') 

RANDOM_SEED = 10

print("Loading dataset...")

df = pd.read_csv('parkinsons.data') 

print(f"The dataset contains {df.shape[0]} recordings and {df.shape[1]} columns.\n")


groups = df['name']

y = df['status']

X = df.drop(columns=['name', 'status']) 


status_counts = y.value_counts()

parkinsons_total = status_counts[1]

healthy_total = status_counts[0]

print(f"Parkinson's recordings: {parkinsons_total}")
print(f"Healthy recordings:     {healthy_total}\n")


gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_SEED) 

train_idx, test_idx = next(gss.split(X, y, groups)) 

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

total_recordings = len(X)
train_percent = (len(X_train) / total_recordings) * 100
test_percent = (len(X_test) / total_recordings) * 100

print(f"Training data size: {len(X_train)} recordings ({train_percent:.0f}%)")
print(f"Testing data size:  {len(X_test)} recordings ({test_percent:.0f}%)")


scaler = StandardScaler() 

X_train_scaled = scaler.fit_transform(X_train) 
X_test_scaled = scaler.transform(X_test)

train_counts = y_train.value_counts()
test_counts = y_test.value_counts()

print("\n--- Distribution in Training Set ---")
print(f"Parkinson's:        {train_counts[1]} recordings")
print(f"Healthy:            {train_counts[0]} recordings")

print("\n--- Distribution in Testing Set ---")
print(f"Parkinson's:        {test_counts.get(1, 0)} recordings")
print(f"Healthy:            {test_counts.get(0, 0)} recordings\n")


print("\nGenerating Pie Chart...")

class_counts = df['status'].value_counts()


plt.figure(figsize=(6, 6))

plt.pie(class_counts, 
        labels=['Parkinson\'s (1)', 'Healthy (0)'], 
        autopct='%1.1f%%', 
        colors=['#1f77b4', '#ff7f0e'])

plt.title('Distribution of Healthy vs. Parkinson\'s Recordings in the Dataset')

plt.show()


# Logistic Regression 

lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, lr_pred)

# SVM

svm_model = SVC(kernel='linear', random_state=RANDOM_SEED)
svm_model.fit(X_train_scaled, y_train)
svm_pred = svm_model.predict(X_test_scaled)
svm_accuracy = accuracy_score(y_test, svm_pred)

# K-NN

knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train_scaled, y_train)
knn_pred = knn_model.predict(X_test_scaled)
knn_accuracy = accuracy_score(y_test, knn_pred)

# Random Forest

rf_model = RandomForestClassifier(n_estimators=5, random_state=RANDOM_SEED)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)
rf_accuracy = accuracy_score(y_test, rf_pred)


print("\nResults:")
print(f"-----------------------------------")
print(f"Logistic Regression Score: {accuracy * 100:.2f}%")
print(f"SVM Score:                 {svm_accuracy * 100:.2f}%")
print(f"K-NN Score:                {knn_accuracy * 100:.2f}%")
print(f"Random Forest Score:       {rf_accuracy * 100:.2f}%")
print(f"----------------------------------- \n")


print("Generating 2x2 Confusion Matrix Dashboard...")

lr_cm = confusion_matrix(y_test, lr_pred)
svm_cm = confusion_matrix(y_test, svm_pred)
knn_cm = confusion_matrix(y_test, knn_pred)
rf_cm = confusion_matrix(y_test, rf_pred)


max_val = max(lr_cm.max(), svm_cm.max(), knn_cm.max(), rf_cm.max())

fig, axes = plt.subplots(2, 2, figsize=(10, 8))

# Top-Left: Logistic Regression 
sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], 
            cbar=False, vmin=0, vmax=max_val,
            xticklabels=['Pred Healthy', 'Pred Sick'], 
            yticklabels=['Actual Healthy', 'Actual Sick'])
axes[0, 0].set_title('Logistic Regression')

# Top-Right: SVM
sns.heatmap(svm_cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1], 
            cbar=False, vmin=0, vmax=max_val,
            xticklabels=['Pred Healthy', 'Pred Sick'], 
            yticklabels=['Actual Healthy', 'Actual Sick'])
axes[0, 1].set_title('Support Vector Machine (SVM)')

# Bottom-Left: K-NN 
sns.heatmap(knn_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0], 
            cbar=False, vmin=0, vmax=max_val,
            xticklabels=['Pred Healthy', 'Pred Sick'], 
            yticklabels=['Actual Healthy', 'Actual Sick'])
axes[1, 0].set_title('K-Nearest Neighbors')

# Bottom-Right: Random Forest
sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1], 
            cbar=True, vmin=0, vmax=max_val,
            xticklabels=['Pred Healthy', 'Pred Sick'], 
            yticklabels=['Actual Healthy', 'Actual Sick'])
axes[1, 1].set_title('Random Forest')

plt.tight_layout()
plt.show()


print("\nGenerating Comparative Feature Importance Dashboard...")

lr_importances = np.abs(lr_model.coef_[0])
svm_importances = np.abs(svm_model.coef_[0])

rf_importances = rf_model.feature_importances_

feature_names = X.columns


# Logistic Regression
lr_df = pd.DataFrame({'Feature': feature_names, 'Importance': lr_importances})
lr_df = lr_df.sort_values(by='Importance', ascending=False)

# SVM
svm_df = pd.DataFrame({'Feature': feature_names, 'Importance': svm_importances})
svm_df = svm_df.sort_values(by='Importance', ascending=False)

# Random Forest
rf_df = pd.DataFrame({'Feature': feature_names, 'Importance': rf_importances})
rf_df = rf_df.sort_values(by='Importance', ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Logistic Regression
sns.barplot(x='Importance', y='Feature', data=lr_df, palette='Blues_r', ax=axes[0])
axes[0].set_title('Logistic Regression')
axes[0].set_xlabel('Coefficient Magnitude')

# SVM 
sns.barplot(x='Importance', y='Feature', data=svm_df, palette='Greens_r', ax=axes[1])
axes[1].set_title('Support Vector Machine (Linear)')
axes[1].set_xlabel('Coefficient Magnitude')
axes[1].set_ylabel('')

# Random Forest 
sns.barplot(x='Importance', y='Feature', data=rf_df, palette='Purples_r', ax=axes[2])
axes[2].set_title('Random Forest')
axes[2].set_xlabel('Importance Score')
axes[2].set_ylabel('')

plt.tight_layout()
plt.show()

print("Done.")