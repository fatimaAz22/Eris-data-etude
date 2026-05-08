import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.utils import shuffle 
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             matthews_corrcoef, log_loss, roc_auc_score, 
                             confusion_matrix, balanced_accuracy_score)


print("partie 2_1")
df = pd.read_csv('iris_dataset.csv')
print(df.head())
X = df.drop(columns=['species'])
y = df['species']
X , y = shuffle(X , y, random_state=42)
print(df.dtypes)
print(X.describe())
print(y.value_counts())
print("===========")
df.hist(bins = 10 , figsize=(10,8), color = 'red' , edgecolor = 'blue')
plt.suptitle("analyse par histogramme")
plt.show()
print("=========")
plt.figure(figsize=(8,5))
sns.boxplot(x='species',y='sepal length (cm)',data = df,palette='pastel')
plt.title("la longueur des sépales par espèce")
plt.show()
print("=========")
plt.figure(figsize=(8, 6))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title("Matrice de Corrélation")
plt.show()


print("partie 2_2 ===========")
print(df.isnull().sum())
df_nettoyage = df.dropna().copy()
print("=======d= IOR ")
features = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
for col in features:
    Q1 = df_nettoyage[col].quantile(0.25)
    Q3 = df_nettoyage[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_nettoyage = df_nettoyage[(df_nettoyage[col] >= lower_bound) & (df_nettoyage[col] <= upper_bound)]
print( "valeur apres suppression",len(df_nettoyage))
print('=======================')

le = LabelEncoder()
df_nettoyage['species']= le.fit_transform(df_nettoyage['species'])

print('standarisation ==================')
X = df_nettoyage.drop(columns=['species'])
y = df_nettoyage['species']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)



best_k = 1
best_score = 0
for k in range(1, 15):
    model_knn = KNeighborsClassifier(n_neighbors=k)
    model_knn.fit(X_train_scaled, y_train)
    score = model_knn.score(X_test_scaled, y_test)
    if score > best_score:
        best_score = score
        best_k = k


models = {
    "KNN": KNeighborsClassifier(n_neighbors=best_k),
    "SVM": SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=200)
}


predictions = {}
probabilities = {}

for name, model in models.items():
    X_train_to_use = X_train_scaled if name in ["KNN", "SVM", "Logistic Regression"] else X_train
    X_test_to_use = X_test_scaled if name in ["KNN", "SVM", "Logistic Regression"] else X_test
    
    model.fit(X_train_to_use, y_train)
    predictions[name] = model.predict(X_test_to_use)
    probabilities[name] = model.predict_proba(X_test_to_use)

print("\n--- Tableau Comparatif des Performances---")

def get_metrics(y_true, y_pred, y_prob):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted'),
        'Recall': recall_score(y_true, y_pred, average='weighted'),
        'F1-score': f1_score(y_true, y_pred, average='weighted'),
        'Balanced Accuracy': balanced_accuracy_score(y_true, y_pred),
        'MCC': matthews_corrcoef(y_true, y_pred),
        'Log Loss': log_loss(y_true, y_prob),
        'ROC AUC': roc_auc_score(y_true, y_prob, multi_class='ovr')
    }

report = {}
for name in models.keys():
    report[name] = get_metrics(y_test, predictions[name], probabilities[name])

df_comparison = pd.DataFrame(report).T
print(df_comparison)


plt.figure(figsize=(10, 6))
df_plot = df_comparison['F1-score'].sort_values(ascending=False).reset_index()
df_plot.columns = ['Modèle', 'F1-score']
ax = sns.barplot(x='Modèle', y='F1-score', data=df_plot, palette='Blues_r')
plt.title('Comparaison des modèles (Métrique: F1-score)', fontsize=14, fontweight='bold')

for p in ax.patches:
    ax.annotate(format(p.get_height(), '.3f'), 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', xytext = (0, 9), textcoords = 'offset points')
plt.show()

for name, model in models.items():
    X_data = X_train_scaled if name in ["KNN", "SVM", "Logistic Regression"] else X_train
    
    
    train_sizes, train_scores, test_scores = learning_curve(
        model, X_data, y_train, cv=5, scoring='f1_weighted'
    )
    plt.figure(figsize=(6, 4))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), label="Train")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), label="Validation")
    plt.title(f"Learning Curve - {name}")
    plt.legend()
    plt.show()

  
    plt.figure(figsize=(5, 4))
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"Confusion Matrix - {name}")
    plt.show()