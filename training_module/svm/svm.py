import pickle
import numpy as np
import pandas as pd
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from category_encoders import BinaryEncoder
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit, learning_curve

# =======================================
# Impostazioni generali e seme casuale
# =======================================
SEED = 42  # garanzia di riproducibilità

# =======================================
# Transformer personalizzato per outlier
# =======================================
class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Gestisce gli outlier nelle variabili numeriche.
    - fit: calcola Q1, Q3, IQR e mediana per ciascuna colonna
    - transform: sostituisce i valori fuori dal range [Q1-1.5*IQR, Q3+1.5*IQR] con la mediana
    """
    def __init__(self):
        self.medians_ = {}
        self.Q1_ = {}
        self.Q3_ = {}
        self.IQR_ = {}
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        # Calcolo delle statistiche per ogni colonna numerica
        for col in X_df.select_dtypes(include=[np.number]).columns:
            self.Q1_[col] = X_df[col].quantile(0.25)
            self.Q3_[col] = X_df[col].quantile(0.75)
            self.IQR_[col] = self.Q3_[col] - self.Q1_[col]
            self.medians_[col] = X_df[col].median()
        return self
    
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        # Individua e sostituisce gli outlier con la mediana
        for col in set(self.IQR_).intersection(X_df.columns):
            mask = (
                (X_df[col] < (self.Q1_[col] - 1.5 * self.IQR_[col])) |
                (X_df[col] > (self.Q3_[col] + 1.5 * self.IQR_[col]))
            )
            X_df[col] = np.where(mask, self.medians_[col], X_df[col])
        return X_df

# =======================================
# Caricamento e pulizia iniziale del dataset
# =======================================
df = pd.read_csv('train_dataset.csv', sep=',', low_memory=False, na_values='-')
# Rimuove la colonna 'label' superflua
df.drop(columns=['label'], inplace=True)

# Rimozione feature con >=99% di missing
missing_pct = df.isnull().mean() * 100
drop_cols = missing_pct[missing_pct >= 99].index
df.drop(columns=drop_cols, inplace=True)

# Imputazione dei rimanenti missing con la moda
df_columns_with_null = df.columns[df.isnull().any()]
for col in df_columns_with_null:
    df[col].fillna(df[col].mode()[0], inplace=True)

# Separazione feature X e target y
X = df.drop(columns=['type'])
le = LabelEncoder()
y = le.fit_transform(df['type'])

# =======================================
# Split in training (80%), validation (10%), test (10%)
# =======================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=SEED
)

# =======================================
# Pipeline di preprocessing
# =======================================
# Identifica colonne categoriche per BinaryEncoder
non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Configura ColumnTransformer con BinaryEncoder sulle categoriali
preprocessor = ColumnTransformer([
    ('binary_enc', BinaryEncoder(), non_numeric_cols)
], remainder='passthrough')

# Definisce la pipeline di preprocessing:
# 1) OutlierHandler, 2) BinaryEncoder, 3) rimozione feature a bassa varianza
preprocessing_pipeline = ImbPipeline([
    ('outlier_handler', OutlierHandler()),
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold(threshold=0.01))
])

# Applica fit_transform su training e transform su validation/test
X_train_pp = preprocessing_pipeline.fit_transform(X_train, y_train)
X_val_pp   = preprocessing_pipeline.transform(X_val)
X_test_pp  = preprocessing_pipeline.transform(X_test)

# =======================================
# Standardizzazione con StandardScaler
# =======================================
scaler = StandardScaler()
# Fit solo sul training per evitare data leakage
scaler.fit(X_train_pp)
# Trasforma tutti i set
X_train_pp = scaler.transform(X_train_pp)
X_val_pp   = scaler.transform(X_val_pp)
X_test_pp  = scaler.transform(X_test_pp)

# =======================================
# Bilanciamento classi con SMOTE (solo train)
# =======================================
smote = SMOTE(random_state=SEED)
X_train_res, y_train_res = smote.fit_resample(X_train_pp, y_train)

# =======================================
# Preparazione GridSearch con PredefinedSplit
# =======================================
# -1 per train, 0 per validation nel test_fold
split_index = [-1] * len(X_train_res) + [0] * len(X_val_pp)
predefined_split = PredefinedSplit(test_fold=split_index)

# Unisce train resampled e validation per CV
X_combined = np.vstack((X_train_res, X_val_pp))
y_combined = np.concatenate((y_train_res, y_val))

# =======================================
# Pipeline solo classificatore SVC
# =======================================
classifier_pipeline = ImbPipeline([
    ('classifier', SVC(random_state=SEED))
])

# Parametri per tuning dell'SVM
grid_params = {
    'classifier__C': [0.1, 1],
    'classifier__gamma': ['scale'],
    'classifier__kernel': ['rbf']
}

# Configura GridSearchCV
grid_search = GridSearchCV(
    classifier_pipeline,
    grid_params,
    cv=predefined_split,
    scoring='accuracy',
    n_jobs=-1,
    verbose=3
)
# Esegue ricerca iperparametri
grid_search.fit(X_combined, y_combined)

# =======================================
# Calcolo learning curve per SVM
# =======================================
train_sizes, train_scores, val_scores = learning_curve(
    classifier_pipeline,
    X_combined, y_combined,
    cv=predefined_split,
    scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)
# Media dei punteggi di train e validation
train_mean = np.mean(train_scores, axis=1)
val_mean   = np.mean(val_scores,   axis=1)

# Plot e salvataggio learning curve
plt.figure()
plt.plot(train_sizes, train_mean, label='Train Accuracy')
plt.plot(train_sizes, val_mean,   label='Validation Accuracy')
plt.xlabel('Training Set Size')
plt.ylabel('Accuracy')
plt.title('Learning Curve SVM')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve_svm.png')
plt.close()

# =======================================
# Valutazione finale sul test set
# =======================================
best_model = grid_search.best_estimator_

# Predizioni su test e train resampled
y_test_pred  = best_model.predict(X_test_pp)
y_train_pred = best_model.predict(X_train_res)

# Stampa dei parametri ottimali
print(f"Best Parameters: {grid_search.best_params_}")

# Calcolo metriche sul test set
acc_test = accuracy_score(y_test, y_test_pred)
bal_acc_test = balanced_accuracy_score(y_test, y_test_pred)
f1_test = f1_score(y_test, y_test_pred, average='weighted')
print(f"Test Accuracy: {acc_test}")
print(f"Test Balanced Accuracy: {bal_acc_test}")
print(f"Test F1-score: {f1_test}")
print('Confusion Matrix:\n', confusion_matrix(y_test, y_test_pred))

# Calcolo metriche e gap sul training
acc_train = accuracy_score(y_train_res, y_train_pred)
bal_acc_train = balanced_accuracy_score(y_train_res, y_train_pred)
f1_train = f1_score(y_train_res, y_train_pred, average='weighted')
print(f"Training Accuracy: {acc_train}, Gap: {acc_train - acc_test}")
print(f"Training Balanced Accuracy: {bal_acc_train}, Gap: {bal_acc_train - bal_acc_test}")
print(f"Training F1-score: {f1_train}, Gap: {f1_train - f1_test}")

# =======================================
# Salvataggio modelli e oggetti di preprocessing
# =======================================
with open('best_svm.save', 'wb') as f:
    pickle.dump(best_model, f)
with open('preprocessing_pipeline_svm.save', 'wb') as f:
    pickle.dump(preprocessing_pipeline, f)
with open('preprocessor_svm.save', 'wb') as f:
    pickle.dump(preprocessor, f)
with open('scaler_svm.save', 'wb') as f:
    pickle.dump(scaler, f)
with open('label_encoder_svm.save', 'wb') as f:
    pickle.dump(le, f)
with open('smote_svm.save', 'wb') as f:
    pickle.dump(smote, f)