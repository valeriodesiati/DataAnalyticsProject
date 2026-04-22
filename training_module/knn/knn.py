import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsClassifier
from imblearn.pipeline import Pipeline as ImbPipeline  
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit, learning_curve

# ===========================
# Definizione dei Transformer
# ===========================
class HighCorrelationRemover(BaseEstimator, TransformerMixin):
    """
    Rimuove le feature con correlazione assoluta superiore alla soglia impostata.
    Durante il fit individua le colonne ad alta correlazione e le memorizza;
    in transform le elimina restituendo un array numpy.
    """
    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.correlated_features = []
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        corr_matrix = X_df.corr().abs()
        # Considera solo la parte superiore della matrice per evitare duplicati
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        # Identifica colonne con almeno una correlazione > threshold
        self.correlated_features = [
            col for col in upper.columns if any(upper[col] > self.threshold)
        ]
        return self
    
    def transform(self, X):
        # Elimina le colonne ad alta correlazione individuate in fit
        return (
            pd.DataFrame(X)
            .drop(columns=self.correlated_features, errors='ignore')
            .to_numpy()
        )

class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Sostituisce gli outlier nelle colonne numeriche con la mediana corrispondente.
    Calcola Q1, Q3, IQR e mediana durante il fit;
    in transform individua i valori fuori dal range [Q1 - 1.5*IQR, Q3 + 1.5*IQR] e li sostituisce.
    """
    def __init__(self):
        self.medians_ = {}
        self.Q1_ = {}
        self.Q3_ = {}
        self.IQR_ = {}
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        # Calcola statistiche per ogni colonna numerica
        for col in X_df.select_dtypes(include=[np.number]).columns:
            self.Q1_[col] = X_df[col].quantile(0.25)
            self.Q3_[col] = X_df[col].quantile(0.75)
            self.IQR_[col] = self.Q3_[col] - self.Q1_[col]
            self.medians_[col] = X_df[col].median()
        return self
    
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        # Sostituisce gli outlier con la mediana calcolata in fit
        for col in set(self.IQR_).intersection(X_df.columns):
            mask = (
                (X_df[col] < (self.Q1_[col] - 1.5 * self.IQR_[col])) |
                (X_df[col] > (self.Q3_[col] + 1.5 * self.IQR_[col]))
            )
            X_df[col] = np.where(mask, self.medians_[col], X_df[col])
        return X_df

# ======================================
# Caricamento e pulizia iniziale del dataset
# ======================================
df = pd.read_csv('train_dataset.csv', sep=",", low_memory=False, na_values='-')

# Rimuove la colonna di label originale (non il target finale)
df = df.drop(columns=['label'])

# Elimina feature con >= 99% di valori mancanti
missing_pct = df.isnull().mean() * 100
to_drop = missing_pct[missing_pct >= 99].index
df = df.drop(columns=to_drop)

# Imputa i restanti missing con la moda di colonna
for col in df.columns[df.isnull().any()]:
    df[col] = df[col].fillna(df[col].mode()[0])

# Separa feature e target (type)
X = df.drop(columns=['type'])
le = LabelEncoder()
y = le.fit_transform(df['type'])

# Suddivide in training (70%), validation (15%) e test (15%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# ===================================================
# Pipeline di preprocessing: encoding, outlier, feature selec
# ===================================================
# Identifica colonne categoriche per il TargetEncoder
non_num_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Applica TargetEncoder alle colonne non numeriche; lascia invariate le altre
preprocessor = ColumnTransformer(
    transformers=[
        ('target_enc', TargetEncoder(), non_num_cols)
    ],
    remainder='passthrough'
)

# Costruisce pipeline con:
# 1. OutlierHandler
# 2. TargetEncoder su categoriali
# 3. Rimozione bassa varianza (<0.01)
# 4. Rimozione alta correlazione (>0.8)
preprocessing_pipeline = ImbPipeline([
    ('outlier_handler', OutlierHandler()),
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold(threshold=0.01)),
    ('correlation_remover', HighCorrelationRemover(threshold=0.8))
])

# Applica fit e transform sul training; poi solo transform su validazione e test
X_train_pp = preprocessing_pipeline.fit_transform(X_train, y_train)
X_val_pp   = preprocessing_pipeline.transform(X_val)
X_test_pp  = preprocessing_pipeline.transform(X_test)

# ======================================
# Normalizzazione con MinMaxScaler [0,1]
# ======================================
scaler = MinMaxScaler(feature_range=(0, 1))
X_train_pp = scaler.fit_transform(X_train_pp)
X_val_pp   = scaler.transform(X_val_pp)
X_test_pp  = scaler.transform(X_test_pp)

# ======================================
# Bilanciamento classi con SMOTE (solo train)
# ======================================
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train_pp, y_train)

# =======================================================
# Preparazione GridSearch con split definito (train+val)
# =======================================================
# Index per PredefinedSplit: -1 per train resampled, 0 per val
split_index = [-1] * len(X_train_res) + [0] * len(X_val_pp)
X_comb = np.vstack((X_train_res, X_val_pp))
y_comb = np.concatenate((y_train_res, y_val))

# Pipeline solo classificatore KNN
def_classifier = ImbPipeline([
    ('classifier', KNeighborsClassifier(algorithm='kd_tree'))
])

# Griglia iperparametri per KNN
param_grid = {
    'classifier__n_neighbors': [3, 5, 7, 9, 11],
    'classifier__weights': ['distance'],
    'classifier__metric': ['euclidean', 'manhattan']
}

# PredefinedSplit per usare il nostro split_index
ps = PredefinedSplit(test_fold=split_index)

grid_search = GridSearchCV(
    def_classifier,
    param_grid,
    cv=ps,
    scoring='accuracy',
    n_jobs=-1,
    verbose=3
)
# Esegue grid search su training+validation
grid_search.fit(X_comb, y_comb)

# ======================================
# Learning curve su train+val
# ======================================
train_sizes, train_scores, val_scores = learning_curve(
    def_classifier,
    X_comb, y_comb,
    cv=ps,
    scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)
# Calcola media e deviazione
train_mean = np.mean(train_scores, axis=1)
train_std  = np.std(train_scores,  axis=1)
val_mean   = np.mean(val_scores,   axis=1)
val_std    = np.std(val_scores,    axis=1)

# Salva grafico learning curve
plt.figure()
plt.plot(train_sizes, train_mean, label='Train Accuracy')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)
plt.plot(train_sizes, val_mean,   label='Validation Accuracy')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2)
plt.xlabel('Training set size')
plt.ylabel('Accuracy')
plt.title('Learning Curve KNN')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve_knn.png')
plt.close()

# ==============================
# Valutazione finale sul test set
# ==============================
best_model = grid_search.best_estimator_

# Previsioni su test e train
y_test_pred  = best_model.predict(X_test_pp)
y_train_pred = best_model.predict(X_train_res)

# Stampa parametri ottimali
print(f"Best Parameters: {grid_search.best_params_}")

# Calcola metriche su test
acc_test  = accuracy_score(y_test, y_test_pred)
bal_acc   = balanced_accuracy_score(y_test, y_test_pred)
f1_test   = f1_score(y_test, y_test_pred, average='weighted')
print(f'Accuracy: {acc_test}')
print(f'Balanced Accuracy: {bal_acc}')
print(f'F1-score: {f1_test}')
print('Confusion Matrix:\n', confusion_matrix(y_test, y_test_pred))

# Calcola metriche su train resampled e gap di performance
acc_train = accuracy_score(y_train_res, y_train_pred)
bal_train = balanced_accuracy_score(y_train_res, y_train_pred)
f1_train  = f1_score(y_train_res, y_train_pred, average='weighted')
print(f"Training Accuracy: {acc_train}, Test Accuracy: {acc_test}, Gap: {acc_train - acc_test}")
print(f"Training Balanced Accuracy: {bal_train}, Test Balanced Accuracy: {bal_acc}, Gap: {bal_train - bal_acc}")
print(f"Training F1-score: {f1_train}, Test F1-score: {f1_test}, Gap: {f1_train - f1_test}")

# ==============================
# Salvataggio oggetti per futuri usi
# ==============================
with open('best_knn.save', 'wb') as f:
    pickle.dump(best_model, f)
with open('preprocessing_pipeline_knn.save', 'wb') as f:
    pickle.dump(preprocessing_pipeline, f)
with open('preprocessor_knn.save', 'wb') as f:
    pickle.dump(preprocessor, f)
with open('scaler_knn.save', 'wb') as f:
    pickle.dump(scaler, f)
with open('label_encoder_knn.save', 'wb') as f:
    pickle.dump(le, f)
with open('smote_knn.save', 'wb') as f:
    pickle.dump(smote, f)
