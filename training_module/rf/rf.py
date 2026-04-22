import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline  
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit, learning_curve

# =======================================
# Impostazioni generali e costante random
# =======================================
SEED = 42  # per garantire riproducibilità dei risultati

# ===========================================
# Transformer personalizzati per il preprocessing
# ===========================================
class HighCorrelationRemover(BaseEstimator, TransformerMixin):
    """
    Rimuove le colonne con correlazione assoluta > soglia.
    - During fit: individua coppie di colonne altamente correlate
    - During transform: elimina queste colonne
    """
    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.correlated_features = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        # Matrice di correlazione assoluta
        corr_matrix = X_df.corr().abs()
        # Prendi la parte superiore per evitare duplicazioni
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        # Trova colonne da rimuovere
        self.correlated_features = [
            col for col in upper.columns if any(upper[col] > self.threshold)
        ]
        return self

    def transform(self, X):
        # Converte in DataFrame, rimuove colonne e torna a numpy array
        return (
            pd.DataFrame(X)
            .drop(columns=self.correlated_features, errors='ignore')
            .to_numpy()
        )

class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Sostituisce gli outlier nelle colonne numeriche con la mediana.
    - During fit: calcola Q1, Q3, IQR e mediana per ogni colonna numerica
    - During transform: sostituisce valori < Q1-1.5*IQR o > Q3+1.5*IQR
    """
    def __init__(self):
        self.Q1_ = {}
        self.Q3_ = {}
        self.IQR_ = {}
        self.medians_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        # Calcola statistiche di dispersione per ogni colonna numerica
        for col in X_df.select_dtypes(include=[np.number]).columns:
            self.Q1_[col] = X_df[col].quantile(0.25)
            self.Q3_[col] = X_df[col].quantile(0.75)
            self.IQR_[col] = self.Q3_[col] - self.Q1_[col]
            self.medians_[col] = X_df[col].median()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        # Sostituisci outlier con la mediana calcolata
        for col in self.IQR_:
            if col in X_df:
                mask = (
                    (X_df[col] < self.Q1_[col] - 1.5 * self.IQR_[col]) |
                    (X_df[col] > self.Q3_[col] + 1.5 * self.IQR_[col])
                )
                X_df[col] = np.where(mask, self.medians_[col], X_df[col])
        return X_df

# =====================================
# Caricamento e pulizia del dataset
# =====================================
df = pd.read_csv('train_dataset.csv', sep=',', low_memory=False, na_values='-')
# Rimuovi colonna 'label' non utilizzata
df.drop(columns=['label'], inplace=True)

# Elimina feature con >=99% di missing
missing_pct = df.isnull().mean() * 100
drop_cols = missing_pct[missing_pct >= 99].index.tolist()
df.drop(columns=drop_cols, inplace=True)

# Imputa valori mancanti rimanenti con la moda
df.fillna(df.mode().iloc[0], inplace=True)

# Separa feature (X) e target (y)
X = df.drop(columns=['type'])
le = LabelEncoder()
y = le.fit_transform(df['type'])

# =====================================
# Split in training (80%), validation (10%) e test (10%)
# =====================================
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=SEED
)

# =====================================
# Pipeline di preprocessing
# =====================================
# Identifica colonne categoriche per l'encoding
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Applica TargetEncoder sulle variabili categoriali, passthrough per le altre
preprocessor = ColumnTransformer(
    [('target_enc', TargetEncoder(), cat_cols)],
    remainder='passthrough'
)

# Costruisci pipeline con:
# 1) OutlierHandler
# 2) TargetEncoder
# 3) Rimozione feature a bassa varianza (<0.01)
# 4) Rimozione feature ad alta correlazione (>0.8)
preprocessing_pipeline = ImbPipeline([
    ('outlier_handler', OutlierHandler()),
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold(threshold=0.01)),
    ('correlation_remover', HighCorrelationRemover(threshold=0.8))
])

# Applica preprocessing a train, validation e test
X_train_transformed = preprocessing_pipeline.fit_transform(X_train, y_train)
X_val_transformed   = preprocessing_pipeline.transform(X_val)
X_test_transformed  = preprocessing_pipeline.transform(X_test)

# =====================================
# Bilanciamento classi con SMOTE (solo train)
# =====================================
smote = SMOTE(random_state=SEED)
X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_transformed, y_train
)

# =====================================================
# Preparazione per GridSearch con PredefinedSplit
# =====================================================
# -1 per train, 0 per validation nel test_fold
split_index = [-1] * len(X_train_resampled) + [0] * len(X_val_transformed)
X_combined = np.vstack((X_train_resampled, X_val_transformed))
y_combined = np.concatenate((y_train_resampled, y_val))

# Pipeline finale contenente solo il modello
classifier_pipeline = ImbPipeline([
    ('classifier', RandomForestClassifier(random_state=SEED))
])

# Definizione griglia iperparametri per RandomForest
param_grid = {
    'classifier__n_estimators': [100, 200],
    'classifier__max_depth': [10, None],
    'classifier__min_samples_split': [2, 5],
    'classifier__min_samples_leaf': [1, 2],
    'classifier__bootstrap': [True, False]
}

# Configura GridSearchCV con il nostro split
predefined_split = PredefinedSplit(test_fold=split_index)

grid_search = GridSearchCV(
    classifier_pipeline,
    param_grid,
    cv=predefined_split,
    scoring='accuracy',
    n_jobs=-1,
    verbose=3
)
# Esecuzione della ricerca degli iperparametri
grid_search.fit(X_combined, y_combined)

# =====================================
# Calcolo e salvataggio della Learning Curve
# ======================================
train_sizes, train_scores, val_scores = learning_curve(
    classifier_pipeline,
    X_combined, y_combined,
    cv=predefined_split,
    scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 10),
    n_jobs=-1
)

# Media e deviazione standard delle prestazioni
train_mean = np.mean(train_scores, axis=1)
train_std  = np.std(train_scores,  axis=1)
val_mean   = np.mean(val_scores,   axis=1)
val_std    = np.std(val_scores,    axis=1)

# Plot e salvataggio del grafico della learning curve
plt.figure()
plt.plot(train_sizes, train_mean, label='Train Accuracy')
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2)
plt.plot(train_sizes, val_mean,   label='Validation Accuracy')
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2)
plt.xlabel('Training set size')
plt.ylabel('Accuracy')
plt.title('Learning Curve RandomForest')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve_rf.png')
plt.close()

# =====================================
# Valutazione finale sul test set
# =====================================
best_model = grid_search.best_estimator_

# Predizioni su test e train resampled
y_test_pred  = best_model.predict(X_test_transformed)
y_train_pred = best_model.predict(X_train_resampled)

# Stampa parametri ottimali
print(f"Best Parameters: {grid_search.best_params_}")

# Calcolo metriche su test set
acc_test  = accuracy_score(y_test, y_test_pred)
bal_acc   = balanced_accuracy_score(y_test, y_test_pred)
f1_test   = f1_score(y_test, y_test_pred, average='weighted')
print(f"Test Accuracy: {acc_test}")
print(f"Test Balanced Accuracy: {bal_acc}")
print(f"Test F1-score: {f1_test}")
print('Confusion Matrix:\n', confusion_matrix(y_test, y_test_pred))

# Calcolo metriche su training resampled e divario
acc_train = accuracy_score(y_train_resampled, y_train_pred)
bal_train = balanced_accuracy_score(y_train_resampled, y_train_pred)
f1_train  = f1_score(y_train_resampled, y_train_pred, average='weighted')
print(f"Training Accuracy: {acc_train}, Gap: {acc_train - acc_test}")
print(f"Training Balanced Accuracy: {bal_train}, Gap: {bal_train - bal_acc}")
print(f"Training F1-score: {f1_train}, Gap: {f1_train - f1_test}")

# =====================================
# Salvataggio di modelli e pipeline
# =====================================
with open('best_rf.save', 'wb') as f:
    pickle.dump(best_model, f)
with open('preprocessing_pipeline_rf.save', 'wb') as f:
    pickle.dump(preprocessing_pipeline, f)
with open('preprocessor_rf.save', 'wb') as f:
    pickle.dump(preprocessor, f)
with open('label_encoder_rf.save', 'wb') as f:
    pickle.dump(le, f)
with open('smote_rf.save', 'wb') as f:
    pickle.dump(smote, f)