import copy
import torch
import pickle
import random
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from pytorch_tabnet.tab_model import TabNetClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import VarianceThreshold
from pytorch_tabnet.pretraining import TabNetPretrainer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix

# ---------------------------
# Impostazione del device
# ---------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("Device: {}".format(device))

# ---------------------------
# Funzione per fissare il seed e garantire la riproducibilità
# ---------------------------
def fix_random(seed: int) -> None:
    """Fix all the possible sources of randomness.
    
    Questo metodo imposta il seed per numpy, random e torch,
    riducendo la variabilità dovuta a fattori casuali nelle esecuzioni.
    
    Args:
        seed: il seed da utilizzare per le varie librerie.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
    # Disabilita la modalità benchmark di cuDNN per maggiore riproducibilità
    torch.backends.cudnn.benchmark = False

# Impostazione del seed
seed = 42 
fix_random(seed)  # Applica il seed per garantire riproducibilità

# ---------------------------
# Definizione dei transformer personalizzati per la pipeline di preprocessing
# ---------------------------

class HighCorrelationRemover(BaseEstimator, TransformerMixin):
    """
    Trasformatore personalizzato per rimuovere le feature con alta correlazione.
    Vengono eliminate le colonne che presentano una correlazione assoluta superiore alla soglia specificata.
    """
    def __init__(self, threshold=0.8):
        self.threshold = threshold
        self.correlated_features = []

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        corr_matrix = X_df.corr().abs()
        # Prende la parte superiore della matrice (evitando la duplicazione delle informazioni)
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        # Identifica le colonne che hanno almeno una correlazione superiore alla soglia
        self.correlated_features = [column for column in upper.columns if any(upper[column] > self.threshold)]
        return self

    def transform(self, X):
        # Converte X in DataFrame, elimina le colonne correlate e restituisce un array numpy
        return pd.DataFrame(X).drop(columns=self.correlated_features, errors='ignore').to_numpy()

class OutlierHandler(BaseEstimator, TransformerMixin):
    """
    Trasformatore personalizzato per gestire gli outlier nei dati numerici.
    Gli outlier vengono sostituiti con la mediana della colonna corrispondente.
    """
    def __init__(self):
        self.medians_ = {}
        self.Q1_ = {}
        self.Q3_ = {}
        self.IQR_ = {}

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        # Per ogni colonna numerica si calcolano il Q1, Q3, l'IQR e la mediana
        for col in X_df.select_dtypes(include=[np.number]).columns:
            self.Q1_[col] = X_df[col].quantile(0.25)
            self.Q3_[col] = X_df[col].quantile(0.75)
            self.IQR_[col] = self.Q3_[col] - self.Q1_[col]
            self.medians_[col] = X_df[col].median()
        return self

    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        # Per ogni colonna numerica, identifica e sostituisce gli outlier con la mediana
        for col in set(self.IQR_.keys()).intersection(X_df.columns):
            mask = (X_df[col] < (self.Q1_[col] - 1.5 * self.IQR_[col])) | (X_df[col] > (self.Q3_[col] + 1.5 * self.IQR_[col]))
            X_df[col] = np.where(mask, self.medians_[col], X_df[col])
        return X_df

# ---------------------------
# Caricamento e preprocessing iniziale del dataset
# ---------------------------

df = pd.read_csv('train_dataset.csv', sep=",", low_memory=False, na_values="-")

df = df.drop(columns=['label'])

# Gestione dei valori nulli:
# Calcola la percentuale di valori mancanti per ciascuna feature
missing_percentage = df.isnull().mean() * 100
# Identifica le feature con almeno il 99% di valori nulli e le elimina
features_to_drop = missing_percentage[missing_percentage >= 99].index
df = df.drop(columns=features_to_drop)

# Per le feature che hanno ancora valori nulli, sostituisce i valori mancanti con la moda della colonna
features_with_nulls = df.columns[df.isnull().any()].tolist()
for feature in features_with_nulls:
    df[feature] = df[feature].fillna(df[feature].mode()[0])

# Separazione delle feature (X) e del target (y)
X = df.drop(columns=['type'])
le = LabelEncoder()
y = le.fit_transform(df['type'])

# Suddivisione dei dati in training, validation e test set in 70%, 15%, 15%
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test   = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# ---------------------------
# Creazione della pipeline di preprocessing
# ---------------------------
# Identifica le colonne non numeriche per applicare il TargetEncoder
non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# Crea un ColumnTransformer che applica il TargetEncoder alle feature non numeriche e lascia passare le altre
preprocessor = ColumnTransformer(
    transformers=[
        ('target_enc', TargetEncoder(), non_numeric_cols)
    ],
    remainder='passthrough'
)

# Crea la pipeline di preprocessing completa, composta dai seguenti passaggi:
#  1. OutlierHandler: gestisce gli outlier sostituendoli con la mediana.
#  2. ColumnTransformer: applica il TargetEncoder alle colonne non numeriche.
#  3. VarianceThreshold: rimuove le feature con varianza inferiore a 0.01.
#  4. HighCorrelationRemover: rimuove le feature altamente correlate (soglia > 0.8).
preprocessing_pipeline = ImbPipeline([
    ('outlier_handler', OutlierHandler()),
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold(threshold=0.01)),
    ('correlation_remover', HighCorrelationRemover(threshold=0.8))
])

# Applica il fit della pipeline sul training set e trasforma
X_train_preprocessed = preprocessing_pipeline.fit_transform(X_train, y_train)
X_val_preprocessed   = preprocessing_pipeline.transform(X_val)
X_test_preprocessed  = preprocessing_pipeline.transform(X_test)

# MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(X_train_preprocessed)
X_train_preprocessed = scaler.transform(X_train_preprocessed)
X_val_preprocessed   = scaler.transform(X_val_preprocessed)
X_test_preprocessed  = scaler.transform(X_test_preprocessed)

# ---------------------------
# Applicazione di SMOTE solo sul training set
# ---------------------------
# SMOTE viene utilizzato per bilanciare le classi del training set
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_preprocessed, y_train)

input_dim_for_saving = X_train_resampled.shape[1]
output_dim_for_model = len(le.classes_) # Numero di classi uniche

# ---------------------------
# Definizione del modello TabNet
# ---------------------------
class TabNet(torch.nn.Module):
    def __init__(self, n_d, n_a, n_steps, gamma, optimizer_fn, n_independent, n_shared, epsilon, seed, lambda_sparse, clip_value, momentum, optimizer_params, scheduler_params, mask_type, scheduler_fn, device_name, output_dim, batch_size, num_epochs, unsupervised_model, verbose=0):
        super(TabNet, self).__init__()
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.unsupervised_model = unsupervised_model
        self.network = TabNetClassifier(
            n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma,
            optimizer_fn=optimizer_fn,
            optimizer_params=optimizer_params,
            scheduler_fn=scheduler_fn,
            scheduler_params=scheduler_params,
            n_independent=n_independent, n_shared=n_shared,
            epsilon=epsilon, seed=seed, lambda_sparse=lambda_sparse,
            clip_value=clip_value, momentum=momentum,
            mask_type=mask_type, device_name=device_name,
            verbose=verbose
        )
        self.history = {}

    def fit_model(self, X_train, y_train, X_val, y_val, criterion):
        """
        Addestra il modello supervisionato utilizzando il metodo fit del TabNetClassifier.
        Utilizza sia il training set che il validation set per monitorare le metriche di apprendimento.
        """
        self.history = self.network.fit(
            X_train=X_train, y_train=y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_name=['train', 'valid'], # Nomi per i set di valutazione
            eval_metric=['accuracy', 'logloss'], # Metriche da monitorare
            patience=10, # Patience per early stopping nel training supervisionato
            batch_size=self.batch_size,
            virtual_batch_size=min(128, self.batch_size), # virtual_batch_size non può essere > batch_size
            num_workers=0,
            drop_last=False, # Cambiato a False per includere l'ultimo batch più piccolo
            max_epochs=self.num_epochs,
            loss_fn=criterion, # Funzione di loss
            from_unsupervised=self.unsupervised_model 
        )
        return self.history

    def predict(self, X):
        return self.network.predict(X)

    def explain(self, X):
        return self.network.explain(X)

    def feature_importances(self):
        return self.network.feature_importances_

def get_unsupervised_model(n_d_a, n_step, n_independent, n_shared, gamma, lr, seed_val):
    """
    Crea e restituisce un modello TabNetPretrainer per il pre-training non supervisionato.
    """
    tabnet_params = dict(
        n_d=n_d_a, n_a=n_d_a, n_steps=n_step, gamma=gamma,
        n_independent=n_independent, n_shared=n_shared,
        lambda_sparse=1e-3,
        optimizer_fn=torch.optim.AdamW,
        optimizer_params=dict(lr=lr),
        mask_type="sparsemax",
        seed=seed_val, 
        verbose=0
    )
    return TabNetPretrainer(**tabnet_params)

# ---------------------------
# Configurazione degli iperparametri
# ---------------------------
nums_epochs_list = [50]  # Numero di epoche per il training
batch_sizes_list = [32, 64] # Dimensioni dei batch
patience_pretrain_list = [7] # Patience per il pre-training
n_d_a_list = [64] # Dimensione delle feature interne (n_d e n_a)
n_shared_list = [1] # Numero di layer condivisi
n_independents_list = [1] # Numero di layer indipendenti per passo
n_steps_list = [8] # Numero di passi decisionali
gamma_list = [1.1] # Coefficiente per la sparsità
epsilon_list = [1e-15] # Valore per stabilità numerica
learning_rate_list = [0.001] # Tasso di apprendimento
pretraining_ratio_list = [0.5] # Rapporto di utilizzo del pre-training
momentum_list = [0.95] # Momentum per l'ottimizzatore

hyperparameters = list(itertools.product(
    nums_epochs_list, batch_sizes_list, patience_pretrain_list, n_d_a_list,
    n_independents_list, n_shared_list, n_steps_list, gamma_list,
    epsilon_list, learning_rate_list, pretraining_ratio_list, momentum_list
))
n_comb = len(hyperparameters)
print(f'\nNumber of hyperparameter combinations: {n_comb}')

# ---------------------------
# Ricerca degli iperparametri migliori
# ---------------------------
current_iter = 0
criterion = torch.nn.CrossEntropyLoss() # Funzione di loss per classificazione
best_acc = -np.inf
best_history = None
best_model = None
best_hyperparameters_dict = {} # Salva gli iperparametri come dizionario

for num_epochs, batch_size, patience_pt, n_d_a_val, n_i, n_s, n_steps_val, gamma_val, epsilon_val, lr, pretraining_ratio_val, moment_val in hyperparameters:
    current_iter += 1
    print(f'\nIteration {current_iter}/{n_comb}')
    current_hyperparams = {
        "num_epochs": num_epochs, "batch_size": batch_size, "patience_pretrain": patience_pt,
        "n_d_a": n_d_a_val, "n_independent": n_i, "n_shared": n_s, "n_steps": n_steps_val,
        "gamma": gamma_val, "epsilon": epsilon_val, "lr": lr,
        "pretraining_ratio": pretraining_ratio_val, "momentum": moment_val
    }
    print(f'Hyperparameters: {current_hyperparams}')

    # Pre-training non supervisionato
    unsupervised_model_instance = get_unsupervised_model(
        n_d_a_val, n_steps_val, n_i, n_s, gamma_val, lr, seed
    )
    unsupervised_model_instance.fit(
        X_train=X_train_resampled,
        eval_set=[X_val_preprocessed], 
        max_epochs=num_epochs, 
        patience=patience_pt,
        batch_size=batch_size,
        virtual_batch_size=min(128, batch_size),
        num_workers=0,
        drop_last=False,
        pretraining_ratio=pretraining_ratio_val,
    )

    model_instance = TabNet(
        n_d=n_d_a_val, n_a=n_d_a_val, n_steps=n_steps_val, gamma=gamma_val,
        optimizer_fn=torch.optim.AdamW,
        n_independent=n_i, n_shared=n_s, epsilon=epsilon_val, seed=seed,
        lambda_sparse=1e-4, # Lambda per la regolarizzazione della sparsità
        clip_value=1.0, momentum=moment_val,
        optimizer_params=dict(lr=lr),
        scheduler_params=dict(step_size=10, gamma=0.9), 
        mask_type='sparsemax',
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        device_name=device,
        output_dim=output_dim_for_model, 
        batch_size=batch_size, num_epochs=num_epochs,
        unsupervised_model=unsupervised_model_instance, verbose=0
    )
    
    history = model_instance.fit_model(
        X_train_resampled, y_train_resampled, 
        X_val_preprocessed, y_val, 
        criterion
    )

    # Valutazione sul validation set
    y_pred_val = model_instance.predict(X_val_preprocessed)
    acc = accuracy_score(y_val, y_pred_val)

    if acc > best_acc:
        best_acc = acc
        best_history = history # Salva la history del modello
        best_model = copy.deepcopy(model_instance) # Deepcopy per salvare lo stato del modello
        best_hyperparameters_dict = current_hyperparams

# ---------------------------
# Calcolo delle metriche e confronto tra Training e Test
# ---------------------------
y_train_pred = best_model.predict(X_train_resampled)
train_accuracy = accuracy_score(y_train_resampled, y_train_pred)
train_balanced_accuracy = balanced_accuracy_score(y_train_resampled, y_train_pred)
train_f1 = f1_score(y_train_resampled, y_train_pred, average='weighted')
train_cm = confusion_matrix(y_train_resampled, y_train_pred)

print("\nMetriche sul Training Set (ricampionato):")
print(f"Accuracy: {train_accuracy}")
print(f"Balanced Accuracy: {train_balanced_accuracy}")
print(f"F1 Score (weighted): {train_f1}")
print("Confusion Matrix (Train):\n", train_cm)

y_test_pred = best_model.predict(X_test_preprocessed)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_balanced_accuracy = balanced_accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average='weighted')
test_cm = confusion_matrix(y_test, y_test_pred)

print("\nMetriche sul Test Set:")
print(f"Accuracy: {test_accuracy}")
print(f"Balanced Accuracy: {test_balanced_accuracy}")
print(f"F1 Score (weighted): {test_f1}")
print(" Confusion Matrix (Test):\n", test_cm)

print("\nConfronto Metriche Training (resampled) vs Test:")
print(f"Accuracy: {train_accuracy} (train) vs {test_accuracy} (test)")
print(f"Balanced Accuracy: {train_balanced_accuracy} (train) vs {test_balanced_accuracy} (test)")
print(f"F1 Score: {train_f1} (train) vs {test_f1} (test)")

# ---------------------------
# Salvataggio degli artefatti
# ---------------------------
torch.save(best_model.network.network.state_dict(), 'tb_state_dict.pth')

model_artifacts = {
    'preprocessing_pipeline': preprocessing_pipeline,
    'scaler': scaler,
    'label_encoder': le, # Oggetto LabelEncoder fittato
    'best_hyperparameters': best_hyperparameters_dict,
    'input_dim_processed': input_dim_for_saving, # Dimensione input dopo preprocessing e SMOTE
    'output_dim_model': output_dim_for_model, # Numero di classi target
    'best_validation_accuracy': best_acc,
    'class_names': le.classes_.tolist() # Nomi delle classi per riferimento
}

with open('tb.pkl', 'wb') as f: # Nome file come da richiesta originale
    pickle.dump(model_artifacts, f)
