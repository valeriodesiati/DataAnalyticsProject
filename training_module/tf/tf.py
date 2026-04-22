import time
import copy
import torch
import random
import pickle
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline as ImbPipeline
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_selection import VarianceThreshold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder, StandardScaler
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
# Definizione del modello TabTransformer con commenti
# ---------------------------
class TabTransformer(torch.nn.Module):
    def __init__(self, num_features, num_classes, dim_embedding=8, num_heads=2, num_layers=2):
        super(TabTransformer, self).__init__()
        # Layer di embedding: mappa le feature input in uno spazio di dimensione dim_embedding
        self.embedding = torch.nn.Linear(num_features, dim_embedding)
        
        # Definizione di un singolo layer del transformer encoder
        # d_model rappresenta la dimensione dell'embedding e nhead il numero di teste
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=dim_embedding, 
            nhead=num_heads, 
            batch_first=True  # L'input è della forma (batch, seq_length, feature)
        )
        
        # Composizione del transformer con num_layers ripetizioni del layer definito sopra
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Layer finale di classificazione: mappa l'embedding risultante al numero di classi
        self.classifier = torch.nn.Linear(dim_embedding, num_classes)

    def forward(self, x):
        # Applica il layer di embedding alle feature in input
        x = self.embedding(x)
        
        # Aggiunge una dimensione relativa alla lunghezza della sequenza, formando (batch, 1, dim_embedding)
        x = x.unsqueeze(1)
        
        # Trasponi il tensore per avere la dimensione della sequenza in prima posizione: (seq_length, batch, dim_embedding)
        x = x.transpose(0, 1)
        
        # Applica il transformer per incorporare relazioni contestuali tra le posizioni della sequenza
        x = self.transformer(x)
        
        # Effettua un pooling medio lungo la dimensione della sequenza per aggregare le informazioni (risultato: (batch, dim_embedding))
        x = torch.mean(x, dim=0)
        
        # Passaggio finale attraverso il classificatore per ottenere le logits per ogni classe
        x = self.classifier(x)
        return x

# ---------------------------
# Funzioni per l'addestramento e la valutazione
# ---------------------------
def train_model(model, criterion, optimizer, epochs, data_loader, val_loader, device, scheduler, patience):
    # Inizializzazione di variabili utili per il training
    n_iter = 0                                  # Contatore iterazioni
    best_model = None                           # Per salvare il modello con la migliore performance sulla validation
    best_val_loss = float('inf')                # Inizializza la best validation loss
    epochs_since_last_improvement = 0           # Contatore per il meccanismo di early stopping
    start = time.time()                         # Tempo di inizio training
    loss_history = []                           # Lista per memorizzare la loss del training per ogni epoca
    val_loss_history = []                       # Lista per memorizzare la loss della validation per ogni epoca
    train_acc_history = []
    val_acc_history = []

    # Inizia il ciclo per le epoche
    for epoch in range(epochs):
        model.train()                           # Imposta il modello in modalità training
        start_epoch = time.time()               # Tempo di inizio epoca
        loss_train = 0                          # Accumulatore della loss per l'epoca

        # Ciclo sul batch per il training
        for data, targets in data_loader:
            data, targets = data.to(device), targets.to(device)  # Carica dati e target sul device
            optimizer.zero_grad()                # Azzera i gradienti
            outputs = model(data)                # Forward pass
            loss = criterion(outputs, targets.long())  # Calcola la loss
            loss.backward()                      # Backward pass per il calcolo dei gradienti
            optimizer.step()                     # Aggiorna i pesi del modello
            n_iter += 1                          # Aggiorna il contatore delle iterazioni
            loss_train += loss.item()            # Somma la loss corrente

        scheduler.step()                         # Aggiorna il learning rate utilizzando lo scheduler
        loss_train /= len(data_loader)           # Calcola la loss media sul training

        # Calcola la loss sul validation set
        val_loss, _, _ = test_model(model, criterion, val_loader)
        
        # Calcolo dell'accuracy sul training
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for data, targets in data_loader:
                data, targets = data.to(device), targets.to(device)
                outputs = model(data)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_true.extend(targets.cpu().numpy())
        train_acc = accuracy_score(all_true, all_preds)
        train_acc_history.append(train_acc)

        # Calcolo dell'accuracy sulla validation
        # (puoi riutilizzare test_model o duplicare il codice)
        _, y_val_pred_logits, y_val_true = test_model(model, criterion, val_loader)
        y_val_pred = torch.argmax(y_val_pred_logits, dim=1).cpu().numpy()
        val_acc = accuracy_score(y_val_true.cpu().numpy(), y_val_pred)
        val_acc_history.append(val_acc)

        # Salva le cronologie della loss
        loss_history.append(loss_train)
        val_loss_history.append(val_loss)

        # Meccanismo di early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss            # Aggiorna il miglior valore di validation loss
            best_model = copy.deepcopy(model)   # Salva una copia del modello con condizione migliore
            epochs_since_last_improvement = 0   # Reset del contatore di early stopping
        elif epochs_since_last_improvement >= patience:
            # Se non c'è miglioramento per un numero di epoche pari a 'patience', ferma l'addestramento
            break
        else:
            epochs_since_last_improvement += 1  # Incrementa il contatore se non c'è stato miglioramento

        # Stampa in console informazioni sull'epoca corrente
        print('Epoch [{}/{}] - {:.2f} seconds - train_loss: {:.6f} - val_loss: {:.6f} - patience: {}'.format(
            epoch+1, epochs, time.time() - start_epoch, loss_train, val_loss, epochs_since_last_improvement), end='\r')

    # Stampa del tempo totale di addestramento e il miglior valore di validation loss ottentuo
    print('\nTraining ended after {:.2f} seconds - Best val_loss: {:.6f}'.format(time.time() - start, best_val_loss))

    # Restituisce il modello migliore e le cronologie delle loss
    return best_model, loss_history, val_loss_history, train_acc_history, val_acc_history

def test_model(model, criterion, loader):
    model.eval()
    # Inizializzazione dei tensori per salvare le predizioni e i target reali
    y_pred = torch.tensor([], device=device)
    y_true = torch.tensor([], device=device, dtype=torch.long)
    total_loss = 0.0

    for data, targets in loader:
        data, targets = data.to(device), targets.to(device)
        preds = model(data)
        loss = criterion(preds, targets.long())
        total_loss += loss.item()

        # accumulo staccando dal grafo
        y_pred   = torch.cat((y_pred, preds.detach().squeeze()), dim=0)
        y_true   = torch.cat((y_true, targets.detach()), dim=0)

    avg_loss = total_loss / len(loader)
    return avg_loss, y_pred.squeeze(), y_true.squeeze()

# ---------------------------
# Funzione per il calcolo delle predizioni e delle metriche
# ---------------------------
def predict_model(model, data, batch_size=256):
    """
    Funzione di utility per ottenere le predizioni dal modello TabTransformer.
    Converte i dati in tensore, esegue il forward pass in modalità evaluation e restituisce
    le predizioni come array numpy.
    """
    model.eval()
    preds = []
    data_tensor = torch.tensor(data, dtype=torch.float32)
    data_loader = DataLoader(data_tensor, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device)
            output = model(batch)
            _, predicted = torch.max(output, 1)
            preds.extend(predicted.cpu().numpy())
    return np.array(preds)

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

# Scaling
scaler = StandardScaler()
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

# Conversione in tensori
X_train_tensor = torch.tensor(X_train_resampled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_resampled, dtype=torch.long)

X_val_tensor = torch.tensor(X_val_preprocessed, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val, dtype=torch.long)

X_test_tensor = torch.tensor(X_test_preprocessed, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

# ---------------------------
# Grid Search
# ---------------------------

param_grid = {
    'dim_embedding': [16, 32],
    'num_heads': [2, 4],
    'num_layers': [3, 4],
    'learning_rate': [5e-4, 1e-4],
    'batch_size': [64, 128],
    'patience': [7]
}

best_hyperparameters = None
best_val_loss = float('inf')
best_model = None
best_train_hist, best_val_hist = None, None
best_train_acc_hist, best_val_acc_hist = None, None

# Itera su tutte le combinazioni possibili di iperparametri definiti in param_grid
for params in itertools.product(*param_grid.values()):
    # Decomponi i parametri della combinazione corrente in variabili individuali
    dim_embedding, num_heads, num_layers, lr, batch_size, patience = params

    # Stampa dei parametri correnti per monitorare l'esecuzione
    print(f"Testing hyperparameters: dim_embedding={dim_embedding}, num_heads={num_heads}, num_layers={num_layers}, lr={lr}, batch_size={batch_size}, patience={patience}")

    # Creazione del modello TabTransformer con i parametri correnti
    model = TabTransformer(
        num_features=X_train_resampled.shape[1],
        num_classes=len(np.unique(y_train)),
        dim_embedding=dim_embedding,
        num_heads=num_heads,
        num_layers=num_layers
    ).to(device)
    
    # Definizione della loss e dell'ottimizzatore
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    # Scheduler per aggiornare il learning rate ogni 10 epoche
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

    # Creazione dei DataLoader per il training e la validazione
    train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=batch_size, shuffle=True)
    # Per il validatore si usa un batch unico contenente tutti gli esempi
    val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=y_val_tensor.shape[0], shuffle=False)

    # Addestramento del modello per 50 epoche con early stopping basato su patience
    model, loss_history, val_loss_history, train_acc_history, val_acc_history = train_model(
        model, 
        criterion, 
        optimizer, 
        epochs=50, 
        data_loader=train_loader, 
        val_loader=val_loader, 
        device=device, 
        scheduler=scheduler, 
        patience=patience
    )

    # Valutazione sul validation set per ottenere la loss corrente
    val_loss, _, _ = test_model(model, criterion, val_loader)

    # Se la loss corrente è migliore della migliore loss trovata finora, aggiorna i parametri
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_hyperparameters = params
        best_model = model
        # Salvataggio delle cronologie di loss per il training e la validazione
        best_train_hist = loss_history
        best_val_hist = val_loss_history
        best_train_acc_hist = train_acc_history    
        best_val_acc_hist   = val_acc_history      

# ---------------------------
# Plot Learning Curve
# ---------------------------
# Numero di epoche
epochs = range(1, len(best_train_hist) + 1)

# --- Plot e salvataggio della Loss Curve ---
plt.figure()
plt.plot(epochs, best_train_hist, label='Train Loss')
plt.plot(epochs, best_val_hist,   label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve')
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve_tf.png')
plt.close()

# --- Plot e salvataggio della Accuracy Curve ---
plt.figure()
plt.plot(epochs, best_train_acc_hist, label='Train Accuracy')
plt.plot(epochs, best_val_acc_hist,   label='Val Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curve')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_curve_tf.png')
plt.close()

# ---------------------------
# Calcolo delle metriche e confronto tra Training e Test
# ---------------------------
# Calcolo delle metriche sul Training Set
y_train_pred = predict_model(best_model, X_train_resampled, batch_size=256)
train_accuracy = accuracy_score(y_train_resampled, y_train_pred)
train_balanced_accuracy = balanced_accuracy_score(y_train_resampled, y_train_pred)
train_f1 = f1_score(y_train_resampled, y_train_pred, average='weighted')
train_cm = confusion_matrix(y_train_resampled, y_train_pred)

print("\nMetriche sul Training Set:")
print(f"Accuracy: {train_accuracy}")
print(f"Balanced Accuracy: {train_balanced_accuracy}")
print(f"F1 Score: {train_f1}")
print("Confusion Matrix:")
print(train_cm)

# Calcolo delle metriche sul Test Set
y_test_pred = predict_model(best_model, X_test_preprocessed, batch_size=256)
test_accuracy = accuracy_score(y_test, y_test_pred)
test_balanced_accuracy = balanced_accuracy_score(y_test, y_test_pred)
test_f1 = f1_score(y_test, y_test_pred, average='weighted')
test_cm = confusion_matrix(y_test, y_test_pred)

print("\nMetriche sul Test Set:")
print(f"Accuracy: {test_accuracy}")
print(f"Balanced Accuracy: {test_balanced_accuracy}")
print(f"F1 Score: {test_f1}")
print("Confusion Matrix:")
print(test_cm)

print("\nConfronto Metriche Training vs Test:")
print(f"Accuracy: {train_accuracy} (train) vs {test_accuracy} (test)")
print(f"Balanced Accuracy: {train_balanced_accuracy} (train) vs {test_balanced_accuracy} (test)")
print(f"F1 Score: {train_f1} (train) vs {test_f1} (test)")

# ---------------------------
# Salvataggio degli artefatti
# ---------------------------
# Pesi del modello
torch.save(best_model.state_dict(), 'tf_state_dict.pth')

# Altri artefatti
artifacts = {
    'preprocessing_pipeline': preprocessing_pipeline,
    'scaler': scaler,
    'label_encoder': le,
    'smote': smote,
    'best_hyperparameters': best_hyperparameters,
    'model_class': TabTransformer,
    'model_init_args': {
        'num_features': X_train_resampled.shape[1],
        'num_classes': len(np.unique(y_train))
    }
}
with open('tf.pkl', 'wb') as f:
    pickle.dump(artifacts, f)
