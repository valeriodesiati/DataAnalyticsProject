import os
import torch
import random
import pickle
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from sklearn import preprocessing 
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import LabelEncoder
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import train_test_split
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.feature_selection import VarianceThreshold
from torch.utils.data import DataLoader, Dataset, SubsetRandomSampler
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
    """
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
# Definizione del dataset personalizzato per PyTorch
# Questo dataset permette di preparare i dati per l’addestramento del modello,
# convertendo le feature e le etichette in tensori PyTorch.
# La classe eredita da torch.utils.data.Dataset, rendendola compatibile con DataLoader.
# ---------------------------
class MyDataset(Dataset):
    def __init__(self, X, y):
        # Converte le feature in tensori di tipo Float.
        # Questo è necessario per eseguire le operazioni in PyTorch.
        self.X = torch.FloatTensor(X)
        
        # Converte le etichette in tensori di tipo Long.
        # LongTensor è richiesto per le funzioni di loss che gestiscono la classificazione.
        self.y = torch.LongTensor(y)
        
        # Salva il numero di feature, utile ad esempio per definire il layer di input del modello.
        self.num_features = X.shape[1]
        # Determina il numero di classi uniche presenti nelle etichette,
        # necessario per definire il layer di output del modello.
        self.num_classes = len(np.unique(y))

    def __len__(self):
        # Restituisce il numero totale di campioni del dataset.
        # Questo metodo viene utilizzato da DataLoader per sapere quante iterazioni eseguire.
        return self.X.shape[0]

    def __getitem__(self, idx):
        # Ritorna un singolo campione del dataset,
        # sotto forma di tupla contenente le feature e la corrispondente etichetta.
        # L’indice idx permette di estrarre il campione corretto.
        return self.X[idx, :], self.y[idx]

# ---------------------------
# Definizione del modello Feed Forward Plus
# ---------------------------
class FeedForwardPlus(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size, depth=1, batch_norm=False, drop=0):
        """
        Inizializza il modello Feed Forward.
        
        Args:
            input_size: dimensione delle feature di input.
            num_classes: numero di classi in output.
            hidden_size: numero di neuroni nei layer nascosti.
            depth: numero di blocchi nascosti da aggiungere.
            batch_norm: se utilizzare o meno il Batch Normalization.
            drop: valore di dropout (0 indica assenza di dropout).
        """
        super(FeedForwardPlus, self).__init__()
        
        model = []
        # Primo layer lineare che mappa l'input in hidden_size
        model += [nn.Linear(input_size, hidden_size)]
        if batch_norm:
            # Aggiunge il Batch Normalization se richiesto
            model += [nn.BatchNorm1d(hidden_size)]
        # Funzione di attivazione ReLU
        model += [nn.ReLU()]
        
        for _ in range(depth): # Per i layer nascosti aggiuntivi
            model += [nn.Linear(hidden_size, hidden_size)]
            if batch_norm:
                model += [nn.BatchNorm1d(hidden_size)]
            model += [nn.ReLU()]
            if drop > 0: # Applica dropout dopo ogni blocco nascosto
                model += [nn.Dropout(drop)]
        
        # Incapsula i layer in un modulo sequenziale
        self.model = nn.Sequential(*model)
        # Layer finale che mappa da hidden_size al numero di classi
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Passaggio in avanti: calcola le attivazioni e poi la predizione finale
        h = self.model(x)
        out = self.output(h)
        return out

# ---------------------------
# Funzione per il training del modello
# ---------------------------
def train_model(model, criterion, optimizer, num_epochs, train_loader, val_loader, device, writer, log_name):
    """
    Funzione per addestrare il modello.
    
    Args:
        model: il modello da addestrare.
        criterion: funzione di loss.
        optimizer: ottimizzatore.
        num_epochs: numero di epoche per il training.
        train_loader: DataLoader per i dati di training.
        val_loader: DataLoader per i dati di validazione.
        device: dispositivo (CPU o GPU).
        writer: oggetto SummaryWriter per TensorBoard.
        log_name: nome del file per salvare il modello.
    
    Restituisce:
        Il modello addestrato, storici train e validation.
    """
    best_valid_loss = float('inf')
    train_loss_history, val_loss_history = [], []
    train_acc_history, val_acc_history   = [], []

    for epoch in range(num_epochs):
        # ---- TRAIN ----
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(Xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item()*Xb.size(0)
            preds = out.argmax(dim=1)
            correct += (preds==yb).sum().item()
            total   += yb.size(0)

        epoch_loss = running_loss/total
        epoch_acc  = correct/total
        train_loss_history.append(epoch_loss)
        train_acc_history.append(epoch_acc)
        writer.add_scalar("Loss/train", epoch_loss, epoch)
        writer.add_scalar("Acc/train",  epoch_acc, epoch)

        # ---- VALIDATION ----
        model.eval()
        val_running_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                out = model(Xb)
                loss = criterion(out, yb)

                val_running_loss += loss.item()*Xb.size(0)
                preds = out.argmax(dim=1)
                val_correct += (preds==yb).sum().item()
                val_total   += yb.size(0)

        val_loss = val_running_loss/val_total
        val_acc  = val_correct/val_total
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/val", val_acc,   epoch)

        # salva modello migliore sulla loss di val
        if val_loss < best_valid_loss:
            best_valid_loss = val_loss
            torch.save(model.state_dict(), f'models/{log_name}.pth')

    return model, train_loss_history, val_loss_history, train_acc_history, val_acc_history

# ---------------------------
# Funzione per la valutazione del modello sui dati
# ---------------------------
def test_model(model, data_loader, device):
    """
    Valuta il modello calcolando le predizioni.
    
    Args:
        model: il modello addestrato.
        data_loader: DataLoader contenente i dati da valutare.
        device: dispositivo (CPU o GPU).
    
    Restituisce:
        y_test: etichette vere concatenate.
        y_pred_c: etichette predette (massimo argmax sulle predizioni).
        y_pred: output grezzo del modello.
    """
    model.eval()
    y_pred = []
    y_test = []
    with torch.no_grad():
        # Ciclo sui batch del data_loader
        for data, targets in data_loader:
            data, targets = data.to(device), targets.to(device)
            y_pred += [model(data)]
            y_test += [targets]
    
    # Concatenazione dei risultati dei vari batch
    y_test = torch.cat(y_test)
    y_pred = torch.cat(y_pred)
    y_pred_c = y_pred.argmax(dim=1)
    
    return y_test, y_pred_c, y_pred

# ---------------------------
# Funzione per il Grid Search con PredefinedSplit
# ---------------------------
def train_with_grid_search(param_grid, X_combined, y_combined, split_index, input_size, num_classes, device):
    """
    Esegue una ricerca esaustiva (grid search) per trovare i migliori iperparametri
    di un modello FeedForwardPlus utilizzando un split predefinito dei dati.

    Args:
        param_grid (dict): dizionario contenente le liste di valori da testare per:
            - 'hidden_size': numero di neuroni nei layer nascosti.
            - 'depth': numero di blocchi nascosti da aggiungere.
            - 'drop': tasso di dropout.
            - 'batch_norm': boolean, se applicare il Batch Normalization.
        X_combined (np.ndarray): matrice delle feature, unione di training e validazione.
        y_combined (np.ndarray): array delle etichette corrispondenti a X_combined.
        split_index (list of int): lista di indici (-1 per train, 0 per validation) usata
            per separare i dati di training da quelli di validazione.
        input_size (int): numero di feature di input per il modello.
        num_classes (int): numero di classi in output del modello.
        device (torch.device): dispositivo su cui eseguire il training (CPU o GPU).

    Returns:
        best_model (FeedForwardPlus): istanza del modello addestrato con i migliori parametri.
        best_params (dict): dizionario dei parametri ottimali trovati.
        best_accuracy (float): accuratezza ottenuta sul set di validazione con i parametri ottimali.
        best_train_hist (list of float): storia delle loss di training per il modello migliore.
        best_val_hist (list of float): storia delle loss di validazione per il modello migliore.
    """
    
    best_accuracy = 0
    best_params = None
    best_model = None

    # Crea il dataset combinato una volta sola
    combined_dataset = MyDataset(X_combined, y_combined)
    # Estrae gli indici per training e validazione basandosi su split_index globale
    train_indices = np.where(np.array(split_index) == -1)[0]
    val_indices = np.where(np.array(split_index) == 0)[0]

    print("Numero di campioni per il training set:", len(train_indices))
    print("Numero di campioni per il validation set:", len(val_indices))

    # Itera su tutte le combinazioni di iperparametri
    for hidden_size in param_grid['hidden_size']:
        for depth in param_grid['depth']:
            for drop in param_grid['drop']:
                for batch_norm in param_grid['batch_norm']:
                    print(f"Testing params: hidden_size={hidden_size}, depth={depth}, drop={drop}, batch_norm={batch_norm}")

                    # Stampa il numero di campioni per training e validazione
                    print("Numero di campioni per il training set:", len(train_indices))
                    print("Numero di campioni per il validation set:", len(val_indices))

                    # Istanzia il modello FeedForwardPlus con i parametri correnti
                    model = FeedForwardPlus(
                        input_size=input_size,
                        num_classes=num_classes,
                        hidden_size=hidden_size,
                        depth=depth,
                        batch_norm=batch_norm,
                        drop=drop
                    ).to(device)

                    # Definisce la loss e l'ottimizzatore
                    criterion = nn.CrossEntropyLoss()
                    optimizer = optim.Adam(model.parameters(), lr=0.0001)

                    # Crea i sampler per training e validazione usando gli indici predefiniti
                    train_sampler = SubsetRandomSampler(train_indices)
                    val_sampler = SubsetRandomSampler(val_indices)

                    print("Numero di campioni per il training set:", len(train_indices))
                    print("Numero di campioni per il validation set:", len(val_indices))
                    
                    batch_size = min(64, len(train_indices))
                    # Crea i DataLoader per training e validazione
                    train_loader = DataLoader(combined_dataset, batch_size=batch_size, sampler=train_sampler)
                    val_loader = DataLoader(combined_dataset, batch_size=batch_size, sampler=val_sampler, num_workers=4, pin_memory=True)
                    # Inizializza TensorBoard SummaryWriter per monitorare il training
                    writer = SummaryWriter(f'runs/grid_search_h{hidden_size}_d{depth}_dr{drop}_bn{batch_norm}')
                    # Addestra il modello con i dati di training e validazione
                    
                    model, train_loss, val_loss, train_acc, val_acc = train_model(
                        model, criterion, optimizer, 50,
                        train_loader, val_loader,
                        device, writer, "grid_search"
                    )


                    # Valuta le prestazioni sul validation set
                    y_val_true, y_val_pred, _ = test_model(model, val_loader, device)
                    val_accuracy = accuracy_score(y_val_true.cpu().numpy(), y_val_pred.cpu().numpy())
                    print(f"Validation Accuracy: {val_accuracy}")

                    # Salva il modello se le prestazioni migliorano
                    if val_accuracy > best_accuracy:
                        best_accuracy = val_accuracy
                        best_params = {
                            'hidden_size': hidden_size,
                            'depth': depth,
                            'drop': drop,
                            'batch_norm': batch_norm
                        }
                        best_model = model
                        best_train_loss   = train_loss
                        best_val_loss     = val_loss
                        best_train_acc    = train_acc
                        best_val_acc      = val_acc

    return best_model, best_params, best_accuracy, best_train_loss, best_val_loss, best_train_acc, best_val_acc

# ---------------------------
# Funzione per il preprocessing con tecniche di normalizzazione/scaling
# ---------------------------
def preprocess(X_train, X_val, X_test, modality):
    """
    Applica una tecnica di normalizzazione o scaling ai dati.
    
    Args:
        X_train, X_val, X_test: dati di training, validazione e test.
        modality: tipo di normalizzazione/scaling da applicare ('l1', 'l2', 'standard', 'min-max').
    
    Restituisce:
        X_train_p, X_val_p, X_test_p: dati preprocessati.
    """
    X_train_p, X_val_p, X_test_p = X_train, X_val, X_test

    # Se si sceglie la normalizzazione L1 o L2
    if modality in ['l1', 'l2']:
        X_train_p = preprocessing.normalize(X_train, norm=modality)
        X_val_p = preprocessing.normalize(X_val, norm=modality)
        X_test_p = preprocessing.normalize(X_test, norm=modality)

    # Se si sceglie lo scaling standard o min-max
    elif modality in ['standard', 'min-max']:
        if modality == 'standard':
            scaler = preprocessing.StandardScaler()
        elif modality == 'min-max':
            scaler = preprocessing.MinMaxScaler()
        
        # Calcola i parametri dello scaler sui dati di training
        scaler.fit(X_train)
        X_train_p = scaler.transform(X_train)
        X_val_p = scaler.transform(X_val)
        X_test_p = scaler.transform(X_test)

        # Salva lo scaler per un eventuale utilizzo durante il testing
        os.makedirs("models", exist_ok=True)
        with open("models/scaler.save", "wb") as f:
            pickle.dump(scaler, f)

    return X_train_p, X_val_p, X_test_p

# ---------------------------
# Preprocessing dei dati di TRAINING
# ---------------------------
# Carica il dataset da file CSV
df = pd.read_csv('train_dataset.csv', sep=",", low_memory=False, na_values="-")
# Rimuove la colonna 'label' (non necessaria)
df = df.drop(columns=['label'])

# Gestione dei valori nulli: calcola la percentuale di missing per ciascuna feature
missing_percentage = df.isnull().mean() * 100
# Identifica le feature con più del 99% di valori mancanti e le elimina
features_to_drop = missing_percentage[missing_percentage >= 99].index
df = df.drop(columns=features_to_drop)

# Per le feature rimaste con valori nulli, sostituisce i valori mancanti con la moda della feature
features_with_nulls = df.columns[df.isnull().any()].tolist()
for feature in features_with_nulls:
    mode_value = df[feature].mode()[0]
    df[feature] = df[feature].fillna(mode_value)

# Separazione delle feature e del target
X = df.drop(columns=['type'])
le = LabelEncoder()
y = le.fit_transform(df['type'])

# Suddivisione dei dati in training, validazione e test in 70%, 15%, 15%
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# ---------------------------
# Creazione della pipeline di preprocessing
# ---------------------------
# Seleziona le colonne non numeriche per applicare il Target Encoding
non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[
        ('target_enc', TargetEncoder(), non_numeric_cols)
    ],
    remainder='passthrough'  # Mantiene inalterate le altre colonne
)

# Costruisce una pipeline di preprocessing che include il target encoding e la rimozione di feature a bassa varianza
preprocessing_pipeline = ImbPipeline([
    ('preprocessor', preprocessor),
    ('variance_threshold', VarianceThreshold(threshold=0.01)),
])

# Applica la pipeline ai dati di training e trasforma anche validazione e test
X_train_preprocessed = preprocessing_pipeline.fit_transform(X_train, y_train)
X_val_preprocessed = preprocessing_pipeline.transform(X_val)
X_test_preprocessed = preprocessing_pipeline.transform(X_test)

# Applica StandardScaler
modality = 'standard'
X_train_preprocessed, X_val_preprocessed, X_test_preprocessed = preprocess(
    X_train_preprocessed, X_val_preprocessed, X_test_preprocessed, modality
)

# ---------------------------
# Creazione dei DataLoader per training, validazione e test
# ---------------------------
# Converte i dati preprocessati in dataset PyTorch
train_dataset = MyDataset(X_train_preprocessed.astype(np.float32), y_train.astype(np.int64))
val_dataset = MyDataset(X_val_preprocessed.astype(np.float32), y_val.astype(np.int64))
test_dataset = MyDataset(X_test_preprocessed.astype(np.float32), y_test.astype(np.int64))

# Crea i DataLoader per iterare sui dataset durante l'addestramento e la valutazione
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

# ---------------------------
# Grid Search con PredefinedSplit per trovare i migliori iperparametri
# ---------------------------
# Combina i dati di training e validazione per la grid search
X_combined = np.vstack((X_train_preprocessed, X_val_preprocessed))
y_combined = np.concatenate((y_train, y_val))

# Crea gli indici per distinguere training (-1) e validazione (0)
split_index = [-1] * len(X_train_preprocessed) + [0] * len(X_val_preprocessed)

# Definisce la griglia di iperparametri da testare
param_grid = {
    'hidden_size': [64, 128, 256],
    'depth': [1, 2, 3],
    'drop': [0.0, 0.2, 0.5],
    'batch_norm': [True, False]
}

input_size = X_train_preprocessed.shape[1]
num_classes = len(np.unique(y))

# Esegue la grid search per selezionare il miglior modello
best_model, best_params, best_accuracy, best_train_loss, best_val_loss, best_train_acc, best_val_acc = train_with_grid_search(
    param_grid, X_combined, y_combined, split_index,
    input_size, num_classes, device
)

# ---------------------------
# Plot della loss
# ---------------------------
epochs = range(1, len(best_train_loss)+1)

# Loss curve
plt.figure(figsize=(8,5))
plt.plot(epochs, best_train_loss, label='Train Loss')
plt.plot(epochs, best_val_loss,   label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Curve FeedForwardPlus')
plt.legend()
plt.grid(True)
plt.savefig('loss_curve_ff.png')

# Accuracy curve
plt.figure(figsize=(8,5))
plt.plot(epochs, best_train_acc, label='Train Acc')
plt.plot(epochs, best_val_acc,   label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy Curve FeedForwardPlus')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve_ff.png')

# ---------------------------
# Calcolo delle metriche sul training set
# ---------------------------
# Utilizza il DataLoader del training set per valutare il modello
y_train_true, y_train_pred, _ = test_model(best_model, train_loader, device)

# Converte i tensori in array numpy per il calcolo delle metriche con scikit-learn
y_train_true_np = y_train_true.cpu().numpy()
y_train_pred_np = y_train_pred.cpu().numpy()

# Calcola l'accuratezza, la balanced accuracy e l'F1-score (weighted) sul training set
train_accuracy = accuracy_score(y_train_true_np, y_train_pred_np)
train_balanced_accuracy = balanced_accuracy_score(y_train_true_np, y_train_pred_np)
train_f1 = f1_score(y_train_true_np, y_train_pred_np, average='weighted')

# ---------------------------
# Calcolo delle metriche sul test set
# ---------------------------
# Valuta il modello sul test set (se non era già stato fatto)
y_test_true, y_test_pred, _ = test_model(best_model, test_loader, device)

# Converte i tensori in array numpy
y_test_true_np = y_test_true.cpu().numpy()
y_test_pred_np = y_test_pred.cpu().numpy()

# Calcola le metriche sul test set
test_accuracy = accuracy_score(y_test_true_np, y_test_pred_np)
test_balanced_accuracy = balanced_accuracy_score(y_test_true_np, y_test_pred_np)
test_f1 = f1_score(y_test_true_np, y_test_pred_np, average='weighted')

# ---------------------------
# Calcolo dei gap tra training e test
# ---------------------------
accuracy_gap = train_accuracy - test_accuracy
balanced_accuracy_gap = train_balanced_accuracy - test_balanced_accuracy
f1_gap = train_f1 - test_f1

# Stampa a schermo le metriche e i gap
print(f"Training Accuracy: {train_accuracy}, Test Accuracy: {test_accuracy}, Gap: {accuracy_gap}")
print(f"Training Balanced Accuracy: {train_balanced_accuracy}, Test Balanced Accuracy: {test_balanced_accuracy}, Gap: {balanced_accuracy_gap}")
print(f"Training F1-score: {train_f1}, Test F1-score: {test_f1}, Gap: {f1_gap}")
print(f"Confusion Matrix: \n {confusion_matrix(y_test_true_np, y_test_pred_np)}")

# ---------------------------
# Salvataggio del miglior modello e delle configurazioni
# ---------------------------
# Salva lo stato del modello addestrato
torch.save(best_model.state_dict(), 'model_feedforward.pth')

# Salva la configurazione del modello per poterlo ricostruire in fase di test
model_config = {
    'input_size': train_dataset.num_features,
    'num_classes': train_dataset.num_classes,
    'hidden_size': best_params['hidden_size'],
    'depth': best_params['depth'],
    'batch_norm': best_params['batch_norm'],
    'drop': best_params['drop']
}

# Salva la configurazione del modello su file
with open('model_config.save', 'wb') as f:
    pickle.dump(model_config, f)

# Salva i migliori iperparametri trovati durante la grid search
with open('best_params.save', 'wb') as f:
    pickle.dump(best_params, f)

# Salva il LabelEncoder usato per il target, per la decodifica successiva
with open('label_encoder.save', 'wb') as f:
    pickle.dump(le, f)
    
# Salva il preprocessing pipeline usato durante il training
with open('preprocessing_pipeline.save', 'wb') as f:
    pickle.dump(preprocessing_pipeline, f)
