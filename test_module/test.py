import torch
import pickle
import random
import warnings
import numpy as np
import pandas as pd
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

def fix_random_seed(seed_value: int) -> None:
    """
    Fissa il seed per numpy, random e torch per garantire la riproducibilità.
    """
    np.random.seed(seed_value)
    random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value) 

    torch.backends.cudnn.benchmark = False

SEED = 42 
fix_random_seed(SEED)

warnings.filterwarnings("ignore")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

        # Definizione dei blocchi nascosti, con differenti configurazioni
        block = [nn.Linear(hidden_size, hidden_size), nn.ReLU()]
        block_batch_norm = [nn.Linear(hidden_size, hidden_size), nn.BatchNorm1d(hidden_size), nn.ReLU()]
        block_dropout = [nn.Linear(hidden_size, hidden_size), nn.ReLU(), nn.Dropout(drop)]

        # Aggiunge 'depth' blocchi nascosti in base ai parametri
        for i in range(depth):
            if not batch_norm and drop == 0:
                model += block
            elif batch_norm and drop == 0:
                model += block_batch_norm
            elif drop > 0 and not batch_norm:
                model += block_dropout
        
        # Incapsula i layer in un modulo sequenziale
        self.model = nn.Sequential(*model)
        # Layer finale che mappa da hidden_size al numero di classi
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Passaggio in avanti: calcola le attivazioni e poi la predizione finale
        h = self.model(x)
        out = self.output(h)
        return out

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

MY_UNIQUE_ID = ""
def getName():
    return MY_UNIQUE_ID

def preprocess(df, clfName):
    
    if clfName == 'tb':
        return None
    
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
    
    missing_percentage = df.isnull().mean() * 100
    features_to_drop = missing_percentage[missing_percentage >= 99].index
    df = df.drop(columns=features_to_drop, errors='ignore')

    for col in df.columns[df.isnull().any()]:
        df[col] = df[col].fillna(df[col].mode()[0])
    
    X = df.drop(columns=['type'])
    original_target = df['type'] 

    if clfName == 'tf':
        with open('tf.pkl', 'rb') as f:
            artifacts = pickle.load(f)
        preprocessing_pipeline = artifacts['preprocessing_pipeline']
        label_encoder = artifacts['label_encoder']
        scaler = artifacts['scaler']
        
        y = label_encoder.transform(original_target)
        X_transformed = preprocessing_pipeline.transform(X)
        X_transformed = scaler.transform(X_transformed)

    else: # Logica esistente per altri classificatori
        with open(f"preprocessing_pipeline_{clfName}.save", 'rb') as f:
            preprocessing_pipeline = pickle.load(f)
        
        with open(f"label_encoder_{clfName}.save", 'rb') as f:
            label_encoder = pickle.load(f)

        y = label_encoder.transform(original_target)
        X_transformed = preprocessing_pipeline.transform(X)
        
        if clfName in ["knn", "svm", "ff"]:
            with open(f"scaler_{clfName}.save", 'rb') as f:
                scaler = pickle.load(f)
            X_transformed = scaler.transform(X_transformed)

    if not isinstance(X_transformed, pd.DataFrame):
        try:
            # Tenta di ottenere i nomi delle feature in modo più robusto
            if hasattr(preprocessing_pipeline, 'get_feature_names_out'): # Per pipeline sklearn
                 feature_names = preprocessing_pipeline.get_feature_names_out()
            elif hasattr(preprocessing_pipeline, 'steps') and hasattr(preprocessing_pipeline.steps[-1][-1], 'get_feature_names_out'): # Per pipeline ImbPipeline o Sklearn
                 feature_names = preprocessing_pipeline.steps[-1][-1].get_feature_names_out()
            elif clfName in ['tf'] and hasattr(scaler, 'get_feature_names_out'): # Per scaler se applicabile
                 feature_names = scaler.get_feature_names_out()
            elif hasattr(X_transformed, 'columns'): # Se è già un DataFrame per qualche motivo
                feature_names = X_transformed.columns
            else: 
                 feature_names = [f'feature_{i}' for i in range(X_transformed.shape[1])]
            X_transformed = pd.DataFrame(X_transformed, columns=feature_names)
        except Exception: 
            # Fallback generico se i metodi sopra falliscono
            X_transformed = pd.DataFrame(X_transformed, columns=[f'feature_{i}' for i in range(X_transformed.shape[1])])


    X_transformed['type'] = y
    
    return X_transformed

def load(clfName):
    if clfName in ["rf", "knn", "svm"]:
        model_files = {
            'rf': 'best_rf.save',
            'knn': 'best_knn.save',
            'svm': 'best_svm.save'
        }
        if clfName not in model_files:
            return None
        model_path = model_files[clfName]
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            return model
        except FileNotFoundError:
            print(f"File {model_path} non trovato per {clfName}")
            return None
    
    elif clfName == "ff":
        try:
            with open('model_config_ff.save', 'rb') as f:
                config = pickle.load(f)

            model = FeedForwardPlus(
                input_size   = config['input_size'],
                num_classes  = config['num_classes'],
                hidden_size  = config['hidden_size'],
                depth        = config['depth'],
                batch_norm   = config['batch_norm'],
                drop         = config['drop']
            ).to(device)
            model.load_state_dict(torch.load('model_feedforward_ff.pth', map_location=device))
            model.eval()
            return model
        except FileNotFoundError:
            print(f"File di configurazione o pesi non trovati per ff")
            return None

    elif clfName == "tf":
        try:
            with open('tf.pkl', 'rb') as f:
                artifacts = pickle.load(f)
            
            model_init_args = artifacts['model_init_args'] 
            best_hyperparams_values = artifacts['best_hyperparameters']
            
            final_model_args = {
                'num_features': model_init_args['num_features'],
                'num_classes': model_init_args['num_classes'],
                'dim_embedding': best_hyperparams_values[0],
                'num_heads': best_hyperparams_values[1],    
                'num_layers': best_hyperparams_values[2]
            }
            
            model = TabTransformer(**final_model_args).to(device)
            model.load_state_dict(torch.load('tf_state_dict.pth', map_location=device))
            model.eval()
            return model
        except FileNotFoundError:
            print(f"File tf.pkl o tf_state_dict.pth non trovati.")
            return None
        except Exception as e:
            print(f"Errore durante il caricamento del modello tf: {e}")
            return None
    
    elif clfName == "tb":
        return None  
    
    return None 

def predict(df, clf):    
    if clf is None:
        return {'acc': 0, 'bacc': 0, 'F1-score': 0}

    y_true_series = df['type']
    X_df = df.drop(columns=['type'])
    
    # Converti y_true in numpy array per coerenza con le predizioni
    y_true = y_true_series.to_numpy(dtype=np.int64) 
        
    if clf.__class__.__name__ == 'FeedForwardPlus':
        # Converti X_df in numpy array prima di creare il TensorDataset
        X_np = X_df.to_numpy(dtype=np.float32)
        test_ds = torch.utils.data.TensorDataset(torch.FloatTensor(X_np),
                                                  torch.LongTensor(y_true)) 
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

        all_preds = []
        clf.eval() 
        with torch.no_grad():
            for xb, _ in test_loader:
                xb = xb.to(device)
                logits = clf(xb)
                preds = logits.argmax(dim=1)
                all_preds.append(preds.cpu().numpy())
        y_pred = np.concatenate(all_preds)

    elif clf.__class__.__name__ == 'TabTransformer':
        X_np = X_df.to_numpy(dtype=np.float32)
        data_tensor = torch.tensor(X_np, dtype=torch.float32)
        data_loader = DataLoader(data_tensor, batch_size=256, shuffle=False)

        all_preds = []
        clf.eval() 
        with torch.no_grad():
            for batch_data in data_loader:
                batch_data = batch_data.to(device)
                output = clf(batch_data)
                _, predicted_classes = torch.max(output, 1)
                all_preds.extend(predicted_classes.cpu().numpy())
        y_pred = np.array(all_preds)
        
    else: 
        y_pred = clf.predict(X_df) 

    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')

    return {
        'acc': float(acc),
        'bacc': float(bacc),
        'F1-score': float(f1)
    }

if __name__ == "__main__":
    print(getName())
    
    df = pd.read_csv('test_dataset.csv')
    clf = ['knn', 'rf', 'svm', 'ff', 'tb', 'tf']
    
    for name in clf:
        preprocessed_df = preprocess(df, name)
        clf = load(name)
        results = predict(preprocessed_df, clf)
        print(f"{name}: {results}")