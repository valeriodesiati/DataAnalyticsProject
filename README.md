# Data Analytics Project: Tabular Classification Pipeline

Questo progetto implementa una pipeline completa per l'analisi dei dati e la classificazione multiclasse su dati tabulari. La repository include una vasta gamma di algoritmi, dai classici modelli di Machine Learning a modelli avanzati di Deep Learning basati su architetture Transformer progettate specificamente per dati strutturati.

---

## 🗂 Struttura della Repository

Il progetto è modulare ed è suddiviso principalmente in due macro-aree: **training** e **testing**.

### `training_module/`
Contiene sottocartelle isolate per l'addestramento e l'ottimizzazione degli iperparametri (tramite **Grid Search**) di ciascun algoritmo. Ogni script genera i pesi del modello, le pipeline di preprocessing salvate in `.save`/`.pkl`, e i grafici delle performance (learning curves/loss curves).

* **`knn/`**: K-Nearest Neighbors.
* **`rf/`**: Random Forest Classifier.
* **`svm/`**: Support Vector Machine (Kernel RBF).
* **`ff/`**: Feed Forward Neural Network personalizzata (`FeedForwardPlus`) scritta in PyTorch.
* **`tf/`**: TabTransformer, architettura basata su self-attention per dati tabulari.
* **`tb/`**: TabNet, implementato tramite la libreria `pytorch_tabnet`.

### `test_module/`
Contiene il codice per l'inferenza finale e la valutazione.

* **`test.py`**: Script centralizzato che carica i modelli pre-addestrati, ricostruisce l'esatta pipeline di preprocessing associata a ciascuno di essi e calcola le metriche finali (**Accuracy**, **Balanced Accuracy** e **F1-Score**).
* **`requirements.txt`**: Elenco delle dipendenze necessarie per riprodurre l'ambiente di esecuzione.

---

## ⚙️ Pipeline di Preprocessing

Per garantire rigore analitico, ciascun modulo implementa una robusta catena di preprocessing personalizzata. Le fasi principali includono:

1.  **Gestione dei Missing Values:** Rimozione delle feature con oltre il 99% di valori nulli e imputazione basata sulla moda per i restanti.
2.  **Gestione degli Outlier:** Implementazione della classe custom `OutlierHandler` che sostituisce i valori anomali (identificati tramite l'intervallo interquartile, **IQR**) con la mediana della distribuzione.
3.  **Feature Selection:**
    * Rimozione delle feature a varianza quasi nulla tramite `VarianceThreshold`.
    * Rimozione della multicollinearità severa (> 0.8) tramite il custom transformer `HighCorrelationRemover`.
4.  **Encoding Categorico:** Applicazione combinata di `TargetEncoder` o `BinaryEncoder` a seconda dell'algoritmo scelto.
5.  **Bilanciamento delle Classi:** Over-sampling applicato **esclusivamente sul training set** utilizzando `SMOTE` per prevenire distorsioni verso la classe di maggioranza.
6.  **Scaling:** Normalizzazione con `StandardScaler` o `MinMaxScaler` in base alla sensibilità metrica dell'algoritmo.

---

## 🚀 Setup e Installazione

### Requisiti
* Python 3.10 o superiore.
* Ambiente virtuale (venv o Conda) raccomandato.
* GPU compatibile con CUDA (consigliata per i modelli PyTorch: FF, TF, TB).

### Procedura
1.  **Clona la repository:**
    ```bash
    git clone https://github.com/valeriodesiati/DataAnalyticsProject
    cd DataAnalyticsProject
    ```
2.  **Installa le dipendenze:**
    ```bash
    pip install -r test_module/requirements.txt
    ```

---

## 🧠 Utilizzo

### Fase 1: Addestramento
I dataset di training (es. `train_dataset.csv`) devono essere posizionati all'interno della directory del modello specifico prima dell'esecuzione.

Esempio per addestrare la **Random Forest**:
```bash
cd training_module/rf
python rf.py
```
Questo script eseguirà la Grid Search, addestrerà il modello finale e serializzerà localmente (`best_rf.save`, `preprocessing_pipeline_rf.save`, ecc.) tutti gli artefatti necessari per il test.

### Fase 2: Inferenza
Il modulo di test richiede un dataset "unseen" (`test_dataset.csv`) e si aspetta di trovare gli artefatti salvati dalla fase di training nelle rispettive cartelle.

```bash
cd test_module
python test.py
```
Lo script stamperà a video le metriche aggregate di tutti i modelli caricati correttamente.
