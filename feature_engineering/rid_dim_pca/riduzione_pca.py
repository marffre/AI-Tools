#vogliamo ridurre le features , ma non scegliendone alcune di quelle esistenti
#come fatto con l'input selector, bensì facendocene creare alcune nuove che sono legate a tutte quelle vecchie

import pandas as pd
from sklearn.preprocessing import StandardScaler #scaler dei dati
from sklearn.decomposition import PCA #riduce la dimensionalità
from sklearn.linear_model import LogisticRegression #questo è un classificatore
from sklearn.model_selection import train_test_split # per testare
from sklearn.metrics import accuracy_score  # per dare una metrica alle classificazioni

#carichiamo i dati
df = pd.read_csv("heart_cleveland_upload.csv")
#separiamo features e label
X = df.iloc[:, :-1] #tutte le colonne, tutte le colonne tranne l'ultima
y = df.iloc[:, -1] # l'ultima colonna oppure anche df.['condition']

#creiamo uno scaler = StandardScaler()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#creiamo il modello per la riduzione PCA
#Principal Component Analysis
pca = PCA(n_components=3)
#features create dopo laddestramento
X_pca = pca.fit_transform(X_scaled)


# PC1 = a * age + p * sex + c * cp + ...
# vediamo questi coefficienti.


#non sono formule, ma coefficienti
"""*/formule = pca.components_ #
formule_df = pd.DataFrame(formule.T, index= X.columns, columns=["PC1","PC2","PC3"])
print(formule_df)/*"""

coefficienti = pca.components_ #
coefficienti_df = pd.DataFrame(coefficienti.T, index= X.columns, columns=["PC1","PC2","PC3"])
print(coefficienti_df)

