import yfinance as yf
from sklearn.cluster import KMeans #usato per raggruppare dati simili in base alle loro caratteristiche
from sklearn.metrics import silhouette_score #serve per importare una metrica che misura quanto bene i punti di un dataset sono raggruppati nei loro cluste
from sklearn.preprocessing import StandardScaler
import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd

#QUESTO CODICE CI MOSTRERà L'ANDAMENTO DI UN AZIENDA SUL MERCATO


#ci connettiamo al server yfinance per consultare i dati finanziari di un'azienda (cercando prima la sua siglia yfinance)

dati = yf.download('AAPL', start='2024-01-01') # , end =
print(dati.head())
print(dati.tail()) #dati tutti - dati.head solo la testa

#scegliamo una delle fetures presenti 
X = dati['Close']

#normalizziamo i valori
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#creiamo il clustering 
num_cluster = 4
clustering = KMeans(num_cluster, random_state=42)

#aggiungiamo la colonna dei cluster
dati['Cluster'] = clustering.fit_predict(X_scaled)

indice_sil = silhouette_score(X_scaled, clustering.labels_)
print('Indice di Silhouette: ', indice_sil)

#ora rappresentiamo i 3 cluster
#essendo dati giornalieri  che hanno un giorno iniziale e uno finale
#saranno quindi 3 andamenti distinti


#prevedo una lista di tanti colori random quanti sono i cluster

colors = [f'#{np.random.randint(0, 0xFFFFFF):06x}' for x in range(num_cluster)]
plt.figure(figsize=(18, 8))


#rappresento graficamente un cluster

for cluster in range(num_cluster):
    cluster_data = dati[dati['Cluster'] == cluster] #è una scorciatoia per dire cluster x cluster
    cluster_data_adattato = cluster_data.copy()
    cluster_data_adattato.iloc[:,0] = np.linspace(0, len(dati)-1, len(cluster_data))
    plt.scatter(cluster_data_adattato.iloc[:,0], cluster_data_adattato.iloc[:,1], c=colors[cluster])
    
plt.show()