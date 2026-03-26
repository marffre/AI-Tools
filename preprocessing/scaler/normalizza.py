#a volte per proseguire in attività di machin learning è necessario o consigliato 
# scalare i valori (detto anche normalizzare)

#Lo scaling trasforma tutte le colonne numeriche in valori 
# su una scala comparabile, ad esempio da 0 a 1 o con media 0 e deviazione 1.

import pandas as pd

from sklearn.preprocessing import StandardScaler

data = pd.read_excel('fagioli.xlsx')

#per prima cosa fattorizziamo la classificazione di testo
data['ClassNum'], x = pd.factorize(data['Class'])
print(data)
#elimino la colonna nn numerica
data = data.drop(columns = ['Class'])
print(data)

#creo un modello di scaler
scaler = StandardScaler()

#addestriamo ed otteniamo i dati scalati
data_scalati = scaler.fit_transform(data)
print("Dati scalati (normalizzati): \n", data_scalati) 
#print(data_scalati) 

