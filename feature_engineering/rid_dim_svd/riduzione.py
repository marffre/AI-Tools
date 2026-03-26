import numpy as np
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer

#può essere tilizzato per ridurre le immagini, compressione ecc

corpo = ["questo è un corso di formazione","Python è un linguaggio ricco di librerie",
         "L'uso delle librerie rende più semplice la scrittura del codice", "Faccio due lezioni a settimana"]
#costruisco un modello per le nostre frasi
#fa un ana'analisi formale (non significati), per es numeri di parole
X = CountVectorizer().fit_transform(corpo)
#ora faccio la decomposizione SVD 
U, S, VT = np.linalg.svd(X.toarray())
#prnedo solo VT ed estraggo le principali due componenti di VT
componenti_principali = VT[:2, :] #dalle prime due 

#per ottenere i dati ridimensionati proietto (moltiplico)per le componenti principali
dati_ridimensionati = X.dot(componenti_principali.T)

#facciamo il grafico
plt.figure(figsize=(10,6))
for i, frase in enumerate(corpo): 
    plt.scatter(dati_ridimensionati[i,0], dati_ridimensionati[i,1])
    plt.text(dati_ridimensionati[i,0], dati_ridimensionati[i,1],
             f"Frase {i+1}: {frase}")
    
plt.xlabel("Numero di parole")
plt.ylabel("Frasi")
plt.tight_layout()
plt.yticks([])
plt.xticks([])
plt.show()
