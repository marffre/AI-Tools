#applichiamo la tenica di algebra lineare basata
#su autovalori ed autovettori
import numpy as np
import matplotlib.pyplot as plt

#generiamo uno sciame di punti lungo una retta

#siccome utilizzeremo una funzione random generiamo un seme 
np.random.seed(0)

#quanti punti voglio generare
n_punti = 100

#facciamo generare le x per esempio con questo metodo che genera n_punti, equidistanti,
#nell'intervallo 0-10
x = np.linspace(0, 10, n_punti)

#equazione di una retta per determinare le y
#per esempio
y = 2 * x + 1 #2 = pendenza, coefficiente di angolazione ; 1 = termine noto ,  o ordinata all'origine# 

#aggiungere un rumore random (cioè sciame)
y = 2 * x + 1 + np.random.normal(0, 1, n_punti) #qualcosa di Gauss

#creiamo una lista di liste
#siccome intendiamo usare autovalori ed autovettori 
# (che si riferiscono a matrici) trasformiamo i dati in matrice

dati = np.vstack((x,y)).T #scambiamo righe e colonne con T 

#calcoliamo la matrice di Covaranza
cov_matrix = np.cov(dati, rowvar=False) # non so perchè, ma li vule per riga e non per colonna, quindi se di default è true metiamo false

#prendiamo di questa matrice autovalori ed autovettori
autovalori, autovettori = np.linalg.eig(cov_matrix)


#andiamo a vedere l'indice dell'elemento più grande in autovalori
indice_autovalore_massimo = np.argmax(autovalori)
#estraiamo la colonna di autovettori corrispondente a quell'indice
autovettore_massimo = autovettori[:, indice_autovalore_massimo] #tutte le righe si dice con :
#proiettiamo i dati su quella colonna con una moltiplicazione, cioè moltiplichiamo i dati per quella colonna 
dati_ridimensionati = dati.dot(autovettore_massimo)

#vediamo su un grafico dati integrali e dati ridotti
#per mezzo di due sottografici
plt.figure(figsize=(12,6))
#primo grafico in alto a sinistra
plt.subplot(121) #uso 121 per posizionarlo a sinistra
#punti reali completi
plt.scatter(dati[:,0], dati[:,1], label = "Dati originali") #nella prima colonna scatter vuole le x e nella seconda le y
plt.xlabel("ASSE X")
plt.ylabel('ASSE Y')
plt.title('Dati Completi Originali')
plt.legend()

# secondo grafico a dx del primo
plt.subplot(122) 
#siccome lo scatter si aspetta due parametri, ma ora ne abbiam solo una, fittiziamente inseriamo la seconda dimensione con lo zeroslike
plt.scatter(dati_ridimensionati, np.zeros_like(dati_ridimensionati), label= "Dati Ridimensionati", marker="|") 
plt.xlabel("ASSE X")
plt.title('Dati Ridimensionati')
plt.legend()
plt.tight_layout()
plt.show()