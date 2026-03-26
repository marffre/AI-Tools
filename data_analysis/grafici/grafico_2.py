import matplotlib.pyplot as plt

#vogliamo fare un istogramma che ci mostra le frequenze di una serie di valori
#quante volte si ripete un valore
#creiamo una lista di valori
dati = [3,4,8,2,4,6,9,11,4,7,4,11, 4]
plt.hist(dati, bins = 2*len(dati)) #paramentro bins che si chiama intervallo di osservazione, è un parametro che si chiama bins che deve essere maggiore del numero di elementi
plt.xlabel("Valore")
plt.ylabel("Frequenza")
plt.title("Frequenza dei valori")
plt.show()
