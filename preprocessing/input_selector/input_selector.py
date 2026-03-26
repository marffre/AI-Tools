import pandas as pd;
from sklearn.feature_selection import SelectKBest 
from sklearn.feature_selection import f_classif

df = pd.read_csv("Life Expectancy Data.csv")
df_heart = pd.read_csv("heart_cleveland_upload.csv")

#vogliamo sapere quali sono le prime 7 features del data set life che determinano la mortalità

#eliminiamo le colonne non numeriche perchè sklearn tratta solo dati numerici
#(occorrerà una libreria per trattare dati non numerici tensor flow)
df = df.drop(columns=["Country", "Status"])

#eliminiamo eventuali valori nulli o righe incomplete
df = df.dropna()

#selezioniamo la colonna di classificazione (labels)
y = df["Schooling"]

#tutte le altre sonole features -> parametri sulla base della quale 
X = df.iloc[:, :-1] #vuol dire tutte le colonne tranne l'ultima

#siccome le features sono tante vorrei sapere per esempio quali sono
# in ordine di imporanza le prime 5 a determinare la classificazione

num_selezioni = 10 

#creiamo il modello che fa la scelta
model = SelectKBest(score_func=f_classif, k = num_selezioni) 

#addestriamo il modello
X_ridotte = model.fit_transform(X,y) #fit_trasform = studia e modifica , fit e basta = studia 

print("\n")
#prendiamo il risultato
print("Sono state scelte le seguenti features: ")
print(X.columns[model.get_support()]) #restituisce il valore dopo l'addestramento


