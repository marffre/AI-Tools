import pandas as pd

#inventiamo dei dati con un dizionario 
data  = {"Categoria": ["A", "B", "A", "C", "B", "C","A", "A"],
         "Target": [1,5,2,10,7,13,4,1]}
df = pd.DataFrame(data)
print(df)

#calcoliamo la media del target di ciascuna categoria
media_target = df.groupby("Categoria")["Target"].mean()

#applichiamo la codifica al dataset 
#aggiungendo una colonna 
df["Codifica delle categorie"] = df['Categoria'].map(media_target)
print('\n')
print('Data set con codifica delle categorie')
print(df)
