import pandas as pd

#creo un dataframe -> il tipo di dato di pandas a partire da un excel

fagioli = pd.read_excel("fagioli.xlsx") 
print(fagioli)

#per visualizzare solo delle colonne
print(fagioli[["Area", "Class"]]) #specificare quali colonne come stringhe

#per visualizzare alcune righe 
print(fagioli.iloc[2])  #iloc = punta ad una posizione precisa della riga (speicficato tra le parentesi indice della riga)
#la mostra come colonna per poterla visualizzare per intero
print(fagioli[:3]) #chiedo un range di righe 



#cominciamo a manipolare, per esempio creiamo una nuova colonna applicando dei criteri su altre colonne.
# per esempio creiamo una colonna colore sulla base della classe

fagioli["Colore"] = fagioli["Class"].apply(lambda x: "Rosso" if x == "SEKER" else "VERDE" if x == "BARBUNYA" else "MARRONE") # 
print(fagioli)
print(fagioli.iloc[2600])

#se vogliamo aggiungere una classificazione numerica (
    # Fermo restando che possiamo creare una nuova colonna con valori numerici (0,1,2) possiamo farlo piu comodamente in poltrona automatica
    
    
fagioli["classNum"] , x = pd.factorize(fagioli["Class"])
print(fagioli)

#vediamo ora come risolvere il problema dei dati mancanti
fagioli_incmp = pd.read_excel("fagioli_incompleto.xlsx")
print(fagioli_incmp)


#PRIMO METODO DI SOLUZIONE : elimino le righe che vhanno anche un solo vuoto
#posso creare fagioli bsoppressionje
fagioli_soppressione = fagioli_incmp.dropna()
print(fagioli_soppressione)


#SECONDO METODO DI SOLUZIONE: rimpiazzo con la media della colonna
fagioli_rimpiazzo = fagioli_incmp.fillna(fagioli_incmp.drop(columns=["Class"]).mean()) #gli dico di ignorare una classe tipo stringa
print(fagioli_rimpiazzo)

#capire se fare media o interpolazione
#interpolazione conserva a differenza del drop

#TERZO METODO RIMPIAZZO CON INTERPOLAZIONI: guardo i valori vicini
fagioli_interpol = fagioli_incmp.interpolate()
print(fagioli_interpol)

#supponiamo di volerlo riportare nel formato originale (o anche altro formato)
#qualcuno di questi dataframe creati, ad esempio quello con il colore e classNum
fagioli.to_excel("fagioli_mod.xlsx", index =  False) #esportare in formato , index = false per non inserire l'indice
