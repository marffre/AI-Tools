import numpy as np
import scipy.sparse as sp

# Le Matrici sono liste di liste. 

#[] array : vettore monodimensionale, vuole le tonde perchè np.array è metodo
#nelle matrici le liste inerne devono avere tutte le stesse dimensioni

# MATRICE NORMALE
matrice1 = np.array([[4, 2, 6],[9,2,6]])
print(matrice1)
#possiamo dire che il numero di liste costituisce il numero di righe, 
#mentre il numero di elementi di ciascuna lista costituisce il numero di colonne 

# MATRICE QUADRATA
#stesse righe stesse colonne
matriceQuad = np.array([[5,2,7],[2,2,1],[8,9,9]])
print("\n")
print(matriceQuad)

# MATRICE DI ZERI (tutti gli elementi sono nulli) 
matriceZeri = np.zeros((4,3)) # 4 righe e 3 colonne
print("\n")
print(matriceZeri)

# MATRICE IDENTITÀ  
# è una matrice quadrata 
# che ha tutti 1 sulla diagonale e tutti 0 nelle altre posizioni
matrideIdent = np.identity(5)
print("\n")
print(matrideIdent)

# MATRICE TRASPOSTA 
# rispetto ad una matrice data è una nuova matrice in cui sono state scambiate righe e colonne
matriceOrig = np.array([[4,7,9],[3,2,1],])
print("\n")
print(matriceOrig)
matriceTrasposta = matriceOrig.T #senza parentesi
print("\n")
print(matriceTrasposta)


#torniamo alle Liste, dette anche Array o Vettori
vet1 = np.array([5,7,2])
vet2 = np.array([1,2,4])

#interno
#il prodotto scalare detto anche INTERNO di 2 vettori
print("\n")
print(vet1)
print("\n")
print(vet2)
print("\n")
print("Prodotto scalare (interno) dei due precedenti vettori: ")
print(np.inner(vet1,vet2))

#esterno
#prodotto Vettoriale detto anche ESTERNO di 2 vettori
print("\n")
print("Prodotto vettorialre (esterno)")
print(np.cross(vet2,vet1)) #vettore

#prodotto di una matrice per un vettore (ma anche matrice x matrice)
matrice = np.array([[1,3,2],[4,1,2],[2,2,1]])
vet1 = np.array([5,7,2]) 
print("\n")
print(matrice)
print("\n")
print(vet1)
print("\n")
print("Prodotto fra matrice e vettore:")
print(np.dot(matrice,vet1)) #vettore


#MATRICE INVERSA 
# la matrice inversa di una matrice data è quella matrice 
# che moltiplicata per quella data ci restituisce la Matrice identità

print("\n")
print(matrice)
print("\n")
matriceInv = np.linalg.inv(matrice) #linalg è una sottolibreria di numpy
print(matriceInv)
#facciamo la verifica per controllare se il loro prodotto sia effettivamente la matrice identità
print("\n")
print(np.dot(matriceInv, matrice))


#AUTOVALORI e AUTOVETTORI di una matricequadrata
print("\n")
print(matrice)
autovalori, autovettori = np.linalg.eig(matrice) #restituisce 2 dati, se me ne interessa uno solo posso mettere "_"
print("\n")
print("Autovalori della matrice data: ", autovalori) #ci interesseranno i suoi numeri
print("\n")
print("Autovettori della matrice data: ", autovettori) #ci interesseranno le sue colonne


numeroComplesso = 6 + 5j #parte reale 6, parte immaginaria 5j
print(type(numeroComplesso))

# vediamo adesso 
# DECOMPOSIZIONE SDD (singular value decomposition)

print("\n")
print(matrice) 
print("\n")
U, S, VT  = np.linalg.svd(matrice) # u = matrice unitaria sinistra # S = matrice DIAGONALE (vettori/array/lista), VT = MATRICE UNITARIA DESTRA
print(U)
print("\n")
print(S)
print("\n")
print(VT)

#vediamo ora il RANGO DI UNA MATRICE
#cioè il numero di colonne linearmente indipendenti #in questo caso solo la prima, le altre possono essere calcolate
m = np.array([[1,2,3],[2,4,6],[3,6,9]])
print("\n")
print(m)
print("\n")
print("Rango della precedente matrice: ", np.linalg.matrix_rank(m))


#DETERMINANTE di una matrice quadrata (è un numero)
print("\n")
print(m)
print("\n")
print("Determinante della precedente matrice (quadrata)",np.linalg.det(m))


#raramente le matrici sono rappresentate in forma non tabellare
#detta forma sparsa 
print("\n")
righe = [0,1,2,3]
colonne = [1,3,2,0]
dati = [2,4,1,3]
print(righe)
print("\n")
print(colonne)
print("\n")
print(dati)
print("Matrice sparsa in formato coo:")
print(sp.coo_matrix((dati,(righe, colonne))))
print("\n")
print("Matrice sparsa in formato CSC : ")
coo = sp.coo_matrix((dati,(righe, colonne)))
csc = coo.tocsc()
print(csc)