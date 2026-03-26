#vogliamo ealizzare un modello di previsione di classe (classificatore) 
# che preveda se un paziente con certi parametri clinici sia sano o malato

#

# 1. importa i dati
import pandas as pd
# 2. Li scaliamo
from sklearn.preprocessing import StandardScaler
# 3. separiamo la parte di accantonamento e la parte per il test
from sklearn.model_selection import train_test_split #separa dati di training da dati di validazione
# 4. elenco dei classificatori piu usati
from sklearn.ensemble import RandomForestClassifier #è uno dei classificatori, sulla base dell'addestrame riesce a fare modelli di previsione
from sklearn.neighbors import KNeighborsClassifier #i nomi hanno a che fare con 
from sklearn.linear_model import LogisticRegression # i 3 principali
from sklearn.svm import SVC 
# 5. valutare
from sklearn.metrics import accuracy_score #grado di accuratezza 0 sbagliati tutti 1 indovinati tutti

# 1. carichiamo i dati
df = pd.read_csv("heart_cleveland_upload.csv")

#separiamo la features dalle labels
X = df.iloc[:, :-1] #tutte tranne l'ultima
y = df.iloc[:, -1] # l'ultima colonna

# 2. scaliamo i dati (le features)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#separiamo i dati in training e test (validazione)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42) #y non si scala.. sono 0 e 1

# creiamo modello di classificazione 
# model = RandomForestClassifier()
# model = KNeighborsClassifier()
# model = LogisticRegression()
model = SVC(C=0.8, kernel='linear')

#lo addestriamo 
model.fit(X_train, y_train)

#chiediamo la previsione
previsione = model.predict(X_test)

#calcoliamo l'accuratezza
accuratezza = accuracy_score(y_test, previsione)

print("Accuratezza del modello:  " , accuratezza)

#applichiamo il modello ad un nuovo paziente, con questi valori

#nuovo_paziente =[[63,1,3,145,233,1,0,150,0,2.3,0,0,1]] #sano
nuovo_paziente =[[61,1,0,134,234,0,0,145,0,2.6,1,2,0]] #malato

nuovo_paziente_scalato = scaler.transform(nuovo_paziente)
previsione = model.predict(nuovo_paziente_scalato)

print(previsione)
print("Previsione: ", "Malattia cardiaca" if previsione == 1 else "Sano")