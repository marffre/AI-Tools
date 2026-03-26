#vogliamo trovare gli iperparametri


# 1. importa i dati
import pandas as pd
# 2. Li scaliamo
from sklearn.preprocessing import StandardScaler
# 3. separiamo la parte di accantonamento e la parte per il test
from sklearn.model_selection import train_test_split #separa dati di training da dati di validazione
# 4. elenco dei classificatori piu usati
from sklearn.svm import SVC 
# 5. valutare
from sklearn.metrics import accuracy_score #grado di accuratezza 0 sbagliati tutti 1 indovinati tutti


#cerca i migliori parametri
from skopt import BayesSearchCV


# 1. carichiamo i dati
df = pd.read_csv("heart_cleveland_upload.csv")
#separiamo la features dalle labels
X = df.iloc[:, :-1] #tutte tranne l'ultima
y = df.iloc[:, -1] # l'ultima colonna

model = SVC()

#propongo una rosa di parametri e valori

#chiedi a chat gpt
#voglio personalizzare i parametri del classificatore svc. Mi dici come si chiamano e quali sono i loro possibili valori
rosa_parametri = {'C': [0.001, 1], 'kernel': ['linear','poly']}

#creiamo il modello che ci restituisce i valori ottimali
model_migliori_parametri = BayesSearchCV(model, rosa_parametri, n_iter=50, cv=5)
model_migliori_parametri.fit(X,y)
  
#per prendere i valori scelti:
valori_scelti = model_migliori_parametri.best_params_
print("Migliori parametri: " , valori_scelti)