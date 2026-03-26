import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet #ne importiamo molte ed usiamo tutti per capire quale ci dia l'errore quadratico più basso
from sklearn.metrics import mean_squared_error #sempre questo per le prev numeriche
import matplotlib.pyplot as plt

# 1 importiamo i dati

df = pd.read_excel('temperature.xlsx')

#mi serve convertire i mesi in numeri, si può fare in vari modi quindi aggiungo una colonna
df['NumeroMese'] = range(len(df)) #uno dei modi x fattorizzare
print(df)

#prendo le features
X = df[['NumeroMese']]
#come label scegliamo la città
y = df['Milano'].values

#facciamo dividere i dati tra training e test (validazione)
#il train resisituisce 4 vcalori

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=0) #random_state mettere 0 oppure 42
# max 0.3 perchè più ne togli piu ne lasci per il rrain
# se non gli diamo un seme noi ne prende uno di sistema, random, non benissimo.

#creiamo modello di previsione numerica
#model = LinearRegression()
model = Ridge()
#model = Lasso()
#model = ElasticNet()

#lo addestriamo
model.fit(X_train,y_train)

#chiediamo previsione
previsione = model.predict(X_test)

#calcoliamo l'errore (ricorda che deve essere quuadratico )
errore = mean_squared_error(y_test, previsione)
print("Errore: ", errore)

#visualizziamo la prova su un grafico
#punti reali e punti previsti
plt.scatter(X_test, y_test, color= "green", label="Valori reali")
plt.scatter(X_test, previsione, color = "red", label= "Valori previsti")
plt.xlabel("Mese")
plt.ylabel("Temperatura")
plt.legend()
plt.show()