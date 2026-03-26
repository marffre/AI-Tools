import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense
import pickle #utility per salvare il tokenizzatore
#datetime
import datetime

#facciamo creare dei logs per ogni addestramento
#nel loro nome c'è data e ora
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


df = pd.read_csv('recensioni_italiane_100k.csv', sep='|')
print(df)
#separiamo features e labels
testi = df.iloc[:,0] #prima colonna
labels = df.iloc[:,1] #seconda colonna

#ogni parola va tokenizzata (trasformata in una sequenza di numeri)
tokenizer = Tokenizer(num_words = 20000, oov_token='<OOV>')
#addestriamo il tokenizzatore con i testi
tokenizer.fit_on_texts(testi)
#estraiamo le seq o token
sequenze = tokenizer.texts_to_sequences(testi)
#pareggiamo le squenze per es al valore massimo
lungh_sequenze = 10 #tra 5 e 10, per la gen.img inv max([len(x) for x in sequenze])
par_sequenze = pad_sequences(sequenze, maxlen = lungh_sequenze, padding = 'post', truncating = 'post')
#creiamo il modello di apprendimento
model = Sequential()
model.add(Embedding(input_dim=20000, output_dim= 64, input_length=lungh_sequenze))
model.add(LSTM(128))
model.add(Dense(1, activation = 'sigmoid')) #se interno relu, se esterno sigmoid cipuos
#compiliamo il modello
model.compile(optimizer='adam', loss='binary_crossentropy', metrics = ['accuracy'])


#------------------
#TENSORBOARD, callback ti fa vedere se l'addestram va bene o male
#------------------
#attiviamo tensorboard
tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)


#ADDESTRIAMO, inserendo anche tensorboard
model.fit(par_sequenze, labels, epochs=3, callbacks=[tensorboard_callback])

#mettiamo il modello alla prova
nuove_recensioni = [
    'Ho acquistato un ottimo prodotto',
    'Pessimo',
    'Non so come funzioni',
    'Wow, pazzesco',
    'Si è rotto subito'
]
#prendiamo le sequenze, 
nuove_seq = tokenizer.texts_to_sequences(nuove_recensioni)
#le pareggiamo, come abbiamo pareggiato le altre
nuove_par_seq = pad_sequences(nuove_seq, maxlen = lungh_sequenze, padding = 'post')
#previsioni
previsioni = (model.predict(nuove_par_seq)> 0.5 ).astype('int32')
print(previsioni)


#salviamo il modello: 
model.save('modello_sentiment_analysis.h5')

with open('tokenizer.pickle', 'wb') as f: #with = fintanto che
    pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)
    
