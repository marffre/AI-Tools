import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense

df = pd.read_excel('testi.xlsx')

#creiamo la lista delle frasi
frasi = df['Testo'].to_list()

#creiamo il tokenizzatore
tokenizer = Tokenizer()
tokenizer.fit_on_texts(frasi)
total_words = len(tokenizer.word_index)+1
print(total_words)

#per la creazione dei dati di addestramento facciamo delle iterazioni sulle frasi e sulle parole

input_sequences = [] #lista vuota
for frase in frasi:
    token_list = tokenizer.texts_to_sequences([frase])[0]
    for i in range(1,len(token_list)):
        #la seguente istruzione crea  per ogni frase una lista di frasi
        #con numero di parole via via crescenti, per esempio
        #la, la musica, la musica è, la musica è rilassante
        sequenze_frase = token_list[:i+1]
        input_sequences.append(sequenze_frase)
#pareggiamo le sequenze
lung_seq = max([len(x) for x in input_sequences])
input_sequences = pad_sequences(input_sequences, maxlen = lung_seq, padding = 'pre') #padding è per non troncare, pre o post
#separiamo features dalle labels prendendo come labels tutta la frase tranne l'ultima parola
#come labels l'ultima parola
X = input_sequences[:, :-1]#features
y = input_sequences[:,-1]#labels

#a causa della differente dimensione di X ed y devo adatttare y
y =tf.keras.utils.to_categorical(y, num_classes = total_words)

#realizziamo la rete neurale
#creiamo il modello di apprendimento
model = Sequential()
model.add(Embedding(total_words, output_dim= 64, input_length=lung_seq))
model.add(LSTM(128))
model.add(Dense(total_words, activation = 'softmax')) #se interno relu, se esterno sigmoid cipuos

#compiliamo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics = ['accuracy'])
#ADDESTRIAMO
model.fit(X, y, epochs=100)

#scriviamo adesso la funzione che genera testo
def genera_testo(domanda, model, tokenizer, lenght, lung_seq):
    testo_generato = domanda 
    for x in range(lenght):
        token_list = tokenizer.texts_to_sequences([testo_generato])[0]
        #pareggio
        token_list = pad_sequences([token_list], maxlen=lung_seq-1, padding ='pre')
        prob = model.predict(token_list) #lista delle probabilità di tutte le parole
        #calcolo in che posizione c'è la proabilità più alta
        indice = np.argmax(prob[0])
        #vado a vedere quale parola è
        parola = tokenizer.index_word[indice]
        testo_generato += ' ' + parola
    return testo_generato

domanda = input('Scrivi la tua domanda: ')
risposta = genera_testo(domanda, model, tokenizer, 15, lung_seq)
print(risposta)