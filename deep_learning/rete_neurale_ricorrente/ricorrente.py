# # le Reti Neurali Ricorrenti (RNN) sono modelli pensati per gestire dati in sequenza ricordando il passato.

# # Le RNN (Recurrent Neural Networks) sono un tipo di rete neurale usata quando l’ordine dei dati conta, come testi, audio o serie temporali.
# A differenza delle reti “classiche”, una RNN:
# legge un elemento alla volta (es. una parola)
# si porta dietro una memoria di ciò che ha visto prima
# usa questa memoria per capire meglio l’elemento successivo

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense

#creiamo dati linguistici ricorrenti
frasi_base = ['ciao come stai?', 'buongiorno come va?', 'salve come stai?']
#generiamo molte di queste frasi con una sequenza random
numsamples = 200 #volte nelle quali serve ripetere
frasi = [np.random.choice(frasi_base) for _ in range(numsamples)] 
#la frase target è sempre la stessa (comportamento ricorrente)
target = ['come stai?' for _ in range(numsamples)]
tokenizer = Tokenizer()
tokenizer.fit_on_texts(frasi + target)
#prendiamo i tokens
X_seq = tokenizer.texts_to_sequences(frasi)
y_seq = tokenizer.texts_to_sequences(target)
#prendiamo la sequenza piu lunga degli input
max_len = max(len(seq) for seq in X_seq)
#pareggiamo a questo valore le sequenze di input 
X = pad_sequences(X_seq, maxlen = max_len, padding = 'post')
#per i target mi potrebbe bastare una lunghezza breve
y = pad_sequences(y_seq, maxlen=3, padding = 'post')
model = Sequential()
model.add(Embedding(input_dim= len(tokenizer.word_index)+1, output_dim=16, input_length = max_len))
model.add(LSTM(64))
model.add(Dense(len(tokenizer.word_index)+1, activation = 'softmax'))

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
y = np.array([seq[-1] for seq in y_seq])

model.fit(X,y,epochs=50)
#frase esempio
frase_test='ciao come'
#tokenizziamo e pareggiamo
seq_test = tokenizer.texts_to_sequences(frase_test)
seq_test = pad_sequences(seq_test, maxlen = max_len, padding='post')
#previsione
pred = model.predict(seq_test)
token_pred = np.argmax(pred)
parola_predetta = tokenizer.index_word[token_pred]
print('parola prevista: ', parola_predetta)