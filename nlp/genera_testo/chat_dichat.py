import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential 
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Dense

# ============================================
# 1) SCARICO UN GROSSO DATASET DI TESTI ITALIANI (NEWS COMMENTARY)
# ============================================

URL_DATASET = "https://opus.nlpl.eu/download.php?f=News-Commentary/v16/moses/en-it.txt.zip"
ZIP_FILENAME = "news-commentary-en-it.zip"
IT_FILENAME = "News-Commentary.en-it.it"  # file di testo italiano dentro lo zip

def scarica_e_prepara_dataset():
    # se il file .it esiste già, non rifaccio tutto
    if os.path.exists(IT_FILENAME):
        print("Dataset italiano già presente in locale:", IT_FILENAME)
        return

    # se non ho ancora lo zip, lo scarico
    if not os.path.exists(ZIP_FILENAME):
        print("Scarico il dataset News Commentary EN-IT (potrebbe volerci un po')...")
        urllib.request.urlretrieve(URL_DATASET, ZIP_FILENAME)
        print("Download completato:", ZIP_FILENAME)
    else:
        print("File zip già presente:", ZIP_FILENAME)

    # estraggo lo zip
    print("Estraggo lo zip...")
    with zipfile.ZipFile(ZIP_FILENAME, "r") as zip_ref:
        zip_ref.extractall(".")
    print("Estrazione completata.")

# scarico / estraggo se necessario
scarica_e_prepara_dataset()

# carico le frasi italiane dal file estratto
frasi_grandi = []
if os.path.exists(IT_FILENAME):
    print("Carico frasi dal dataset italiano:", IT_FILENAME)
    with open(IT_FILENAME, "r", encoding="utf-8") as f:
        for riga in f:
            riga = riga.strip()
            if riga:
                frasi_grandi.append(riga)
else:
    print("ATTENZIONE: non trovo il file", IT_FILENAME, "- procedo solo con testi.xlsx")

print("Frasi caricate dal dataset grande:", len(frasi_grandi))

# ============================================
# 2) CARICO ANCHE I TUOI TESTI DA EXCEL
# ============================================

df = pd.read_excel('testi.xlsx')
frasi_excel = df['Testo'].dropna().astype(str).tolist()
print("Frasi lette da testi.xlsx:", len(frasi_excel))

# ============================================
# 3) UNISCO TUTTE LE FRASI (EXCEL + DATASET GRANDE)
# ============================================

frasi = frasi_excel + frasi_grandi
print("Totale frasi per l'addestramento:", len(frasi))

# Se per caso non c'è nulla, esco
if len(frasi) == 0:
    raise ValueError("Nessuna frase trovata (né da Excel né dal dataset scaricato).")

# ============================================
# 4) TOKENIZZAZIONE E CREAZIONE DELLE SEQUENZE
# ============================================

tokenizer = Tokenizer()
tokenizer.fit_on_texts(frasi)
total_words = len(tokenizer.word_index) + 1
print("Numero totale di parole nel vocabolario:", total_words)

input_sequences = []
for frase in frasi:
    token_list = tokenizer.texts_to_sequences([frase])[0]
    for i in range(1, len(token_list)):
        sequenza_frase = token_list[:i+1]
        input_sequences.append(sequenza_frase)

print("Numero di sequenze generate:", len(input_sequences))

lung_seq = max(len(x) for x in input_sequences)
input_sequences = pad_sequences(input_sequences, maxlen=lung_seq, padding='pre')

X = input_sequences[:, :-1]   # features
y = input_sequences[:, -1]    # labels

y = tf.keras.utils.to_categorical(y, num_classes=total_words)
print("Shape X:", X.shape)
print("Shape y:", y.shape)

# ============================================
# 5) MODELLO LSTM PER GENERAZIONE TESTO
# ============================================

model = Sequential()
model.add(Embedding(total_words, output_dim=64, input_length=lung_seq))
model.add(LSTM(128))
model.add(Dense(total_words, activation='softmax'))

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# NB: se è troppo lento, abbassa epochs (es. 10–20)
model.fit(X, y, epochs=100)

# ============================================
# 6) FUNZIONE DI GENERAZIONE TESTO
# ============================================

def genera_testo(domanda, model, tokenizer, length, lung_seq):
    testo_generato = domanda
    for _ in range(length):
        token_list = tokenizer.texts_to_sequences([testo_generato])[0]
        token_list = pad_sequences([token_list], maxlen=lung_seq-1, padding='pre')
        prob = model.predict(token_list, verbose=0)
        indice = np.argmax(prob[0])
        parola = tokenizer.index_word.get(indice, "")
        if parola == "":
            break
        testo_generato += ' ' + parola
    return testo_generato

# ============================================
# 7) INPUT UTENTE E RISPOSTA
# ============================================

domanda = input('Scrivi la tua domanda: ')
risposta = genera_testo(domanda, model, tokenizer, 15, lung_seq)
print(risposta)
