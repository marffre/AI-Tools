from flask import Flask, request, render_template
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

lungh_sequenze = 10 #ugaule a quella impostata nell'adestramento
#carichiamo il modello
model = load_model('modello_sentiment_analysis.h5')

#carichiamo il tokenizzator
with open('tokenizer.pickle', 'rb') as f : # rb lettura bit a bit
    tokenizer = pickle.load(f)
    
app = Flask(__name__)
@app.route('/', methods=['GET','POST'])
def index():
    classificazione = None
    frase = None
    
    # if request.method == 'POST':
    #     frase = request.form['frase'] #frase sarà l'elemento html dove dobbiamo prendere la frase
    #     sequenze = tokenizer.texts_to_sequences(frase)
    #     sequenze_padded = pad_sequences(sequenze, maxlen = lungh_sequenze, padding = 'post', truncating = 'post')
    #     pred = model.predict(sequenze_padded)
    #     classificazione = 'Positiva' if pred>0.5 else 'Negativa'
    # return render_template('index.html', frase=frase, classificazione=classificazione)        

 
    if request.method == 'POST':
        frase = request.form['frase']

        sequenze = tokenizer.texts_to_sequences([frase])   # deve essere in una lista!
        sequenze_padded = pad_sequences(
            sequenze,
            maxlen=lungh_sequenze,
            padding='post',
            truncating='post'
        )

        pred = model.predict(sequenze_padded)
        prob = pred[0][0]   # estrai il valore

        classificazione = 'Positiva' if prob > 0.5 else 'Negativa'

    return render_template('index.html', frase=frase, classificazione=classificazione)
if __name__== '__main__' : 
    app.run(debug=True)      