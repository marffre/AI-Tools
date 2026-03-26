from flask import Flask, Request, render_template, request
import numpy as np #x prendere argmax
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from io import BytesIO #dalla libreria inputoutput importa file byte a byte x convertire immagine
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from PIL import Image #x conversioni, ma forse nn serve



#purtroppo ci serve almeno valdata per prendere le classi
val_data_gen = ImageDataGenerator(rescale = 1./255, validation_split = 0.2)

val_data = val_data_gen.flow_from_directory(
    'archivio',
    target_size = (150,150),
    batch_size = 32, #quante ne deve prendere alla volta 
    subset = 'validation', #prende train_data_generator
    class_mode = 'categorical' #vuol dire da 3 classi in su     
)

#vediamo quante classi abbiamo (nel nostro caso sono 3)
classi = list(val_data.class_indices.keys()) #crea lista di tante classi quante sono le cartelle 
num_classes = len(classi)

print(classi)

#carichiamo il modello preaddestrato
model = load_model('modello_addestrato_plus.h5')

app = Flask(__name__)
#definiamo la funzione di previsione
def prev(file):
    #convertiamo il file immagine in un formato universale
    immagine = Image.open(BytesIO(file.read())).convert('RGB')
    #dimensioniamo come le immagini di addestramento 
    immagine = immagine.resize((150,150))
    #convertiamo : facciamo ancora due conversioni richieste da keras
    immagine = img_to_array(immagine) / 255.0
    immagine = np.expand_dims(immagine, axis=0)
    #facciamo la previsione o la classificazione 
    previsione = model.predict(immagine) #sarà un lista di probabilità
    prob_max = np.argmax(previsione) #in quale valore c'è la probabilità piu alta    
    return classi[prob_max]

@app.route('/', methods =['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', errore= 'Nessuna immagine caricata')
        file = request.files['file'] #nel file index.html dovrà esserci l'elemento o il tag chiamato ''file''
        classe = prev(file)
        return render_template('index.html', classe=classe)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
