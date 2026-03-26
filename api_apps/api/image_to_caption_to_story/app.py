#useremo la libreria transformers per scaricare alcuni modelli preaddestrati dalla piattaforma huggingface
# e li processeremo con la libreria torch, infine useremo un api per chattare con openrouter

import os
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration #prendono la desc dell img
#tokenizzatore
from transformers import MarianTokenizer, MarianMTModel
import requests
#convertire img in formato generico da fill
from PIL import Image
#controllo di sicurezza sulle img scaricate
from werkzeug.utils import secure_filename
from flask import Flask, request, render_template, redirect, send_from_directory, flash

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True) 
#informiamo la configurazione dell'applicazione
app.config['UPLOAD_FOLDER']=UPLOAD_FOLDER
#verifichiamo se possiamo usare il processore grafico
device = 'cuda'if torch.cuda.is_available() else 'cpu'
#------------> cerca di trovare il modo di usare cuda

#scarichiamo i modelli che ci servono per il caption dell'immagine
processor = Blip2Processor.from_pretrained('Salesforce/blip2-opt-2.7b')
model = Blip2ForConditionalGeneration.from_pretrained('Salesforce/blip2-opt-2.7b')
model.to(device)

#scarichiamo tokenizzatore e traduttore
tokenizer_mt = MarianTokenizer.from_pretrained('Helsinki-NLP/opus-mt-en-it')
model_mt = MarianMTModel.from_pretrained('Helsinki-NLP/opus-mt-en-it')
model_mt.to(device)

#prevediamo le estensioni del file img ammesse
ALLOWED_EXTENSION = {'png','jpg','jpeg','git','bpm'}

#funzione per controllare se l'estensione del file è ammessa
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED_EXTENSION
 
#funzione che ci da la descrizione inglese dell'immagine
def image_to_text(image_path):
    try:
        #RENDE L'IMG COMPATIBILE CON IL MODELLO SCELTO
        image = Image.open(image_path).convert('RGB')
        #preliminarmente otteniamo inputs con il primo metodo
        inputs = processor(images=image,return_tensors ='pt').to(device)
        #ora passiamo gliinput al secondo metodo
        descrizione_grezza = model.generate(**inputs)
        #infine otteniamo la descrizione(caption)
        caption=processor.decode(descrizione_grezza[0], skip_special_tokens= True)
        return caption
    except Exception as e:
        print("Errore nella descrizione inglese dell'immagine", e)
        return 'Desc ing non disp'
    
#funzione di traduzione
def translate(text):
    try:
        #il primo dato ci viene dato dal tokenizzatore
        batch = tokenizer_mt(text, return_tensors = 'pt').to(device)
        traduzione_grezza = model_mt.generate(**batch)
        traduzione = tokenizer_mt.decode(traduzione_grezza[0], skip_special_tokens= True)
        return traduzione
    except Exception as e:
        print("Errore nella traduzione dell'immagine", e)
        return text
    
#funzione per api chat verso openrouter
def chat(descrizione_it):
   # volendo puoi inserire -> key = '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'
#non essendo sicuro puoi salvarla come variabile di sistema
    domanda = f"Scrivimi una storia ispirata a {descrizione_it}"
    chiave = os.getenv("OPEN_ROUTER_KEY_1")
    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {chiave}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "x-ai/grok-4.1-fast:free",
        "messages": [{"role": "user", "content": domanda}],
        "temperature": 0.5
    }

    try:
        response = requests.post(url, headers=headers, json=payload)
        response = response.json()
        # puliamo la risposta puntando al contenuto
        risposta = response["choices"][0]["message"]["content"]
        return risposta
    except Exception as e:
        print("Errore nella chat:", e)
        return "Impossibile generare la storia"

@app.route('/', methods= ['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('Nessuna file caricato')
            return redirect(request.url)
        file = request.files['image'] #definiti nell'html
        if file.filename == '':
            flash('Nessun file selezionato')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            descrizione_en = image_to_text(filepath)
            descrizione_it = translate(descrizione_en)
            racconto = chat(descrizione_it)
            return render_template('result.html', 
                                   filename = filename, 
                                   descrizione_en = descrizione_en, 
                                   descrizione_it = descrizione_it, 
                                   racconto = racconto)
            
    return render_template('index.html')
@app.route('/uploads/<filename>')
def upload_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__== '__main__':
    app.run(debug=True)