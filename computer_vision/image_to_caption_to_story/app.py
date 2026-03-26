#useremo la libreria transformers per scaricare
#alcuni modelli preaddestrati da huggingface e poi
#li processeremo con la libreria torch, infine
#useremo un'API per chattare con openrouter
import os
import torch
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from transformers import MarianTokenizer, MarianMTModel
import requests
from PIL import Image
from werkzeug.utils import secure_filename
from flask import Flask, request, render_template, redirect, send_from_directory, flash

app = Flask(__name__)
#mettiamo in una variabile il nome della cartella che vogliamo creare
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
#informiamo la configurazione dell'app
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

#verifichiamo se possiamo usare il processore grafico
device = "cuda" if torch.cuda.is_available() else "cpu"

#scarichiamo i modelli che ci servono per la descrizione dell'immagine
processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b")
model.to(device)

#scarichiamo tokenizzatore e traduttore
tokenizer_mt = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-it")
model_mt = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-it")
model_mt.to(device)
print(device)

#prevediamo le estensioni del file (immagine) ammesse
ALLOWED_EXT = {"png", "jpg", "jpeg", "gif", "bmp"}

#funzione per controllare l'estensione del file
def allowed_file(filename):
    #la eseguente espressione mi restituisce True se il file ha una delle estensioni ammesse
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

#funzione che ci dà la descrizione inglese dell'immagine
def image_to_text(image_path):
    try:
        #rendiamo l'immagine compatibile con il modello scelto
        image = Image.open(image_path).convert("RGB")
        #preliminarmente otteniamo gli inputs con il primo metodo
        inputs = processor(images=image, return_tensors="pt").to(device)
        #ora passiamo gli inputs al secondo metodo
        descrizione_grezza = model.generate(**inputs)
        #infine otteniamo la descrizione (caption)
        caption = processor.decode(descrizione_grezza[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        print("Errore nella descrizione inglese dell'immagine:", e)
        return "Descrizione inglese non disponibile"
    
#funzione di traduzione
def translate(text):
    try:
        #il primo dato ci viene dato dal tokenizzatore
        batch = tokenizer_mt(text, return_tensors="pt").to(device)
        traduzione_grezza = model_mt.generate(**batch)
        traduzione = tokenizer_mt.decode(traduzione_grezza[0], skip_special_tokens=True)
        return traduzione
    except Exception as e:
        print("Errore nella traduzione:", e)
        return text

#funzione per API chat verso openrouter
def chat(descrizione_it):
    domanda = f"Scrivimi una storia ispirata a {descrizione_it}"
    chiave = os.getenv("OPEN_ROUTER_KEY_1")
    url = "https://openrouter.ai/api/v1/chat/completions"

    headers = {"Authorization": f"Bearer {chiave}", "Content-Type": "application/json"}

    payload = {
        "model": "x-ai/grok-4.1-fast:free",
        "messages": [{"role": "user", "content": domanda }],
        "temperature": 0.5
    }
    try:
        response = requests.post(url, headers=headers, json=payload)
        response = response.json()
        #puliamo la risposta puntando al contenuto
        risposta = response["choices"][0]["message"]["content"]
        return risposta
    except Exception as e:
        print("Errore nella chat:", e)
        return "Impossibile generare la storia"
    
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        
        if "image" not in request.files:
            flash("Nessun file caricato")
            return redirect(request.url)
        file = request.files["image"] #image sarà il name di un elemento html
        if file.filename == "":
            flash("Nessun file selezionato")
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)
            descrizione_en = image_to_text(filepath)
            descrizione_it = translate(descrizione_en)
            racconto = chat(descrizione_it)
            return render_template("result.html",
                                   filename=filename,
                                   descrizione_en=descrizione_en,
                                   descrizione_it=descrizione_it,
                                   racconto=racconto)
    return render_template("index.html")

@app.route("/uploads/<filename>")
def upload_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

if __name__ == "__main__":
    app.run()
        
        
