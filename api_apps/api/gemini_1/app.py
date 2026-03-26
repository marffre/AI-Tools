from flask import Flask, request, render_template
import google.generativeai as genai
import os 

my_key = os.getenv("CHIAVE_GEMINI_1") #prende la var d'ambiente salvata prima su prompt

genai.configure(api_key=my_key)

#creo il modello scegliendolo sulla piattaforma Gemini
model = genai.GenerativeModel("models/gemini-flash-latest") #vai su gemini, models e scegli quella che vuoi 

app = Flask(__name__)
#decoratori che aggiungono info alla app
@app.route("/", methods=["GET", "POST"])

def index():
    #prevediamo una domanda ed una risposta che verranno visualizzate anche dopo
    domanda = ""
    risposta = ""
    if request.method == "POST":
        domanda = request.form["domanda"] #domanda sarà il nome di un elemento html
        if domanda: 
            try:
                # chiedo risposta
                response = model.generate_content(domanda) #il modello, generate content
                # prendo solo il contenuto
                risposta = response.text  #le risponste hanno intestazione, data ora etc, quindi le diciamo di prendere solo qll
            except Exception as e:
                risposta = f"Si è verificato un errore: {e}" 
    return render_template("index.html", domanda=domanda, risposta=risposta) #il risp è quello prima dell'=
    
    
if __name__ == "__main__":
    app.run(host="192.168.1.224", port=5000, debug=True)