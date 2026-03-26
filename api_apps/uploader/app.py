from flask import Flask, request, render_template, jsonify, send_from_directory
import os

app = Flask(__name__)#istruzione fissa di flask
#indico dove salvare i file caricati
UPLOAD_FOLDER = "uploads" # generalmente le variabili di ambiente si scrivono in maiuscolo
#la creiamo se non c'è
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
#aggiorno la configurazione di flask
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER #FACCIAMO CAPIRE CHE STIAMO USANDO QUELLA CARTELLA 
#indico le cosiddette route (home page, sottopagine, ...)

#indico la route della homepage
@app.route("/")
def index():
    return render_template("index.html")

#indico la route dove caricare i file
@app.route("/upload", methods = ["POST"]) #sarà accessibile dalla homepage , si aspetta un action =
def upload_file():
    #facciamo alcuni controlli sulla presenza del file da caricare
    if "cerca_file" not in request.files:
        return jsonify({ "error": "nessun file selezionato"}) #json è come un dizionario di python
    file = request.files["cerca_file"] #cerca_file dovrà essere un elemento nome di un elemento html
    #controlliamo anche se abbiamo accesso al nome del file 
    if file.filename == "":
        return jsonify({ "error": "nome file non determinato"}) 
    #ora devo creare un percorso per salvare il file. che proviene dal file system... a prescindere dal sistema di provenienza 
    #il metodo .join rende il file system target compatibile con quello di provenienza
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename) #
    #poi lo salvo
    file.save(file_path)
    return render_template('index.html', message=f"File {file.filename} caricato con successo!") #message sarà un output html
if __name__ == "__main__":
    app.run(host="192.168.1.224", port=5000)
    
    #curl ifconfig.me fa vedere ip pubblico e serve per caricare da remoto 
    