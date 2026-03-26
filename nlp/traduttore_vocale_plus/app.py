from flask import Flask, render_template, send_from_directory, request
from deep_translator import GoogleTranslator
from gtts import gTTS
import os

app = Flask(__name__)

os.makedirs('static', exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/genera_audio', methods=['POST'])
def genera_audio():
    with open('corpo.txt', 'r', encoding='utf-8') as f:
        testo = f.read().strip()

    tradotto = GoogleTranslator(source="en", target="it").translate(testo)
   
    # Genera audio da testo
    tts = gTTS(text=tradotto, lang='it')
    filepath = os.path.join('static', 'voce.mp3')
    tts.save(filepath)
    return "OK"

@app.route('/audio')
def audio():
    return send_from_directory('static', 'voce.mp3')

if __name__ == '__main__':
    app.run()
