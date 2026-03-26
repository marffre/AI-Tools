from flask import Flask, render_template, send_from_directory, request
from deep_translator import GoogleTranslator
from google.cloud import texttospeech
import os

app = Flask(__name__)

os.makedirs('static', exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/genera_audio', methods=['POST'])
def genera_audio():
    # Legge il testo da tradurre
    with open('corpo.txt', 'r', encoding='utf-8') as f:
        testo = f.read().strip()

    # Traduzione inglese → italiano
    tradotto = GoogleTranslator(source="en", target="it").translate(testo)

    # Parametri personalizzabili
    genere = request.form.get("genere", "FEMALE").upper()      # FEMALE | MALE | NEUTRAL
    velocita = float(request.form.get("velocita", "1.0"))      # 0.25–4.0
    pitch = float(request.form.get("pitch", "0.0"))             # -20 → +20

    # Client Google Cloud TTS
    client = texttospeech.TextToSpeechClient()

    synthesis_input = texttospeech.SynthesisInput(text=tradotto)

    voice = texttospeech.VoiceSelectionParams(
        language_code="it-IT",
        ssml_gender=getattr(texttospeech.SsmlVoiceGender, genere)
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3,
        speaking_rate=velocita,
        pitch=pitch
    )

    # Genera audio
    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice,
        audio_config=audio_config
    )

    # Salva il file MP3
    filepath = os.path.join('static', 'voce.mp3')
    with open(filepath, "wb") as out:
        out.write(response.audio_content)

    return "OK"


@app.route('/audio')
def audio():
    return send_from_directory('static', 'voce.mp3')


if __name__ == '__main__':
    app.run()
