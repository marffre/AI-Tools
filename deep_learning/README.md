# Progetti Machine Learning & Deep Learning

Questa repository contiene diversi progetti sviluppati nell’ambito del Machine Learning, Deep Learning e analisi del sentiment utilizzando Python e librerie come TensorFlow/Keras.

---

# 📂 Struttura dei Progetti

## 📁 rete_neurale_ricorrente
Progetto dedicato alle **Reti Neurali Ricorrenti (RNN)**.

### Obiettivi
- Analizzare sequenze di dati
- Comprendere il funzionamento delle RNN
- Effettuare predizioni su dati temporali o testuali

### Tecnologie utilizzate
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib

### Possibili applicazioni
- Predizione serie temporali
- Elaborazione del linguaggio naturale (NLP)
- Classificazione di sequenze

---

## 📁 sentiment
Progetto di **Sentiment Analysis** per l’analisi automatica del testo.

### Obiettivi
- Classificare testi in:
  - positivi
  - negativi
  - neutri
- Analizzare recensioni o commenti

### Tecnologie utilizzate
- Python
- TensorFlow / Keras
- Scikit-learn
- NLTK

### Funzionalità
- Preprocessing del testo
- Tokenizzazione
- Addestramento modello
- Valutazione accuracy

---

## 📁 sentiment_tensorboard
Versione del progetto sentiment con integrazione di **TensorBoard**.

### Obiettivi
- Monitorare il training del modello
- Visualizzare metriche e grafici
- Analizzare loss e accuracy in tempo reale

### Tecnologie utilizzate
- TensorBoard
- TensorFlow / Keras
- Python

### Avvio TensorBoard

```bash
tensorboard --logdir logs
