from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By #simile al get document by id del javascript
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import pyttsx3 

#definiamo la funzione che parla
def read(testo):
    voce = pyttsx3.init()
    voce.say(testo)
    voce.runAndWait()
    
#configuriamo l'accesso a chrome
chrome_profile_path = r"C:\Users\franc\AppData\Local\Google\Chrome\User Data\Profile 1"
options = Options()
options.add_argument(f'--user-data-dir={chrome_profile_path}')
options.add_argument('--profile-directory=Default')


pagina = webdriver.Chrome(options=options)
pagina.get('https://web.whatsapp.com')

try:
    #attendi 60 secondi per il caricamento del pannello a sinistra dove ci sono le chat
    WebDriverWait(pagina,60).until(EC.presence_of_all_elements_located((By.ID, 'pane-side')))
except Exception as e :
    print("Errore durante il caricamento della pagina", e)
    pagina.quit()
    exit()
    
#ora gli dico di aspettare che selezioni una chat
try:
    WebDriverWait(pagina, 60).until(EC.presence_of_all_elements_located((By.CSS_SELECTOR, "div.message-in, div.message-out"))) #finchè non ho selezionato un elemento preso per id
except Exception as e :
    print("Errore durante la selezione della chat", e)
    
#caricamento e lettura dei messaggi
try:
    messaggi = pagina.find_elements(By.CSS_SELECTOR, "div.message-in, div.message-out")
    #volendo prendiamo solo gli ultimi 
    ultimi_messaggi = messaggi[-4:] #vuol dire gli ultimi 4 
    #ora prendiamo solo il testo 
    testo_completo = ""
    for i, mess in enumerate(ultimi_messaggi): # se non lo sono, con enumerate li rendo iterabili
        text = mess.get_attribute('innerText').strip() 
        #controlliamo la presenza di elementi non testuali
        text = text if text else "Messaggio non di testo"
        testo_completo += f'Messaggio {i+1}: {text}'
    read(testo_completo)
except Exception as e :
    print('Errore nella lettura dei messaggi', e)