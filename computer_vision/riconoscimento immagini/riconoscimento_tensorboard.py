import tensorflow as tf #machine learning e deep learning (creazione, addestramento e valutazione di reti neurali).
from tensorflow.keras import Sequential #Serve per costruire modelli sequenziali, cioè reti neurali formate da strati disposti in ordine lineare.
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # Contiene i mattoni della rete neurale:
from tensorflow.keras.regularizers import l2 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import matplotlib.image as mpimage 
import numpy as np
import datetime

log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

#creiamo un oggetto che preleverà i dati di addestramento ed effettuerà delle augmentation,
# cioè delle varianti di ogni immagine per arricchire l'addestramento

train_data_generator = ImageDataGenerator(
    rescale=1./255, #prende le immagini tutte delle stesse dimensioni
    validation_split = 0.2, #prende il 20% in meno per il test. quota da accantonare per il test 
    rotation_range = 20, #rotazioni random sino a 20gradi sul piano dell'immagine
    width_shift_range = 0.2, #piccoli spostamenti orizzontali
    height_shift_range = 0.2, #piccoli spostamenti verticali
    shear_range = 0.2, #viste angolate
    zoom_range = 0.2, #piccoli zoom +/-
    horizontal_flip = True, #ribaltamento orizzontale
    fill_mode ='nearest'
)

#creiamo l'oggetto che preleverà i dati per la validazione senza augmentation
val_data_gen = ImageDataGenerator(rescale = 1./255, validation_split = 0.2)

#carichiamo le immagini di addestramento
train_data = train_data_generator.flow_from_directory(
    'archivio',
    target_size = (150,150),
    batch_size = 32, #quante ne deve prendere alla volta 
    subset = 'training', #prende train_data_generator
    class_mode = 'categorical' #vuol dire da 3 classi in su     
)

#carichiamo i dati di validazione 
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
print(num_classes)



#creiamo la rete neurale
model = Sequential()




#creiamo gli strati , il primo è uno strato di input. Essendo il primo mettiamo l'input shape 
# oltre al n dei neuroni un param fisso (3,3) una tuple. la funzione di attivazione relu
model.add(Conv2D(64, #nodi sono 32, paragonabili ai neuroni
                 (3,3), # strati convoluzionali (scorgono confini, sfumature) sono 3,3
                 activation = 'relu', # funzione di attivazione
                 input_shape =(150,150,3))) # 3 è rgb

#ora faccamo interpolare dal maxpooling
model.add(MaxPooling2D(2,2)) #vuole solo la tuple 2,2
#alterniamo piu volte conv2d con sempre piu nodi per scoprire i particolari, con maxpooling
model.add(Conv2D(64, (3,3), activation='relu')) #ci focalizziamo sui particolari, aumentando il numero dei nodi
model.add(MaxPooling2D(2,2))
model.add(Conv2D(256, (3,3), activation='relu')) 
model.add(MaxPooling2D(2,2))
#adattiamo i dati
model.add(Flatten())
#raccolgo i frutti con uno strato Dense
model.add(Dense(256, activation ='relu')) #kernel_regularizer evita l'overfitting , kernel_regularizer=l2(0.001)
#ora lo strato finale, che dovrà avere tanti nodi quante sono le classi
model.add(Dense(len(classi), activation = 'sigmoid')) #alternativa è la softmax

#compiliamo il modello
model.compile(optimizer='adam', loss = 'categorical_crossentropy', metrics=['accuracy'])


# ----------
# TENSORBOARD
# ---------

tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)

#addestriamo(conviene cambiare il nome del modello durante l'addestramento) perchè aggiornera continuamento il mdoello, generalmente chiamato history
history = model.fit(train_data, epochs=25, validation_data=val_data, callbacks = [tensorboard_callback])

#se vogliamo salavre il modello preaddestrato
model.save("modello_addestrato.h5")

#facciamo una prova
esempio= 'image.jpg'

#carichiamo l'immagine 
img= image.load_img(esempio, target_size=(150,150))
#adattiamo x rendere l'immagine compatibile con tensorflow
img= tf.expand_dims(img,0)

previsione=model.predict(img) #ci restituirà una serie di probabilità
class_max = np.argmax(previsione)
print(f"La previsione è {classi[class_max]}")