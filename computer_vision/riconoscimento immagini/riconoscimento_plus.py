import tensorflow as tf #machine learning e deep learning (creazione, addestramento e valutazione di reti neurali).
from tensorflow.keras import Sequential #Serve per costruire modelli sequenziali, cioè reti neurali formate da strati disposti in ordine lineare.

#addestram aggiuntivo imp modello preaddestrato per le img
from tensorflow.keras.applications import VGG16
#model
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2 
#retroregolaz per regolare dinamicamente il tasso di apprendimento (i learning rate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout # Contiene i mattoni della rete neurale:
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import matplotlib.pyplot as plt
import matplotlib.image as mpimage 
import numpy as np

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

#vogliamo partire da un modello preaddestrato per immagini presente in libreria (in keras VGG16)

base_model= VGG16(weights = 'imagenet', include_top = False, input_shape=(150,150, 3)) #la prima obbligatoria per immagini, la seconda significa che
#non deve arrivare alla fine perche aggiungeremo modello aggiuntivo, la terza è quella che abbiamo messo ache di la.


#dobbiamo congelare gli strati del modello base affinchè possa essere inserto il mio addestram
for layer in base_model.layers:
    layer.trainable = False#cioè non ancora addestrabili
    
#procedura per aggiungere addestramento personalizzato
x = Flatten()(base_model.output) 
x = Dense(256, activation ='relu')(x)
x = Dropout(0.5)(x)
output = Dense(num_classes, activation ='softmax')(x) #dense finale o la softmax sigmoid
model = Model(inputs = base_model.input , outputs = output)

#compiliamo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics =['accuracy'])

#creiamo lo stop anticipato
early_stop = EarlyStopping(
    monitor='val_loss', #metrica che deve essere osservsata  cosa dobbiamo osservare? potevamo anche guardare l'accuratezza
    patience =11, #quante epoche senza apprezzabile miglioramento devo attendere prima di fermare
    restore_best_weights = True #dopo la fermata prendo valore migliore
)

#creiamo adesso la regolazione automatica del passo (rate) di apprendimento
reduce_lr = ReduceLROnPlateau(
    monitor ='val_loss',
    patience =5,#qnt epoche senza miglioramento deve attendere prima di ridurre il tasso di apprendimento 
    factor = 0.4# di quanto devo ridurlo
     
) 

#finalmente addrestriamo
history=model.fit(
    train_data,
    validation_data = val_data,
    epochs = 50,
    callbacks = [early_stop, reduce_lr]
)

model.save('modello_addestrato_plus.h5')
