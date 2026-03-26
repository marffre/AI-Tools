from sklearn.datasets import load_diabetes
from sklearn.manifold import TSNE
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

#carichiamo il dataset importato
diabetes = load_diabetes()
X = diabetes.data #X è features -> e .data le carica
y = diabetes.target #labels -> etichette
#creiamo un dataframe (sintassi valida solo per i data set di sklearn) 
df = pd.DataFrame(X, columns=diabetes.feature_names)
df['target'] = y


#creiamo la riduzione TSNE 
tsne = TSNE(
    n_components=2,#quante componenti vogliamo
    perplexity=30, #densità di vicinato -- 
    learning_rate=200, #tasso di apprendimento
    random_state=42, #i programmatori mettono o 0 o 43 per abitudine
)
#la applichiamo ai nostri dati
x_tsne_ridotti = tsne.fit_transform(X)
#aggiungiamo le nuove features al dataframe

df['tsne1']= x_tsne_ridotti[:,0] #[tutte le righe ->:  , della prima colonna ->0]
df['tsne2']= x_tsne_ridotti[:,1]
print(df)

#visualizziamo su un grafic
plt.figure(figsize=(10,7))
sns.scatterplot(
    data = df, 
    x = 'tsne1',
    y = 'tsne2', 
    hue='target',    # colore della features in base al target
    #mappe di colori, più è importante , più è brillantre.. cmap in matplotlib
    palette='viridis', #mappa di colore
    s=50
)
plt.title('visualizzazione del dataset con TSNE')
plt.xlabel('dimensione TSNE_1')
plt.ylabel('dimensione TSNE_2')
plt.show()

#salviamo il dataset con le nuove colonne in xls
df.to_excel('diabetes TSNE.xlsx', index=False)
