import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

df = pd.read_csv('customer_purchases.csv')
#prendiamo le features che ci interessano
features = ['Frequency', 'Avg_Spend', 'Total_Spend']
#saliamo(normalizziamo i dati)
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df[features])
#spesso non sappiamo decidere in quanti gruppi (custer)  dividere i dati
#allora applichiamo il metodo del gomito
inerzia = []
k = range(1,10)
for i in k : 
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(df_scaled)
    inerzia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(k, inerzia, 'o-')
plt.show()

#scopriamo che il valore ideale del numero di cluster è 4
#quindi dividiamo in 4 gruppi

k = 4 
kmeans = KMeans(n_clusters=k, random_state=42)
#aggiungiamo la colonna cluster al dataset
df['Cluster'] = kmeans.fit_predict(df_scaled)
print('Data set con colonna Cluster:\n', df)