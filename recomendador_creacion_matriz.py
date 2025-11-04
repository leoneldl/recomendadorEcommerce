
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
df = pd.read_csv("bbdd_ratings.csv")
df.dropna(subset=["image"], inplace=True)  # Elimina NaN en columna image desde el principio
df.rename(columns={'review/score': 'review'}, inplace=True)  
df['review'] = df['review'].astype(int)  # Cambiar el tipo de la columna review

# Verificación de valores de review y visualización de los primeros datos
print(df['review'].value_counts().sort_index())
print(df.head())

# Creamos una matriz item-usuario solo con los datos necesarios
iu = df.pivot_table(index='Id', columns='User_id', values='review', fill_value=0)

# Conservar información de imagen para cada Id
images = df[['Id', 'image']].drop_duplicates().set_index('Id')

# CÁLCULO DE LA SIMILITUD DE ITEMS
similitud_items = cosine_similarity(iu.to_numpy())

matriz_recomendaciones = pd.DataFrame(similitud_items, index=iu.index, columns=iu.index)

stacked = matriz_recomendaciones.stack().rename_axis(['id1', 'id2'])
matriz_recomendaciones_long = stacked.reset_index()
matriz_recomendaciones_long = matriz_recomendaciones_long.rename(columns={0: 'similitud'})
matriz_recomendaciones_long = matriz_recomendaciones_long[matriz_recomendaciones_long['id1'] != matriz_recomendaciones_long['id2']]
matriz_recomendaciones_long = matriz_recomendaciones_long[matriz_recomendaciones_long['id1'] < matriz_recomendaciones_long['id2']]

# Unir las imágenes de 'id2'
matriz_recomendaciones_long = matriz_recomendaciones_long.join(images, on='id2')

matriz_recomendaciones_long.to_pickle("matriz_recomendaciones_long.pkl")



