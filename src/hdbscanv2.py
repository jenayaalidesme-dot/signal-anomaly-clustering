#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun  4 09:30:58 2025

@author: jenayaalidesme
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import hdbscan

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# . Chargement du fichier 
file_path = os.path.join(os.getcwd(), 'pdfFeatures2.pkl')  
df = pd.read_pickle(file_path)


df_converted = df.copy()
for col in df_converted.columns:
    if col != 'i':
        df_converted[col] = pd.to_numeric(df_converted[col], errors='coerce')


cols_to_drop = ['e_Autocorrelation', 'y_Autocorrelation']
df_converted.drop(columns=[col for col in cols_to_drop if col in df_converted.columns], inplace=True)

#  Groupement par identifiant (1 point par test) -----------
if 'i' not in df_converted.columns:
    raise ValueError("Colonne 'i' absente du DataFrame.")
df_grouped = df_converted.groupby('i').max(numeric_only=True).reset_index()


identifiants = df_grouped['i'].values
X_features = df_grouped.drop(columns=['i']).values

X_scaled = StandardScaler().fit_transform(X_features)

n_components = min(10, X_scaled.shape[1])
X_pca = PCA(n_components=n_components).fit_transform(X_scaled)

clusterer = hdbscan.HDBSCAN(min_cluster_size=4, core_dist_n_jobs=1)
labels = clusterer.fit_predict(X_pca)

labels_combines = labels.copy()
mask_defauts = (labels == -1)
indices_defauts = np.where(mask_defauts)[0]

if len(indices_defauts) > 0:
    reclusterer = hdbscan.HDBSCAN(min_cluster_size=3, core_dist_n_jobs=1)
    X_defauts = X_pca[indices_defauts]
    sub_labels = reclusterer.fit_predict(X_defauts)

    for i, idx in enumerate(indices_defauts):
        if sub_labels[i] != -1:
            labels_combines[idx] = -10 - sub_labels[i]  # Défauts typés
        else:
            labels_combines[idx] = -99  # Défauts isolés


X_visu = PCA(n_components=2).fit_transform(X_scaled)

plt.figure(figsize=(9, 6))
palette = sns.color_palette('tab10', len(np.unique(labels_combines)))
sns.scatterplot(x=X_visu[:, 0], y=X_visu[:, 1], hue=labels_combines, palette=palette, s=50)
plt.title("Clustering HDBSCAN (1 point = 1 test)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Cluster", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()



df_resultats = pd.DataFrame({
    'i': identifiants,
    'cluster': labels_combines
})

print(" Résumé des classes détectées :")
for label in np.unique(labels_combines):
    count = (df_resultats['cluster'] == label).sum()
    example_i = df_resultats[df_resultats['cluster'] == label]['i'].iloc[0]
    if label >= 0:
        print(f" Cluster {label} (normal) : {count} tests — exemple i = {example_i}")
    elif label <= -10:
        print(f"Défaut type {abs(label + 10)} : {count} tests — exemple i = {example_i}")
    elif label == -99:
        print(f"Défaut non classé : {count} tests — exemple i = {example_i}")


df_resultats.to_csv("clustering_par_signal.csv", index=False)
