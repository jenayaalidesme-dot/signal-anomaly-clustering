#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 10:36:59 2025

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

# ----------- 1. Chargement du fichier unique -----------
file_path = os.path.join(os.getcwd(), 'pdfFeatures2.pkl')
df = pd.read_pickle(file_path)

# ----------- 2. Nettoyage des colonnes inutiles -----------
cols_to_drop = ['i', 'e_Autocorrelation', 'y_Autocorrelation']
df.drop(columns=[col for col in cols_to_drop if col in df.columns], inplace=True)

# ----------- 3. Standardisation -----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# ----------- 4. PCA (10 composantes pour le clustering) -----------
pca = PCA(n_components=10)
X_pca = pca.fit_transform(X_scaled)

# ----------- 5. Clustering HDBSCAN -----------
clusterer = hdbscan.HDBSCAN(min_cluster_size=15)
labels = clusterer.fit_predict(X_pca)

# ----------- 6. Séparer normal / défauts -----------
mask_defauts = labels == -1
X_defauts = X_pca[mask_defauts]

# ----------- 7. Re-clustering sur les défauts (facultatif mais utile) -----------
if len(X_defauts) > 0:
    reclusterer = hdbscan.HDBSCAN(min_cluster_size=5)
    sub_labels = reclusterer.fit_predict(X_defauts)

    # Création d’un nouveau vecteur de labels combinés
    labels_combines = labels.copy()
    for i, idx in enumerate(np.where(mask_defauts)[0]):
        if sub_labels[i] != -1:
            labels_combines[idx] = -10 - sub_labels[i]  # Ex: -10, -11...
        else:
            labels_combines[idx] = -99  # défauts vraiment isolés
else:
    labels_combines = labels.copy()

# ----------- 8. PCA pour visualisation 2D -----------
X_visu = PCA(n_components=2).fit_transform(X_scaled)

plt.figure(figsize=(9, 6))
palette = sns.color_palette('tab10', len(np.unique(labels_combines)))
sns.scatterplot(x=X_visu[:, 0], y=X_visu[:, 1], hue=labels_combines, palette=palette, s=35)
plt.title("Clustering HDBSCAN et sous-types de défauts")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend(title="Cluster/Défaut", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

# ----------- 9. Résumé des classes détectées -----------
uniq, counts = np.unique(labels_combines, return_counts=True)
print("\nRésumé des classes détectées :")
for label, count in zip(uniq, counts):
    if label >= 0:
        print(f"🟢 Cluster {label} (normal) : {count} points")
    elif label <= -10:
        print(f"🔴 Défaut type {abs(label + 10)} : {count} points")
    elif label == -99:
        print(f"⚠️ Défauts non classés : {count} points")

# ----------- 10. Export facultatif -----------
df['cluster'] = labels_combines
df.to_csv("clustering_defauts_pdfFeatures2.csv", index=False)
