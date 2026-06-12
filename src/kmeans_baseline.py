#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 09:07:21 2025

@author: jenayaalidesme
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------- 1. Chargement des données ----------
file0 = os.path.join(os.getcwd(), 'pdfFeatures0.pkl')
file1 = os.path.join(os.getcwd(), 'pdfFeatures1.pkl')

pdf0 = pd.read_pickle(file0)
pdf1 = pd.read_pickle(file1)

# ---------- 2. Prétraitement ----------
# On concatène les deux datasets
df = pd.concat([pdf0, pdf1], ignore_index=True)

# Suppression des colonnes inutiles si elles existent
for col in ['i', 'e_Autocorrelation', 'y_Autocorrelation']:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# Standardisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# PCA (facultatif mais utile pour la visualisation et réduire le bruit)
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)

# ---------- 3. Méthode du coude pour choisir k ----------
inertias = []
k_range = range(1, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
    kmeans.fit(X_pca)
    inertias.append(kmeans.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(k_range, inertias, marker='o')
plt.xlabel('Nombre de clusters (k)')
plt.ylabel("Inertie intra-cluster (Within-cluster SSE)")
plt.title("Méthode du coude pour déterminer k")
plt.grid(True)
plt.show()

# ---------- 4. Clustering final ----------
k = 2  # Choisi selon la méthode du coude
kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
kmeans.fit(X_pca)
vY = kmeans.predict(X_pca)

# ---------- 5. Visualisation ----------
# Si les données sont en 2D après PCA, on peut afficher les clusters
if X_pca.shape[1] >= 2:
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=vY, cmap='tab10', s=30)
    centers = kmeans.cluster_centers_
    plt.scatter(centers[:, 0], centers[:, 1], c='black', s=200, marker='x', label='Centres')
    plt.xlabel('Composante principale 1')
    plt.ylabel('Composante principale 2')
    plt.title(f"K-means clustering (k={k})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ---------- 6. Évaluation (silhouette score) ----------
score = silhouette_score(X_pca, vY)
print(f"Silhouette score (k={k}) : {score:.3f}")
