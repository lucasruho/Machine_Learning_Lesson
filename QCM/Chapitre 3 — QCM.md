## **1. Pourquoi utilise-t-on des convolutions dans les CNN ?**

- A. Pour augmenter le nombre de paramètres
- B. Pour exploiter la structure spatiale d’une image
- C. Pour réduire la vitesse d’entraînement
- D. Pour rendre l'entraînement impossible

---
## **2. Quel est l'avantage principal du partage des poids ?**

- A. Le modèle devient plus lent
- B. La convolution devient non-linéaire
- C. Moins de paramètres, invariance par translation
- D. Le modèle peut apprendre avec 1 seul exemple

---
## **3. Dans une convolution 2D, un kernel 3×3 sur une image RGB a :**

- A. 3 paramètres
- B. 6 paramètres
- C. 9 paramètres
- D. 27 paramètres

---
## **4. Le stride dans une convolution :**

- A. Détermine le nombre de canaux
- B. Déplace le kernel de plusieurs pixels à chaque pas
- C. Ne change jamais la taille de sortie
- D. Ajoute des filtres automatiquement

---
## **5. Le padding permet :**

- A. D’agrandir artificiellement l'image
- B. De réduire automatiquement le nombre de canaux
- C. D’accélérer le GPU
- D. De supprimer les bords de l’image

---
## **6. Quel type de padding conserve exactement la taille de l’image ?**

- A. valid
- B. full
- C. same
- D. none

---
## **7. Le pooling sert principalement à :**

- A. Augmenter la résolution
- B. Réduire la sensibilité aux translations
- C. Ajouter de la non-linéarité
- D. Apprendre de nouveaux filtres

---
## **8. Quel pooling garde seulement la valeur maximale ?**

- A. Avg Pooling
- B. Max Pooling
- C. Min Pooling
- D. Median Pooling

---
## **9. Sans padding ni stride, une conv 3×3 sur une image 32×32 donne une sortie :**

- A. 32 × 32
- B. 30 × 30
- C. 29 × 29
- D. 28 × 28

---
## **10. Le receptive field d’un neurone dans les couches profondes est :**

- A. plus petit
- B. le même
- C. plus grand
- D. nul

---
## **11. Une activation map correspond à :**

- A. Une image augmentée
- B. Le résultat d’un filtre appliqué sur l’image
- C. Une matrice d’optimisation
- D. Un batch de données

---
## **12. Quel est l’ordre typique d’un bloc CNN ?**

- A. Linear → Softmax → Pool
- B. Conv → ReLU → Pool
- C. ReLU → Pool → Conv
- D. Pool → Conv → ReLU

---
## **13. Le nombre de paramètres d'une convolution dépend de : (plusieurs réponses)**

- A. kernel size
- B. in_channels
- C. out_channels
- D. dimension de l’image (H, W)

---
## **14. Quel avantage n’est PAS lié aux convo­lu­tions ?**

- A. Réduction du nombre de paramètres
- B. Invariance par translation
- C. Extraction locale de motifs
- D. Nécessité d'utiliser des données textuelles

---
## **15. Dans PyTorch, quelle classe crée une convolution ?**

- A. nn.Conv2d
- B. nn.Convolution
- C. nn.Linear
- D. nn.ConvLayer

---
## **16. Une convolution 1×1 sert à :**

- A. Détecter des objets très larges
- B. Mélanger les canaux sans effet spatial
- C. Ajouter du bruit
- D. Effectuer un pooling

---
## **17. Les features apprises par les premières couches d’un CNN sont souvent :**

- A. Très abstraites
- B. Bords, textures simples
- C. Parties d’objets détaillées
- D. Objets complets

---
## **18. Les features des couches profondes d’un CNN sont :**

- A. Très locales
- B. Identiques à l’entrée
- C. Très abstraites, globales
- D. Inutiles

---
## **19. Pourquoi le pooling réduit-il le risque d’overfitting ?**

- A. Il augmente les paramètres
- B. Il supprime des détails superflus
- C. Il ajoute des poids supplémentaires
- D. Il annule les convolutions

---
## **20. Quel est le rôle de nn.MaxPool2d(2) ?**

- A. Diviser la résolution par 2
- B. Doubler la résolution
- C. Multiplier les canaux par 2
- D. Ajouter du padding