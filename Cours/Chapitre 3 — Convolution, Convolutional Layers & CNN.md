## 1. Pourquoi les convolutions ?

Les images ont une **structure spatiale** : motifs, textures, objets apparaissent à différents endroits.

Les couches complètement connectées (**FC**) ne respectent pas cette structure → beaucoup de paramètres + pas d'invariance.

 Les **couches convolutionnelles** exploitent :

- **Localité** (réceptive field)
- **Invariance par translation**
- **Partage des poids**

Résultat :  
Beaucoup moins de paramètres  
Modèles plus robustes  
Apprentissage plus efficace

---
## 2. Local Connectivity vs Convolution

### **Locally Connected Layer**
- Chaque neurone regarde seulement une petite région de l'image (patch)
- **Mais pas de partage de poids**
- Si l'objet se déplace → performances chutent
### **Convolutional Layer**
- Chaque neurone regarde un patch
- **Tous les neurones partagent les mêmes poids (kernels)**
- Identifie un motif peu importe sa position

---
## 3. Convolution 1D / 2D / 3D

### 3.1 Convolution 1D
Utilisée pour : signaux audio, séries temporelles.
$$y[n] = \sum_{k} x[n+k] \cdot w[k]$$
### 3.2 Convolution 2D (images)
Plus utilisée dans ce cours :
#### Forme générale :
$$Y_{h,w} = \sum_{c=1}^{C} \sum_{i=1}^{k_h} \sum_{j=1}^{k_w} X_{c, h+i, w+j} \cdot W_{c,i,j}​$$

- **C** : canaux d’entrée (3 pour RGB)
- **k_h, k_w** : taille du kernel
- **W** : poids du filtre

### 3.3 Convolution 3D
Pour volumes (médical, vidéos, etc.)

---
## 4. Convolutions comme filtres (vision classique)

Les kernels peuvent jouer :

- Floutage
- Edge Detection (ex : Sobel)
- Sharpen

Exemple filtre passe-bande :

```
0  1  0 
1 -4  1 
0  1  0
```
→ Met en avant les contours.

---
## 5. Convolutions en 3D (channels)

Pour une image RGB :

- Kernel dimension : **out_channels × in_channels × k_h × k_w**
- Exemple : 64 filtres 3×3 sur image RGB
    - Poids = `64 × 3 × 3 × 3`
Chaque filtre = **une carte d’activation**.

---
## 6. Activation Maps & Receptive Field

### Activation Map
La sortie d’un filtre = une **feature map** qui détecte un motif.
### Receptive Field
Zone de l'image vue par un neurone.

- Plus on avance dans les couches  
    → **réceptive field augmente**  
    → Motifs deviennent plus **abstraits et globaux**.

Ex :

- Couche 1 : bords
- Couche 3 : textures
- Couche 10 : parties d’objets
- Couche 50 : objets entiers

---

## 7. Convolution en pratique : Stride et Padding

### Stride
Pas de déplacement du kernel.
- **Stride = 1** → déplacement pixel par pixel
- **Stride = 2** → downsampling (division de taille)

### Padding

Ajout de pixels autour de l’image.
Types :
- `same` → conserve la taille
- `valid` → pas de padding → taille diminue

But :

- Éviter de perdre trop d’information
- Contrôler la taille de sortie

---

## 8. Formules essentielles

### 📌 Sortie d’une convolution :
$$H_{out} = \frac{H_{in} - k_h + 2p}{s} + 1$$$$W_{out} = \frac{W_{in} - k_w + 2p}{s} + 1$$

---
## 9. Pooling (Max / Avg)
But :
- Réduire la résolution spatiale
- Rendre robuste aux petites translations
- Diminuer le nombre de paramètres
- Éviter de sur-apprendre les détails
### Max Pooling
Garde uniquement le max dans une région.

Ex :  
`2×2 max pooling` → divise la taille par 2.

### Average Pooling
Fait la moyenne.

---

## 10. CNN = Convolution + Activation + Pooling

### **Structure typique :**

`INPUT → [CONV → ReLU → CONV → ReLU → POOL] × N → FC → Softmax`
### Quelques architectures classiques :

- LeNet-5 (1998)
- VGG
- ResNet
- AlexNet

---

## 11. Paramètres d'une couche conv

### Poids :
$$\text{nb\_params} = \text{out\_ch} \times (\text{in\_ch} \times k_h \times k_w) + \text{out\_ch}$$

### Exemple :
Conv2d(3 → 64, 3×3)
$$64 × (3 × 3 × 3) + 64 = 1792 \text{ paramètres}$$
Très efficace → bien moins qu’une couche fully connected.

---
## 12. PyTorch — Convolution

### Functional API

`torch.nn.functional.conv2d(input, weight, bias)`
### Module API

`nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)`
### Pooling

`nn.MaxPool2d(2) nn.AvgPool2d(2)`

---
## 13. Résumé express (à apprendre pour le QCM)

- Convolution = extraction locale + partage des poids
- Invariance par translation
- Activation map = réponse d’un filtre
- Receptive field augmente avec la profondeur
- Stride contrôle le downsampling
- Padding contrôle la taille
- Pooling = invariance, réduction
- CNN = CONV + ReLU + POOL + FC
- Convolution = beaucoup moins de paramètres qu’un MLP

# QCM 
## **1. Pourquoi utilise-t-on des convolutions dans les CNN ?**

- A. Pour augmenter le nombre de paramètres
- ==B. Pour exploiter la structure spatiale d’une image==
- C. Pour réduire la vitesse d’entraînement
- D. Pour rendre l'entraînement impossible

---
## **2. Quel est l'avantage principal du partage des poids ?**

- A. Le modèle devient plus lent
- B. La convolution devient non-linéaire
- ==C. Moins de paramètres, invariance par translation==
- D. Le modèle peut apprendre avec 1 seul exemple

---
## **3. Dans une convolution 2D, un kernel 3×3 sur une image RGB a :**

- A. 3 paramètres
- B. 6 paramètres
- C. 9 paramètres
- ==D. 27 paramètres==

---
## **4. Le stride dans une convolution :**

- A. Détermine le nombre de canaux
- ==B. Déplace le kernel de plusieurs pixels à chaque pas==
- C. Ne change jamais la taille de sortie
- D. Ajoute des filtres automatiquement

---
## **5. Le padding permet :**

- ==A. D’agrandir artificiellement l'image==
- B. De réduire automatiquement le nombre de canaux
- C. D’accélérer le GPU
- D. De supprimer les bords de l’image

---
## **6. Quel type de padding conserve exactement la taille de l’image ?**

- A. valid
- B. full
- ==C. same==
- D. none

---
## **7. Le pooling sert principalement à :**

- A. Augmenter la résolution
- ==B. Réduire la sensibilité aux translations==
- C. Ajouter de la non-linéarité
- D. Apprendre de nouveaux filtres

---
## **8. Quel pooling garde seulement la valeur maximale ?**

- A. Avg Pooling
- ==B. Max Pooling==
- C. Min Pooling
- D. Median Pooling

---
## **9. Sans padding ni stride, une conv 3×3 sur une image 32×32 donne une sortie :**

- A. 32 × 32
- ==B. 30 × 30==
- C. 29 × 29
- D. 28 × 28

---
## **10. Le receptive field d’un neurone dans les couches profondes est :**

- A. plus petit
- B. le même
- ==C. plus grand==
- D. nul

---
## **11. Une activation map correspond à :**

- A. Une image augmentée
- ==B. Le résultat d’un filtre appliqué sur l’image==
- C. Une matrice d’optimisation
- D. Un batch de données

---
## **12. Quel est l’ordre typique d’un bloc CNN ?**

- A. Linear → Softmax → Pool
- ==B. Conv → ReLU → Pool==
- C. ReLU → Pool → Conv
- D. Pool → Conv → ReLU

---
## **13. Le nombre de paramètres d'une convolution dépend de : (plusieurs réponses)**

- ==A. kernel size==
- ==B. in_channels==
- ==C. out_channels==
- D. dimension de l’image (H, W)

---
## **14. Quel avantage n’est PAS lié aux convo­lu­tions ?**

- A. Réduction du nombre de paramètres
- B. Invariance par translation
- C. Extraction locale de motifs
- ==D. Nécessité d'utiliser des données textuelles==

---
## **15. Dans PyTorch, quelle classe crée une convolution ?**

- ==A. nn.Conv2d==
- B. nn.Convolution
- C. nn.Linear
- D. nn.ConvLayer

---
## **16. Une convolution 1×1 sert à :**

- A. Détecter des objets très larges
- ==B. Mélanger les canaux sans effet spatial==
- C. Ajouter du bruit
- D. Effectuer un pooling

---
## **17. Les features apprises par les premières couches d’un CNN sont souvent :**

- A. Très abstraites
- ==B. Bords, textures simples==
- C. Parties d’objets détaillées
- D. Objets complets

---
## **18. Les features des couches profondes d’un CNN sont :**

- A. Très locales
- B. Identiques à l’entrée
- ==C. Très abstraites, globales==
- D. Inutiles

---
## **19. Pourquoi le pooling réduit-il le risque d’overfitting ?**

- A. Il augmente les paramètres
- ==B. Il supprime des détails superflus==
- C. Il ajoute des poids supplémentaires
- D. Il annule les convolutions

---
## **20. Quel est le rôle de nn.MaxPool2d(2) ?**

- ==A. Diviser la résolution par 2==
- B. Doubler la résolution
- C. Multiplier les canaux par 2
- D. Ajouter du padding