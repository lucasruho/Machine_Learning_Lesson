# **Chapitre 2 — Neural Networks, Gradient Descent, Autograd, Backpropagation**

---
## 1. Le neurone artificiel

Un **neurone artificiel** s’inspire vaguement du neurone biologique (mais la ressemblance s’arrête là).
### **Formule d’un neurone**
$$
y=f(w\cdot x+b)
$$
Où :
- $x$ = entrée
- $w$ = poids
- $b$ = biais
- $f$ = fonction d’activation

---
## 2. Le perceptron (Rosenblatt, 1957)

Modèle linéaire simple avec activation de type **Heaviside**.
### Activation Heaviside :
- Sortie = 1 si $w\cdot x+b >0$
- Sortie = 0 sinon

👉 **Limite : ne peut séparer que des données linéairement séparables.**

---
## 3. Fonctions d’activation

Utilisées pour **introduire de la non-linéarité**.
### **Sigmoid**
$$
\sigma(x) = \frac{1}{1+e^{-x}}
$$
- Historiquement populaire
- Risque de saturation → gradient petit
### **Tanh**
$$
tanh(x) \in [-1;1]
$$
- Plus centrée que sigmoid
- Peut saturer aussi
### **ReLU** (moderne)
$$
ReLU(x) = max(0,x)
$$
- Simple
- Rapide
- Évite souvent le vanishing gradient

---
## 4. Multi-Layer Perceptron (MLP)

Un réseau neuronal profond est un empilement de couches **linéaires + non-linéaires**.
### Exemple :

`Input → Linear → Activation → Linear → Activation → Output`
### Vue en graphe computationnel :
- Nœuds = opérations ou variables
- Arêtes = flux de données

---
## 5. Classification & Régression

### **Régression**
- Sortie continue
- Ex : prédiction de prix, température
### **Classification**
- Sortie catégorielle
- Utilise souvent :
    - **Softmax**
    - **Cross Entropy Loss**
### Formule du softmax :

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}​​$$

---
## 6. Fonction de perte (Loss)

Objectif de l'entraînement = minimiser une fonction de perte.
### Exemples :

- **MSE** (régression)
- **Cross Entropy** (classification)
- **NLL**, etc.

---

## 7. Gradient Descent — Descente de gradient

Méthode d’optimisation pour minimiser la perte.
### **But :**
Mettre à jour les poids dans la direction opposée du gradient.

$$θ←θ−η⋅∇_θ​J(θ)$$
### Hyperparamètres importants :

- **learning rate** $η$
- batch size
- type d'optimiseur

---

### Variantes du Gradient Descent

### **1. Batch Gradient Descent**
- Utilise _toutes_ les données
- Stable mais très lent
### **2. Stochastic Gradient Descent (SGD)**
- 1 échantillon → 1 update
- Très bruité
### **3. Mini-batch SGD (pratique moderne)**
- Compromis idéal
- Rapide + stable

---

## 8. Optimiseurs (optimizers)

Exemples :
- **SGD**
- **SGD + Momentum**
- **RMSProp**
- **Adam** (le plus utilisé en pratique)

---
## 9. Notion clé : Automatic Differentiation (Autograd)

PyTorch construit automatiquement **le graphe des opérations** pendant la forward pass.
### Propriété importante :

Tout tensor avec :
`x.requires_grad = True`
aura un gradient calculé lors du backward.
### Deux méthodes :

- `torch.autograd.grad()`
- `loss.backward()` → met à jour `.grad` des paramètres
---

## 10. Chaîne de dérivation (Chain Rule)

La backpropagation utilise la **règle de la chaîne** :
$$\frac{\partial f(g(x))}{\partial x} = \frac{\partial f}{\partial g} \cdot \frac{\partial g}{\partial x}$$
Essentiel pour propager les gradients à travers chaque couche.

---
## 11. Backpropagation

Processus en deux étapes :
###  **Forward pass**
- Calcul des activations couche par couche
- Construction du computational graph
###  **Backward pass**
- Application de la règle de la chaîne
- Propagation du gradient des couches de sortie vers l’entrée
- Accumulation dans `.grad`

 **C’est l’algorithme fondamental qui permet d’entraîner les réseaux.**
 
---
## 12. Visualisation du computational graph

Possible via la librairie `torchviz` :

`from torchviz import make_dot make_dot(model(x), params=dict(model.named_parameters()))`

 Le graphe d'autograd **n’est pas exactement la structure du réseau**, mais la structure des opérations faites sur _ces tenseurs_ !

---

## 13. Résumé express à mémoriser (QCM-ready)

- Un neurone = $w⋅x+b$ + activation
- Perceptron → modèle linéaire
- Fonctions d’activation : Sigmoid, Tanh, ReLU
- MLP = succession de couches linéaires + non-linéaires
- Classification → Softmax + CrossEntropy
- Gradient descent met à jour les poids via $−η∇$
- SGD / mini-batch = méthodes modernes
- Autograd = calcul auto. des gradients
- Backprop = application de la règle de la chaîne
- `loss.backward()` calcule tous les gradients

# QCM 
## **1. Quel est le rôle d’un neurone dans un réseau ?**

- A. Trier les données
- ==B. Calculer une combinaison linéaire suivie d’une activation
- C. Stocker des images
- D. Supprimer les données bruitées

---
## **2. Le perceptron classique utilise comme activation :**

- A. ReLU
- B. Sigmoid
- C. ==Heaviside
- D. Tanh

---
## **3. Pourquoi a-t-on besoin d’une fonction d’activation non-linéaire ?**

- A. Pour accélérer le CPU
- B. ==Pour rendre le réseau capable d’apprendre des fonctions complexes
- C. Pour réduire la taille du dataset
- D. Pour éviter l’usage du GPU

---
## **4. Quelle fonction d’activation peut souffrir de saturation ? (plusieurs réponses)**

- A. ==Sigmoid
- B. ==Tanh
- C. ReLU
- D. Leaky ReLU

---
## **5. Un MLP (multi-layer perceptron) est composé de :**

- A. Convolutions uniquement
- ==B. Couches linéaires + activations
- C. Arbres de décision
- D. Un seul neurone

---
## **6. Le softmax est principalement utilisé pour :**

- A. La régression
- ==B. La classification multi-classes
- C. La réduction de dimension
- D. La régularisation

---
## **7. La cross-entropy est une loss utilisée pour :**

- A. Régression linéaire
- ==B. Classification
- C. Clustering
- D. SVM

---
## **8. Quel est le principe du gradient descent ?**

- A. Chercher la valeur maximale du loss
- ==B. Modifier les poids dans la direction opposée au gradient
- C. Faire des tirages aléatoires de poids
- D. Ajuster uniquement les biais

---
## **9. Le learning rate (η) contrôle :**

- A. Le nombre de neurones
- ==B. La vitesse de mise à jour des poids
- C. La taille du dataset
- D. Le nombre de classes

---
## **10. Quel type de gradient descent est le plus utilisé en pratique ?**

- A. Full batch
- B. Stochastic (1 sample)
- ==C. Mini-batch
- D. Zero-batch

---
## **11. L’optimiseur Adam est :**

- ==A. Une version améliorée de SGD
- B. Un algorithme génétique
- C. Une fonction d’activation
- D. Un compilateur GPU

---
## **12. Le rôle de `requires_grad=True` dans PyTorch est :**

- A. Indiquer que le tensor doit être affiché
- ==B. Ajouter le tensor dans le computational graph
- C. Empêcher les gradients d’être calculés
- D. Libérer la mémoire GPU

---
## **13. `loss.backward()` permet :**

- A. D’effacer les gradients
- ==B. De calculer les gradients pour tous les paramètres
- C. De mettre à jour les poids automatiquement
- D. D’enregistrer le modèle sur le disque

---
## **14. L’autograd de PyTorch repose sur :**

- A. La dérivation symbolique
- B. La dérivation numérique
- ==C. La dérivation automatique (reverse-mode)==
- D. L’approximation aléatoire

---
## **15. La règle de la chaîne (Chain Rule) est utilisée pour :**

- A. Calculer les prédictions
- ==B. Propager les gradients dans un réseau profond==
- C. Charger un modèle
- D. Initialiser les tensors

---
## **16. Le computational graph est : (plusieurs réponses)**

- A. ==Un DAG (graphe acyclique orienté)==
- B. ==Le schéma des opérations effectuées==
- C. Identique à l’architecture du réseau
- D. ==Différent du réseau car dépend des opérations exécutées==

---
## **17. Que contient `torch.nn` ?**

- A. Les optimizers
- ==B. Les couches neurales (Linear, Conv, etc.)==
- C. Les datasets
- D. Les outils pour charger des images

---
## **18. Que devient le gradient lorsque les activations saturent (ex : sigmoid) ?**

- A. Il explose
- ==B. Il devient 0 (vanishing)==
- C. Il s’inverse
- D. Il oscille

---
## **19. Quel élément n’est pas un optimiser ?**

- A. Adam
- B. RMSProp
- C. SGD
==- D. Softmax==

---
## **20. Quel est l’ordre correct d’une étape d’entraînement ?**

- A. Backward → Forward → Update
- ==B. Forward → Backward → Update==
- C. Update → Forward → Backward
- D. Backward → Update → Forward