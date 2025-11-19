# Chapitre 1 — Introduction au Deep Learning
## 1. Qu’est-ce que le Deep Learning ?

Le **Deep Learning (DL)** est un sous-domaine du Machine Learning utilisant des **réseaux de neurones profonds** capables d’apprendre des représentations complexes.

Les raisons de son explosion récente :

- Disponibilité massive de données
- GPU très puissants
- Nouvelles architectures
- Open-source (PyTorch, TensorFlow)
- Investissement industriel massif (Google, Meta, NVIDIA)

---
## 2. Bref historique du Deep Learning

- **1957** — Perceptron (Rosenblatt)
- **1980–1990** — Backpropagation
- **2012** — AlexNet révolutionne la vision
- **2018** — Turing Award pour **Hinton, LeCun, Bengio**
- **Aujourd’hui** : LLMs, Transformers, modèles génératifs…

---
## 3. Pourquoi a-t-on besoin du Deep Learning ?

Applications majeures :

- **Computer vision**
    - Détection d’objets
    - Segmentation
    - Classification
- **NLP**
    - Traduction
    - Chatbots
    - Question answering
- **Médecine**
    - Classification d’images médicales (ex : pneumonie)
- **Génératif**
    - Images, molécules, musique
- **Autonomous driving**
- **Reinforcement learning (jeux)**
- **Vidéo en temps réel**

---
## 4. Définitions clés

### 🔹 Deep Learning
Ensemble de techniques basées sur des réseaux neuronaux profonds.
### 🔹 Réseau de neurones profond (DNN)
Empilement de couches :
- linéaires (matrices, convolutions)
- non-linéaires (ReLU, Sigmoid, Tanh)
### 🔹 Problème de "boîte noire"
Le modèle donne une décision sans explication facile → problème d’interprétabilité.

---
## 5. Avantages du Deep Learning

- Apprend automatiquement les **features**
- Marche très bien sur données non structurées (images, texte, son)
- Performances supérieures au Machine Learning classique
- Approches très flexibles
- Généralise bien avec beaucoup de données

---

## 6. Inconvénients / Défis

- Besoin de **beaucoup de données**
- Très coûteux en **GPU / énergie**
- Modèles difficiles à interpréter
- Problèmes d’entraînement :
    - vanishing gradients
    - choix des hyperparamètres
    - sensibilité à l'initialisation

---
## 7. Outils essentiels pour faire du Deep Learning

### 🖥️ Python + Notebooks

- Support universel
- Expérimentation rapide
### 🔥 PyTorch (framework utilisé)

- `torch` = Tensors
- `torch.nn` = couches neurales
- `torch.autograd` = gradients automatiques
- `torch.optim` = Adam, SGD…
- `torchvision` = datasets + modèles pré-entraînés

### ☁️ Google Colab

- GPU gratuit (T4)
- Parfait pour l’expérimentation
- Librairies déjà installées

### Autres frameworks

- TensorFlow
- Keras
- Microsoft CNTK

---
## 8. Mini-introduction à PyTorch

### Pourquoi utiliser un framework DL ?

- Optimisé GPU
- Calcul automatique des gradients
- Réutilisable, modulaire
- Beaucoup moins d’erreurs humaines

### Tensors

Structure fondamentale de PyTorch.
`import torch  x = torch.tensor([5.5, 3]) x = torch.rand(5, 3)`

---
## 9. Le Computational Graph

Un réseau de neurones est vue comme une **composition d’opérations** formant un **graphe orienté acyclique (DAG)**.

Types de nœuds :
- Entrées / sorties
- Paramètres (poids)
- Opérations intermédiaires

Il permet :

- la **forward pass**
- la **backpropagation** (calcul des gradients via autograd)

---

## 10. Résumé express (à mémoriser)

- DL = apprentissage via réseaux neuronaux profonds
- Succès grâce à données + GPU + opensource
- Nombreuses applications : vision, NLP, médecine, jeux
- Défis : explicabilité, coût GPU, tuning
- PyTorch = framework principal
- Tensor = structure de base
- Computational graph = base du calcul de gradients

# QCM 
## **1. Le Deep Learning est principalement un sous-domaine de :**

- A. L’algorithmique
- ==B. Le Machine Learning==
- C. L’informatique théorique
- D. La statistique classique

---
## **2. Pourquoi le Deep Learning a explosé après 2010 ? (plusieurs réponses possibles)**

- ==A. Plus de données disponibles==
- ==B. Progrès majeurs en puissance GPU==
- ==C. Nouvelles architectures==
- D. Disparition des méthodes statistiques
- E. Internet haut débit

---

## **3. Qui a reçu le Turing Award 2018 pour le Deep Learning ?**

- ==A. Yann LeCun, Geoffrey Hinton, Yoshua Bengio==
- B. Ian Goodfellow, Andrew Ng, Demis Hassabis
- C. Elon Musk, Sam Altman, Bill Gates
- D. LeCun, Krizhevsky, Vaswani

---

## **4. Quel domaine n’est PAS une application typique du Deep Learning ?**

- A. Vision par ordinateur
- B. NLP
- C. ==Comptabilité financière traditionnelle==
- D. Génération d’images

---
## **5. Qu’est-ce qu’un réseau neuronal profond (DNN) ?**

- ==A. Un modèle avec plus de 2 couches cachées==
- B. Un ensemble de règles logiques
- C. Un algorithme de tri avancé
- D. Une base de données d’images

---

## **6. Pourquoi dit-on que les réseaux neuronaux sont des “boîtes noires” ?**

- A. Parce qu’ils utilisent des convolutions
- B. Car ils sont lents à entraîner
- ==C. Car il est difficile d’interpréter leurs décisions==
- D. Car ils ne fonctionnent que sur GPU

---
## **7. Quel framework est utilisé dans le cours ?**

- A. TensorFlow
- ==B. PyTorch==
- C. Caffe
- D. Scikit-learn

---

## **8. Quel est l’élément fondamental de PyTorch ?**

- A. Les DataFrames
- ==B. Les tensors==
- C. Les SVM
- D. Les tables hashées

---
## **9. À quoi sert le computational graph ?**

- A. À accélérer le stockage des données
- B. À visualiser les images
- ==C. À calculer les gradients automatiquement
- D. À compresser le modèle

---

## **10. Quel ensemble d’opérations compose un réseau de neurones ?**

- ==A. Opérations matricielles + fonctions non-linéaires==
- B. Recherche binaire
- C. Tri rapide
- D. Compression zip

---
## **11. Quel outil permet d’obtenir un GPU gratuit pour entraîner un modèle ?**

- A. VS Code
- ==B. Google Colab==
- C. Android Studio
- D. SQL Server

---
## **12. Parmi ces frameworks, lequel est spécialisé dans la vision par ordinateur ?**

- ==A. torchvision==
- B. pandas
- C. numpy
- D. django

---
## **13. Le Deep Learning a une performance supérieure au ML classique principalement parce que :**

- A. Il ne nécessite aucun tuning
- ==B. Il apprend automatiquement des représentations complexes==
- C. Il utilise des règles explicites écrites par l’humain
- D. Il n’a besoin que de petites datasets

---
## **14. Le principal inconvénient du Deep Learning est :**

- A. Il n’est pas assez puissant
- ==B. Il demande beaucoup de données et de ressources GPU==
- C. Il ne fonctionne que pour les images
- D. Il ne peut pas apprendre des fonctions non-linéaires

---
## **15. Pourquoi a-t-on besoin de frameworks comme PyTorch ? (plusieurs réponses possibles)**

- ==A. Auto-différentiation==
- ==B. Optimisation GPU intégrée==
- ==C. Réutilisation de modèles==
- D. Calcul des gradients à la main
- ==E. Moins d’erreurs humaines==

---

## **16. Quel package PyTorch contient les couches de réseaux de neurones ?**

- ==A. torch.nn==
- B. torch.optim
- C. torch.utils
- D. torch.kernel

---
## **17. Que permet Google Colab ?**

- A. Héberger des sites web
- ==B. Exécuter des notebooks avec GPU==
- C. Compiler du C++
- D. Créer des jeux vidéos

---
## **18. Le Tensor dans PyTorch est comparable à :**

- A. Une variable Python simple
- B. Une liste
- ==C. Un ndarray de NumPy==
- D. Une classe d'objet

---
## **19. Exemple typique de données bien adaptées au Deep Learning :**

- ==A. Images 224×224==
- B. Une liste de 10 nombres
- C. Trois points dans un espace 2D
- D. Deux enregistrements CSV

---
## **20. Le computational graph est principalement un graphe :**

- ==A. Orienté==
- B. Cyclique
- C. Non-orienté
- D. Aléatoire