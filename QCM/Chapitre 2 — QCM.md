## **1. Quel est le rôle d’un neurone dans un réseau ?**

- A. Trier les données
- B. Calculer une combinaison linéaire suivie d’une activation
- C. Stocker des images
- D. Supprimer les données bruitées

---
## **2. Le perceptron classique utilise comme activation :**

- A. ReLU
- B. Sigmoid
- C. Heaviside
- D. Tanh

---
## **3. Pourquoi a-t-on besoin d’une fonction d’activation non-linéaire ?**

- A. Pour accélérer le CPU
- B. Pour rendre le réseau capable d’apprendre des fonctions complexes
- C. Pour réduire la taille du dataset
- D. Pour éviter l’usage du GPU

---
## **4. Quelle fonction d’activation peut souffrir de saturation ? (plusieurs réponses)**

- A. Sigmoid
- B. Tanh
- C. ReLU
- D. Leaky ReLU

---
## **5. Un MLP (multi-layer perceptron) est composé de :**

- A. Convolutions uniquement
- B. Couches linéaires + activations
- C. Arbres de décision
- D. Un seul neurone

---
## **6. Le softmax est principalement utilisé pour :**

- A. La régression
- B. La classification multi-classes
- C. La réduction de dimension
- D. La régularisation

---
## **7. La cross-entropy est une loss utilisée pour :**

- A. Régression linéaire
- B. Classification
- C. Clustering
- D. SVM

---
## **8. Quel est le principe du gradient descent ?**

- A. Chercher la valeur maximale du loss
- B. Modifier les poids dans la direction opposée au gradient
- C. Faire des tirages aléatoires de poids
- D. Ajuster uniquement les biais

---
## **9. Le learning rate (η) contrôle :**

- A. Le nombre de neurones
- B. La vitesse de mise à jour des poids
- C. La taille du dataset
- D. Le nombre de classes

---
## **10. Quel type de gradient descent est le plus utilisé en pratique ?**

- A. Full batch
- B. Stochastic (1 sample)
- C. Mini-batch
- D. Zero-batch

---
## **11. L’optimiseur Adam est :**

- A. Une version améliorée de SGD
- B. Un algorithme génétique
- C. Une fonction d’activation
- D. Un compilateur GPU

---
## **12. Le rôle de `requires_grad=True` dans PyTorch est :**

- A. Indiquer que le tensor doit être affiché
- B. Ajouter le tensor dans le computational graph
- C. Empêcher les gradients d’être calculés
- D. Libérer la mémoire GPU

---
## **13. `loss.backward()` permet :**

- A. D’effacer les gradients
- B. De calculer les gradients pour tous les paramètres
- C. De mettre à jour les poids automatiquement
- D. D’enregistrer le modèle sur le disque

---
## **14. L’autograd de PyTorch repose sur :**

- A. La dérivation symbolique
- B. La dérivation numérique
- C. La dérivation automatique (reverse-mode)
- D. L’approximation aléatoire

---
## **15. La règle de la chaîne (Chain Rule) est utilisée pour :**

- A. Calculer les prédictions
- B. Propager les gradients dans un réseau profond
- C. Charger un modèle
- D. Initialiser les tensors

---
## **16. Le computational graph est : (plusieurs réponses)**

- A. Un DAG (graphe acyclique orienté)
- B. Le schéma des opérations effectuées
- C. Identique à l’architecture du réseau
- D. Différent du réseau car dépend des opérations exécutées

---
## **17. Que contient `torch.nn` ?**

- A. Les optimizers
- B. Les couches neurales (Linear, Conv, etc.)
- C. Les datasets
- D. Les outils pour charger des images

---
## **18. Que devient le gradient lorsque les activations saturent (ex : sigmoid) ?**

- A. Il explose
- B. Il devient 0 (vanishing)
- C. Il s’inverse
- D. Il oscille

---
## **19. Quel élément n’est pas un optimiser ?**

- A. Adam
- B. RMSProp
- C. SGD
- D. Softmax

---
## **20. Quel est l’ordre correct d’une étape d’entraînement ?**

- A. Backward → Forward → Update
- B. Forward → Backward → Update
- C. Update → Forward → Backward
- D. Backward → Update → Forward