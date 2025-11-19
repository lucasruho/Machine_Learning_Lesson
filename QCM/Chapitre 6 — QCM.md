## 1. Pourquoi l’initialisation des poids est-elle importante ?

- A. Pour accélérer la compilation
- B. Pour éviter les gradients qui explosent ou disparaissent
- C. Pour augmenter le nombre de paramètres
- D. Pour empêcher l’utilisation du GPU

---
## 2. L’objectif de l’initialisation Xavier (Glorot) est :

- A. Augmenter la variance des activations
- B. Conserver une variance stable des activations à travers les couches
- C. Rendre les poids uniquement positifs
- D. Empêcher l’utilisation de ReLU

---
## 3. L’initialisation He est particulièrement adaptée pour :

- A. Les réseaux utilisant la sigmoid
- B. Les réseaux utilisant tanh
- C. Les réseaux utilisant ReLU
- D. Les réseaux convolutionnels avec sigmoid

---
## 4. La régularisation L2 (weight decay) a pour effet :

- A. Augmenter l’overfitting
- B. Encourager des poids plus petits
- C. Supprimer des neurones aléatoirement
- D. Remplacer BatchNorm

---
## 5. Quelle méthode ne fait PAS partie des techniques de régularisation ?

- A. Dropout
- B. Early stopping
- C. Data augmentation
- D. Batch normalization (strictement parlant)

---
## 6. L2 regularization ajoute à la loss :

- A. La somme des poids
- B. La somme des poids au carré
- C. La somme des activations
- D. Le gradient absolu

---
## 7. Le principe du Dropout consiste à :

- A. Trouver automatiquement les meilleurs poids
- B. Supprimer aléatoirement des neurones pendant l’entraînement
- C. Normaliser les activations
- D. Réduire le learning rate automatiquement

---
## 8. Pendant l’inférence (mode eval), Dropout :

- A. Continue de supprimer des neurones
- B. Désactive complètement le réseau
- C. Est désactivé et toutes les unités sont utilisées
- D. Double le nombre de neurones

---
## 9. Dropout agit comme :

- A. Une moyenne d’un grand ensemble de modèles
- B. Une augmentation des gradients
- C. Une normalisation spatiale
- D. Un remplacement de BatchNorm

---
## 10. L’Internal Covariate Shift décrit :

- A. La perte d’information dans les CNN
- B. Le changement de distribution des activations dans les couches internes
- C. Un bug lié aux GPUs
- D. Un problème de collecte de données

---
## 11. Batch Normalization applique :

- A. Une normalisation par batch puis un réapprentissage via gamma et beta
- B. Une suppression de neurones
- C. Une initialisation aléatoire des poids
- D. Une division fixe par la variance globale

---
## 12. BatchNorm permet généralement :

- A. D'utiliser des learning rates plus élevés
- B. De remplacer l’optimiseur
- C. De supprimer les convolutions
- D. De réduire la taille du modèle

---
## 13. La normalisation BatchNorm est appliquée :

- A. Sur chaque batch, séparément
- B. Sur l’ensemble du dataset à chaque étape
- C. Sur une seule couche finale
- D. Uniquement sur les biais

---
## 14. En mode inference, BatchNorm utilise :

- A. Les statistiques du batch courant
- B. Les moyennes et variances accumulées pendant l’entraînement
- C. Un calcul aléatoire
- D. Une estimation via Dropout

---
## 15. Quel est l’impact de BN sur le vanishing gradient ?

- A. Aucun
- B. Le rend plus fort
- C. Le réduit en stabilisant les activations
- D. Le supprime complètement

---
## 16. Dropout est en général appliqué :

- A. Avant les convolutions
- B. En sortie des couches fully connected
- C. Au tout début du réseau
- D. Sur les gradients

---
## 17. BatchNorm est typiquement placé :

- A. Après l’activation
- B. Avant l’activation
- C. Dans n’importe quel ordre
- D. Après Dropout

---
## 18. Quelle combinaison aide le plus à entraîner des réseaux très profonds ?

- A. Sigmoid + Dropout
- B. Step function + Xavier
- C. ReLU + He initialization + BatchNorm
- D. Dropout seulement

---
## 19. Quels problèmes Dropout permet-il d’atténuer ?

- A. Overfitting
- B. Vanishing gradient
- C. Manque de données
- D. Mauvaise initialisation

---
## 20. Dans PyTorch, utiliser un dropout implique obligatoirement de :

- A. Appeler `.train()` pour activer Dropout
- B. Appeler `.eval()` pour activer Dropout
- C. Utiliser un optimiseur spécifique
- D. Déclarer manuellement les masques