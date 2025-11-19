## 1. Quel est l’avantage majeur d’un GPU pour le deep learning ?

A. Sa fréquence très élevée  
==B. Son architecture massivement parallèle  ==
C. Sa compatibilité universelle  
D. Son faible coût énergétique

---

## 2. Le perceptron classique utilise comme fonction d’activation :

A. ReLU  
==B. Heaviside==  
C. Sigmoid  
D. Tanh

---

## 3. L’internal covariate shift décrit :

A. Le changement des poids pendant l’optimisation  
==B. Le changement de distribution des activations entre couches  ==
C. Une erreur due à la normalisation  
D. Une saturation des gradients

---

## 4. Le pooling permet principalement :

A. D’augmenter le nombre de paramètres  
==B. De rendre le réseau invariant à de petites translations==  
C. D’accélérer la multiplication de matrices  
D. D’ajouter des biais par canal

---

## 5. Les gradients disparaissent souvent dans les réseaux profonds à cause de :

A. Dérivées plus grandes que 1  
==B. Fonction d'activation saturante==  
C. Mauvaise normalisation des images  
D. Apprentissage non supervisé

---

## 6. Quel module PyTorch contient les couches de réseau ?

A. torch.autograd  
==B. torch.nn==  
C. torch.utils  
D. torch.math

---

## 7. Quel phénomène explique que les premières couches n’apprennent presque rien dans un réseau profond ?

A. Overfitting  
==B. Vanishing gradient  ==
C. Learning rate élevé  
D. Regularization L1 excessive

---

## 8. Une convolution 3×3 avec padding=1 et stride=1 sur une image 32×32 crée une sortie :

A. 30×30  
B. 29×29  
==C. 32×32==  
D. 28×28

---

## 9. Le Dropout est appliqué uniquement :

==A. En mode train==  
B. En mode eval  
C. Dans les convolutions  
D. Sur les paramètres du modèle

---

## 10. Quel théorème affirme que les réseaux à une seule couche cachée peuvent approximer toutes les fonctions continues ?

A. Théorème de Kolmogorov  
==B. Théorème d'approximation universelle==  
C. Théorème de Stone-Weierstrass  
D. Théorème de Glorot-He

---

## 11. Quelle technique permet un apprentissage plus stable dans les réseaux profonds ?

A. Init aléatoire uniforme  
==B. Batch Normalization==  
C. L1 Regularization  
D. Large batch uniquement

---

## 12. Un kernel 3×3 appliqué à une image RGB possède :

A. 3 poids  
B. 9 poids  
==C. 27 poids==  
D. 81 poids

---

## 13. Un warp dans CUDA contient :

A. 8 threads  
B. 16 threads  
==C. 32 threads ==
D. 64 threads

---

## 14. La fonction softmax est utilisée pour :

A. La régression  
==B. La classification multi-classes==  
C. La réduction de dimension  
D. La normalisation d’images

---

## 15. Le weight decay (L2) agit sur :

A. Les activations  
B. Les gradients  
==C. Les poids==  
D. Les biais uniquement

---

## 16. Quel est l’effet du stride dans une convolution ?

A. Modifier le nombre de canaux  
==B. Réduire ou augmenter la résolution==  
C. Ajouter des biais supplémentaires  
D. Normaliser les valeurs

---

## 17. Adam est :

A. Une fonction d’activation  
==B. Un optimiseur==  
C. Une couche convolutionnelle  
D. Une méthode de normalisation

---

## 18. L’initialisation He est adaptée aux réseaux utilisant :

A. Sigmoid  
B. Tanh  
==C. ReLU==  
D. Softmax

---

## 19. L’apprentissage profond n’a réellement explosé qu’après :

A. 1990  
B. 2005  
==C. 2012  ==
D. 2018

---

## 20. La global memory du GPU est :

A. Très rapide et limitée
==B. Lente mais grande==  
C. Inaccessible aux threads  
D. Réservée au CPU

---

## 21. Le BatchNorm applique :

A. Une normalisation par échantillon  
==B. Une normalisation par mini-batch ==
C. Une normalisation par couche finale uniquement  
D. Une normalisation uniquement en mode inference

---

## 22. Les Tensor Cores sont optimisés pour :

A. Les convolutions 1×1  
==B. Les produits matriciels ==
C. La gestion mémoire  
D. Les instructions conditionnelles

---

## 23. Le principal inconvénient de sigmoid est :

A. Non-différentiabilité  
==B. Saturation==  
C. Non-linéarité  
D. Trop rapide à calculer

---

## 24. Un CNN utilise plusieurs :

A. Couches entièrement connectées uniquement  
==B. Couches convolutionnelles, activations, pooling==  
C. Arbres de décision  
D. Régressions linéaires

---

## 25. Le vanishing gradient affecte surtout :

A. Les couches proches de la sortie  
==B. Les couches proches de l’entrée==  
C. Les couches convolutionnelles seulement  
D. Les couches de pooling

---

## 26. Quel est l’intérêt principal du partage des poids ?

A. Accélérer le CPU  
==B. Réduire les paramètres et améliorer l’invariance==  
C. Ajouter de la non-linéarité  
D. Réduire l’overfitting directement

---

## 27. Un batch trop petit conduit souvent à :

A. Gradients très stables  
==B. Gradients très bruyants ==
C. Overfitting impossible  
D. Très haute précision

---

## 28. Le computational graph sert à :

A. Dessiner les CNN  
==B. Calculer automatiquement les gradients==  
C. Stocker les poids  
D. Normaliser les activations

---

## 29. Le Dropout agit comme :

==A. Une moyenne de nombreux sous-modèles==  
B. Une augmentation du nombre de paramètres  
C. Une lenteur volontaire  
D. Une normalisation

---

## 30. Avec 64 filtres de taille 3×3×3, combien de paramètres ?

A. 64×3 = 192  
B. 64×9 = 576  
==C. 64×27 = 1728==  
D. 64×81 = 5184

---

## 31. Le GPU nécessite un transfert des données via :

A. RAM directe  
==B. PCIe==  
C. BIOS  
D. SATA

---

## 32. BatchNorm réduit :

A. L’initialisation 
==B. Le covariate shift==  
C. Le nombre de neurones  
D. Le besoin de convolutions

---

## 33. La profondeur augmente :

A. La vitesse d’entraînement  
==B. L’expressivité du modèle==  
C. Le nombre de sorties  
D. La précision des labels

---

## 34. Une initialisation trop grande provoque :

A. Vanishing gradient  
==B. Exploding gradient==  
C. Overfitting direct  
D. Amélioration de la generalisation

---

## 35. Le rôle de `.eval()` dans PyTorch est :

A. Activer dropout  
==B. Désactiver dropout et activer les statistiques fixes==  
C. Inverser les gradients  
D. Désactiver le mode GPU

---

## 36. Une image 64×64 passée dans un maxpool 2×2 devient :

A. 64×64  
==B. 32×32==  
C. 16×16  
D. 8×8

---

## 37. Un réseau très profond sans normalisation a tendance à :

A. apprendre mieux  
==B. diverger ou stagner==  
C. utiliser moins de paramètres  
D. devenir plus linéaire

---

## 38. Le learning rate règle :

A. La taille du batch  
==B. La vitesse des mises à jour ==
C. Le nombre de couches  
D. Le nombre de labels

---

## 39. Une activation ReLU a une dérivée :

A. Toujours > 1  
==B. 0 ou 1==  
C. Toujours = 0  
D. Négative

---

## 40. Le dropout est principalement utilisé pour :

A. Les réseaux très petits  
==B. Réduire l’overfitting==  
C. Accélérer le GPU  
D. Remplacer BatchNorm

---

## 41. Le rôle de cuDNN est :

A. Compiler les modèles  
==B. Accélérer les convolutions et backprop  ==
C. Visualiser le graphe  
D. Gérer la RAM

---

## 42. Quel réseau a popularisé l’entraînement profond ?

A. LeNet  
B. ResNet 
==C. AlexNet==  
D. VGG19

---

## 43. La fonction softmax produit :

A. Des valeurs négatives  
==B. Des probabilités==  
C. Une sortie binaire  
D. Une normalisation par lot

---

## 44. Une convolution 1×1 est utilisée pour :

==A. Réduire ou mélanger les canaux ==
B. Détecter les bords  
C. Normaliser les images  
D. Réduire la largeur du batch

---

## 45. L’expressivité d’un réseau ReLU augmente :

A. Quadratiquement avec le nombre de neurones  
==B. Exponentiellement avec la profondeur==  
C. De manière fixe  
D. Linéairement

---

## 46. Le backward pass utilise :

A. La règle de la somme  
==B. La règle de la chaîne==  
C. La règle du maximum  
D. La règle du produit scalaire

---

## 47. Une sigmoid sature pour :

A. x proche de 0  
==B. x très positif ou très négatif  ==
C. x = 1 uniquement  
D. Jamais

---

## 48. La shared memory est :

==A. Plus rapide que la global memory==  
B. Plus lente que la global memory  
C. Accessible par tous les blocks  
D. Située dans le CPU

---

## 49. Le rôle du bias dans un neurone est :

A. Ajouter de la non-linéarité  
==B. Déplacer l’hyperplan de décision==  
C. Normaliser les poids  
D. Améliorer le GPU

---

## 50. Le forward pass calcule :

A. Les gradients  
==B. Les activations==  
C. Les poids futurs  
D. Le learning rate

---

## 51. La normalisation de BatchNorm inclut :

==A. gamma et beta (paramètres apprenables)==  
B. Seulement la moyenne  
C. Seulement la variance  
D. Aucun paramètre

---

## 52. Le principal objectif du weight decay est :

==A. Réduire la capacité du modèle==  
B. Accélérer l’entraînement  
C. Réduire la variance du dataset  
D. Stabiliser les gradients

---

## 53. Quel problème BatchNorm résout-il partiellement ?

A. Exploding gradient  
==B. Vanishing gradient==  
C. Dropout inefficace  
D. Manque d’époques

---

## 54. Le ReLU atténue le vanishing gradient grâce à :

==A. Une dérivée constante pour x>0==  
B. Une dérivée toujours négative  
C. Une dérivée nulle partout  
D. Sa symétrie

---

## 55. La convolution agit comme :

==A. Un produit matriciel local==  
B. Une normalisation  
C. Un classifieur  
D. Un dropout spatial

---

## 56. Le GPU gère mal :

A. Les opérations parallèles  
==B. Les branchements conditionnels==  
C. Le produit matriciel  
D. Les convolutions

---

## 57. L'étape finale pour mettre à jour les poids est faite par :

A. Autograd  
==B. L’optimiseur==  
C. Le GPU  
D. La loss

---

## 58. L’avantage principal du mini-batch SGD est :

A. Très peu de bruit  
==B. Compromis entre bruit et vitesse==  
C. Identique au full batch  
D. Pas besoin de GPU

---

## 59. Dropout est souvent appliqué :

A. Avant les convolutions  
==B. Dans les fully connected==  
C. Sur la première couche seulement  
D. Sur le batch

---

## 60. BatchNorm en mode eval utilise :

A. Les stats du batch  
==B. Les moyennes globales accumulées==  
C. Un dropout interne  
D. Une moyenne mobile aléatoire