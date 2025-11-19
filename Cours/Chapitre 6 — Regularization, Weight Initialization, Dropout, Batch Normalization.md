## 1. Introduction au Chapitre

Objectifs :

- Comprendre le rôle de l’initialisation des poids dans la stabilité de l’entraînement
- Maîtriser les techniques classiques de régularisation
- Savoir comment Dropout fonctionne réellement
- Comprendre l’impact de Batch Normalization
- Savoir pourquoi ces techniques permettent d’entraîner des réseaux plus profonds

---
# 2. Weight Initialization (Initialisation des poids)

### Pourquoi l’initialisation est cruciale ?

Une mauvaise initialisation conduit à :

- explosion des activations
- vanishing gradients
- difficulté à casser la symétrie
- apprentissage très lent

Principes :

- Poids doivent être suffisamment petits pour éviter l’explosion
- Poids doivent contenir une variance contrôlée pour éviter la saturation
- Mélange de valeurs positives et négatives pour éviter l’effet “toutes les activations identiques”

---
## 2.1 Initialisation Xavier / Glorot

Proposée par Glorot & Bengio (2010)

Objectif :  
Maintenir la variance des activations à travers les couches.

Formule (cas tanh ou sigmoid) :
$$W \sim U\left[-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}, +\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right]$$
Utilisée dans :

- MLP
- Réseaux peu profonds

---
## 2.2 Initialisation He (pour ReLU)

Objectif :  
Adapter l’init au comportement asymétrique de ReLU.

Formule :
$$W \sim \mathcal{N}\left(0, \frac{2}{n_{\text{in}}}\right)$$

Utilisée dans :

- CNN modernes
- Réseaux profonds utilisant ReLU

---
# 3. Régularisation classique

La régularisation contrôle la capacité du réseau pour éviter l’overfitting.

### Méthodes courantes :

1. Weight decay (L2)
2. Dropout
3. Early stopping
4. Data augmentation (vision)
5. BatchNorm (effet indirect)

---
## 3.1 L2 regularization (Weight Decay)

On ajoute un terme dans la loss :

$$L = L_{\text{data}} + \lambda \|W\|^2$$

Effets :

- Encourage des poids petits
- Réduit la complexité du modèle
- Améliore la généralisation

Implémentation dans PyTorch :

`torch.optim.Adam(..., weight_decay=1e-4)`

---
## 3.2 Early Stopping

Idée :

- Surveille la validation loss
- Arrête quand elle cesse de s’améliorer

Raison :

- Trop d’epochs → surapprentissage
- Early stopping stoppe le modèle au bon moment

---
# 4. Dropout

Proposé par Srivastava et al. (2014)

### 4.1 Principe

Pendant l’entraînement :  
On supprime aléatoirement certains neurones avec une probabilité p.  
Ils ne contribuent ni à la forward pass, ni au backward pass.

Pendant l’inférence :  
Tous les neurones sont utilisés.

### Objectifs :

- Réduire la co-adaptation entre neurones
- Encourager des représentations robustes
- Réduire l’overfitting
- Simuler un ensemble de modèles (2^N sous-modèles)

---
## 4.2 Dropout mathematiquement

Si un neurone est activé avec probabilité q = 1 − p, alors :  
sortie = neurone / q  
Cette mise à l’échelle conserve l’espérance de l’activation.

Exemple PyTorch :

`nn.Dropout(p=0.5)`

---
## 4.3 Train vs Eval

En mode `train()` :

- Masques aléatoires appliqués  
    En mode `eval()` :
- Pas de masques
- Les activations sont rescalées automatiquement

---
# 5. Batch Normalization (BN)

Proposé par Ioffe & Szegedy (2015)

### 5.1 Problème ciblé : Internal Covariate Shift

Les distributions des activations changent pendant l’entraînement → difficultés pour optimiser.
BN corrige les activations dans chaque mini-batch :
$$\hat{x} = \frac{x - \mu_B}{\sigma_B}​​$$

Puis applique une transformation apprenable :
$$y = \gamma \hat{x} + \beta$$

---
## 5.2 Effets de BatchNorm

BN stabilise :

- la distribution des activations
- le gradient
- la vitesse d’apprentissage

Avantages :

- Permet d’utiliser des learning rates plus élevés
- Rend l’entraînement plus stable
- Réduit la dépendance à une bonne initialisation
- Améliore la généralisation
- Réduit partiellement le vanishing gradient

---
## 5.3 Train vs Test

Mode `train()` :

- calcul des moyennes/variances dans le batch

Mode `eval()` :

- utilisation des moyennes/variances globales accumulées

---
# 6. Combinaison Dropout + BatchNorm

Remarques :

- BN doit en général être placée **avant** l’activation dans les versions modernes.
- Dropout est appliqué après les activations, souvent dans la partie fully connected.

Utilisation typique :

- BN dans les architectures profondes (CNN, MLP très profonds)
- Dropout dans les MLP ou les têtes de classification (Dense layers)

---
# 7. Regularization et profondeur

Pour entraîner des réseaux très profonds :

- Initialiser correctement (He, Xavier)
- Utiliser ReLU ou variantes
- Utiliser BatchNorm
- Utiliser Dropout si nécessaire
- Régulariser via L2 / weight decay

Ces techniques ont permis l’avènement des réseaux modernes (VGG, ResNet).

---

# 8. Résumé essentiel

- Weight initialization : indispensable pour éviter vanishing/exploding
- Xavier = sigmoid/tanh, He = ReLU
- L2 regularization = réduit les poids, limite l’overfitting
- Dropout = supprime des neurones aléatoirement pendant train
- BN = normalise activations, stabilise l’entraînement
- BN et Dropout doivent être utilisés dans des contextes différents
- Ces techniques sont cruciales pour entraîner des réseaux très profonds

# QCM 

## 1. Pourquoi l’initialisation des poids est-elle importante ?

- A. Pour accélérer la compilation
- ==B. Pour éviter les gradients qui explosent ou disparaissent==
- C. Pour augmenter le nombre de paramètres
- D. Pour empêcher l’utilisation du GPU

---
## 2. L’objectif de l’initialisation Xavier (Glorot) est :

- A. Augmenter la variance des activations
- ==B. Conserver une variance stable des activations à travers les couches==
- C. Rendre les poids uniquement positifs
- D. Empêcher l’utilisation de ReLU

---
## 3. L’initialisation He est particulièrement adaptée pour :

- A. Les réseaux utilisant la sigmoid
- B. Les réseaux utilisant tanh
- ==C. Les réseaux utilisant ReLU==
- D. Les réseaux convolutionnels avec sigmoid

---
## 4. La régularisation L2 (weight decay) a pour effet :

- A. Augmenter l’overfitting
- ==B. Encourager des poids plus petits==
- C. Supprimer des neurones aléatoirement
- D. Remplacer BatchNorm

---
## 5. Quelle méthode ne fait PAS partie des techniques de régularisation ?

- A. Dropout
- B. Early stopping
- C. Data augmentation
- ==D. Batch normalization (strictement parlant)==

---
## 6. L2 regularization ajoute à la loss :

- A. La somme des poids
- ==B. La somme des poids au carré==
- C. La somme des activations
- D. Le gradient absolu

---
## 7. Le principe du Dropout consiste à :

- A. Trouver automatiquement les meilleurs poids
- ==B. Supprimer aléatoirement des neurones pendant l’entraînement==
- C. Normaliser les activations
- D. Réduire le learning rate automatiquement

---
## 8. Pendant l’inférence (mode eval), Dropout :

- A. Continue de supprimer des neurones
- B. Désactive complètement le réseau
- ==C. Est désactivé et toutes les unités sont utilisées==
- D. Double le nombre de neurones

---
## 9. Dropout agit comme :

- ==A. Une moyenne d’un grand ensemble de modèles==
- B. Une augmentation des gradients
- C. Une normalisation spatiale
- D. Un remplacement de BatchNorm

---
## 10. L’Internal Covariate Shift décrit :

- A. La perte d’information dans les CNN
- ==B. Le changement de distribution des activations dans les couches internes==
- C. Un bug lié aux GPUs
- D. Un problème de collecte de données

---
## 11. Batch Normalization applique :

- ==A. Une normalisation par batch puis un réapprentissage via gamma et beta==
- B. Une suppression de neurones
- C. Une initialisation aléatoire des poids
- D. Une division fixe par la variance globale

---
## 12. BatchNorm permet généralement :

- ==A. D'utiliser des learning rates plus élevés==
- B. De remplacer l’optimiseur
- C. De supprimer les convolutions
- D. De réduire la taille du modèle

---
## 13. La normalisation BatchNorm est appliquée :

- ==A. Sur chaque batch, séparément==
- B. Sur l’ensemble du dataset à chaque étape
- C. Sur une seule couche finale
- D. Uniquement sur les biais

---
## 14. En mode inference, BatchNorm utilise :

- A. Les statistiques du batch courant
- ==B. Les moyennes et variances accumulées pendant l’entraînement==
- C. Un calcul aléatoire
- D. Une estimation via Dropout

---
## 15. Quel est l’impact de BN sur le vanishing gradient ?

- A. Aucun
- B. Le rend plus fort
- ==C. Le réduit en stabilisant les activations==
- D. Le supprime complètement

---
## 16. Dropout est en général appliqué :

- A. Avant les convolutions
- ==B. En sortie des couches fully connected==
- C. Au tout début du réseau
- D. Sur les gradients

---
## 17. BatchNorm est typiquement placé :

- A. Après l’activation
- ==B. Avant l’activation==
- C. Dans n’importe quel ordre
- D. Après Dropout

---
## 18. Quelle combinaison aide le plus à entraîner des réseaux très profonds ?

- A. Sigmoid + Dropout
- B. Step function + Xavier
- ==C. ReLU + He initialization + BatchNorm==
- D. Dropout seulement

---
## 19. Quels problèmes Dropout permet-il d’atténuer ?

- ==A. Overfitting==
- B. Vanishing gradient
- C. Manque de données
- D. Mauvaise initialisation

---
## 20. Dans PyTorch, utiliser un dropout implique obligatoirement de :

- ==A. Appeler `.train()` pour activer Dropout==
- B. Appeler `.eval()` pour activer Dropout
- C. Utiliser un optimiseur spécifique
- D. Déclarer manuellement les masques