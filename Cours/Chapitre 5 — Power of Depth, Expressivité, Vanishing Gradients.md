## 1. Introduction

Objectifs du chapitre :

- Comprendre pourquoi augmenter la profondeur améliore la capacité d’un réseau.
- Étudier les limites théoriques des MLPs peu profonds.
- Voir pourquoi l’entraînement des réseaux profonds était difficile avant 2010.
- Expliquer le phénomène du vanishing (et exploding) gradient.

---
# 2. Universal Approximation Theorem

Le théorème d’approximation universelle dit :

Un réseau à **une seule couche cachée** avec activation non-polynomiale (ex : ReLU, Sigmoid) peut approximer **toute fonction continue** sur un compact.

Points importants :

- Théorème d’existence, pas de construction.
- Ne dit rien sur :
    - comment choisir le nombre de neurones,
    - comment entraîner efficacement,
    - la capacité d’optimisation via SGD,
    - les ressources nécessaires (RAM, temps),
    - l’évitement de l’overfitting.

Même si un réseau peut approximer une fonction, il peut échouer lors de :

- l’optimisation (SGD n’y arrive pas),
- la généralisation (sur-apprentissage).

---
# 3. Limites des réseaux peu profonds

Un réseau à une seule couche cachée peut approximer n’importe quoi en théorie, mais :

1. Il peut être nécessaire d’avoir un **nombre gigantesque de neurones** pour représenter certaines fonctions.
2. Certaines fonctions oscillantes demandent une structure profonde pour être représentées efficacement.

Exemple : Fonctions "triangle wave", "sawtooth", oscillations rapides.

---
# 4. Expressivité des réseaux profonds

Les travaux de Montúfar, Telgarsky et autres montrent :

- La profondeur augmente **exponentiellement** le nombre de régions linéaires qu’un réseau ReLU peut représenter.
- Un réseau profond peut représenter des fonctions très oscillantes.
- Un réseau peu profond doit utiliser **énormément de neurones** pour atteindre la même expressivité.

Résultats-clés :

1. Les réseaux ReLU découpent l’espace d’entrée en régions polyédriques.
2. Profondeur = plus de découpages = représentation plus complexe.
3. Certains problèmes sont impossible à approximer efficacement avec un réseau peu profond.

Conclusion :  
La **profondeur est essentielle** pour une bonne efficacité représentative, pas seulement le nombre total de paramètres.

---
# 5. Illustration : Fonctions oscillantes

Les réseaux profonds :

- Peuvent approximer des fonctions oscillantes avec peu de paramètres.
- Apprennent des hiérarchies de motifs (simples → complexes).

Les réseaux peu profonds :

- N'arrivent pas à capturer des motifs très fréquents sans explosion du nombre de neurones.

Ce résultat est fondamental pour justifier les architectures modernes (ResNet, Transformers).

---
# 6. Problème de la profondeur : Vanishing Gradients

Avant 2010, entraîner des réseaux profonds était extrêmement compliqué.

Pourquoi ?

Durant la backpropagation, à chaque couche, le gradient est multiplié par :

- la dérivée de l’activation (souvent < 1),
- les poids,
- d'autres facteurs liés à la structure du réseau.

Conséquence :

- Dans les couches proches de l’entrée, le gradient devient presque 0.
- L’apprentissage y est quasiment impossible.

Ce phénomène s’appelle :  
**vanishing gradient**.

Symétriquement, si les gradients explosent :  
**exploding gradient**  
→ instabilités, NaN, divergence.

---
## 7. Causes principales du vanishing gradient

1. Fonctions d’activation saturantes (sigmoid, tanh)
    - dérivées proches de 0 en dehors d’une zone réduite.
2. Multiplication répétée de petites dérivées
    - produit de valeurs <1 → décroissance exponentielle.
3. Mauvaises initialisations de poids
    - distributions trop grandes ou trop petites.
4. Réseaux très profonds sans mécanismes de régulation.

---
## 8. Conséquences du vanishing gradient

- Les premières couches n’apprennent presque rien.
- Le réseau se comporte comme un modèle peu profond.
- Très lent à entraîner.
- Risques de surapprentissage dans les couches finales seulement.

---
## 9. Solutions historiques au vanishing gradient

Plusieurs techniques ont permis le renouveau du Deep Learning moderne (après 2012) :
### 9.1 ReLU

- Dérivée constante (1 pour x>0).
- Evite la saturation.
- Rend le gradient plus stable.

### 9.2 Initialisations adaptées

- Xavier (Glorot)
- He initialization  
    Objectif : contrôler la variance des activations et gradients.

### 9.3 Batch Normalization

- Stabilise la distribution des activations.
- Rend le réseau moins sensible à l'initialisation.
- Accélère la convergence.

### 9.4 Architectures résiduelles (ResNet)

- Utilisent des skip connections.
- Facilitent la propagation du gradient.

---

## 10. Effet de la profondeur sur le gradient (résultats expérimentaux)

- Les gradients mesurés dans les couches proches de l’entrée sont proches de 0.
- Les activations deviennent trop petites ou trop grandes → instabilité.

Observations classiques :

- Histograms des gradients qui s’aplatissent vers zéro.
- Perte d’apprentissage dans les couches basses.

---

# 11. Résumé essentiel

- La profondeur augmente drastiquement l’expressivité.
- Certaines fonctions ne peuvent pas être apprises efficacement par des réseaux peu profonds.
- Avant 2010, l’entraînement profond était presque impossible à cause du vanishing gradient.
- Le vanishing gradient vient des répétitions de dérivées faibles.
- Les clés du succès moderne : ReLU, initialisation, BatchNorm, architectures résiduelles.

# QCM
## 1. Le théorème d’approximation universelle affirme que :

- A. Un réseau profond peut approximer toutes les fonctions continues.
- ==B. Un réseau avec une seule couche cachée peut approximer toute fonction continue (sous conditions).==
- C. Les réseaux convolutionnels sont universels.
- D. Seuls les réseaux très profonds sont universels.

---
## 2. Le théorème d’approximation universelle ne dit pas :

- ==A. Combien de neurones sont nécessaires.==
- ==B. Comment entraîner le réseau efficacement.==
- C. Si la fonction est représentable en théorie.
- D. Comment calculer le gradient.

---
## 3. Pourquoi un réseau peu profond peut-il être inefficace pour certaines fonctions ?

- A. Il manque de mémoire GPU.
- ==B. Il nécessite un nombre énorme de neurones pour représenter des fonctions complexes.==
- C. Il ne peut pas utiliser ReLU.
- D. Il ne peut pas être optimisé par SGD.

---
## 4. Les résultats de Telgarsky et Montúfar montrent que :

- A. La profondeur augmente linéairement l’expressivité.
- ==B. La profondeur augmente exponentiellement l’expressivité.==
- C. La profondeur n’a aucun impact théorique.
- D. Seules les largeurs comptent.

---
## 5. Une activation ReLU crée des régions :

- A. Non linéaires uniquement.
- ==B. Linéaires par morceaux.==
- C. Quadratiques.
- D. Périodiques.

---
## 6. Quel est l’avantage principal d’un réseau profond ?

- A. Il nécessite moins de données.
- ==B. Il peut représenter des fonctions avec de nombreuses oscillations.==
- C. Il se passe de gradients.
- D. Il s’entraîne plus vite qu’un réseau peu profond.

---
## 7. Les réseaux peu profonds échouent souvent à approximer des fonctions :

- A. Constantes.
- ==B. À forte oscillation.==
- C. Linéaires.
- D. Monotones.

---
## 8. Le vanishing gradient apparaît lorsque :

- A. Les dérivées de l’activation sont trop grandes.
- ==B. Les gradients sont multipliés par des valeurs inférieures à 1 à chaque couche.==
- C. Les poids sont trop grands.
- D. On utilise uniquement ReLU.

---
## 9. Une conséquence du vanishing gradient est :

- ==A. Les couches proches de l’entrée n’apprennent presque rien.==
- B. Les couches finales explosent.
- C. Le modèle surapprend instantanément.
- D. Le GPU plante.

---
## 10. L’exploding gradient correspond à :

- A. Des gradients très proches de zéro.
- ==B. Des gradients très grands causant des instabilités.==
- C. Des gradients toujours négatifs.
- D. Une erreur du CPU.

---
## 11. Pourquoi les fonctions sigmoid/tanh causent-elles du vanishing gradient ?

- A. Leur dérivée est toujours égale à 1.
- ==B. Leur dérivée s’annule en dehors d’une région étroite.==
- C. Elles ne sont pas différentiables.
- D. Elles sont trop rapides à calculer.

---
## 12. Quelle méthode moderne permet d’atténuer le vanishing gradient ?

- ==A. ReLU==
- B. Sigmoid
- C. Linear
- D. Step function

---
## 13. Quel mécanisme aide à stabiliser les activations pendant l’entraînement ?

- A. Momentum
- ==B. Batch Normalization==
- C. MaxPooling
- D. Dropout

---
## 14. Quelle technique améliore la propagation du gradient dans des réseaux très profonds ?

- A. Convolutions 1×1
- ==B. Skip connections (ResNet)==
- C. Data augmentation
- D. MaxPool

---
## 15. L’initialisation Xavier/Glorot sert à :

- A. Augmenter la variance des poids.
- ==B. Réguler la variance des activations et des gradients.==
- C. Accélérer le CPU.
- D. Réduire le nombre de paramètres.

---
## 16. Le nombre de régions linéaires représentables par un réseau ReLU :

- A. Augmente linéairement avec la profondeur.
- ==B. Augmente exponentiellement avec la profondeur.==
- C. Reste constant.
- D. Diminue avec la profondeur.

---
## 17. L’une des raisons historiques de l’échec des réseaux profonds avant 2010 était :

- A. Manque de données
- B. Vanishing gradients
- C. Absence de GPU performants
- ==D. Toutes les réponses ci-dessus==

---
## 18. Le vanishing gradient affecte principalement :

- A. Les couches de sortie
- ==B. Les couches proches de l’entrée==
- C. Les couches convolutives uniquement
- D. Les réseaux récurrents uniquement

---
## 19. Quel symptôme indique typiquement un vanishing gradient ?

- A. La loss explose
- ==B. Les premières couches ont des gradients ≈ 0==
- C. Le modèle apprend très vite au début
- D. Les poids deviennent infiniment grands

---
## 20. Quelle combinaison résume le mieux les remèdes modernes ?

- ==A. ReLU, Xavier/He initialization, BatchNorm, ResNet==
- B. Sigmoid, petits learning rates, tanh
- C. Step function, AdaBoost
- D. Softmax, RMSProp uniquement