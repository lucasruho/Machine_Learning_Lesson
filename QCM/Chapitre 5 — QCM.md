## 1. Le théorème d’approximation universelle affirme que :

- A. Un réseau profond peut approximer toutes les fonctions continues.
- B. Un réseau avec une seule couche cachée peut approximer toute fonction continue (sous conditions).
- C. Les réseaux convolutionnels sont universels.
- D. Seuls les réseaux très profonds sont universels.

---
## 2. Le théorème d’approximation universelle ne dit pas :

- A. Combien de neurones sont nécessaires.
- B. Comment entraîner le réseau efficacement.
- C. Si la fonction est représentable en théorie.
- D. Comment calculer le gradient.

---
## 3. Pourquoi un réseau peu profond peut-il être inefficace pour certaines fonctions ?

- A. Il manque de mémoire GPU.
- B. Il nécessite un nombre énorme de neurones pour représenter des fonctions complexes.
- C. Il ne peut pas utiliser ReLU.
- D. Il ne peut pas être optimisé par SGD.

---
## 4. Les résultats de Telgarsky et Montúfar montrent que :

- A. La profondeur augmente linéairement l’expressivité.
- B. La profondeur augmente exponentiellement l’expressivité.
- C. La profondeur n’a aucun impact théorique.
- D. Seules les largeurs comptent.

---
## 5. Une activation ReLU crée des régions :

- A. Non linéaires uniquement.
- B. Linéaires par morceaux.
- C. Quadratiques.
- D. Périodiques.

---
## 6. Quel est l’avantage principal d’un réseau profond ?

- A. Il nécessite moins de données.
- B. Il peut représenter des fonctions avec de nombreuses oscillations.
- C. Il se passe de gradients.
- D. Il s’entraîne plus vite qu’un réseau peu profond.

---
## 7. Les réseaux peu profonds échouent souvent à approximer des fonctions :

- A. Constantes.
- B. À forte oscillation.
- C. Linéaires.
- D. Monotones.

---
## 8. Le vanishing gradient apparaît lorsque :

- A. Les dérivées de l’activation sont trop grandes.
- B. Les gradients sont multipliés par des valeurs inférieures à 1 à chaque couche.
- C. Les poids sont trop grands.
- D. On utilise uniquement ReLU.

---
## 9. Une conséquence du vanishing gradient est :

- A. Les couches proches de l’entrée n’apprennent presque rien.
- B. Les couches finales explosent.
- C. Le modèle surapprend instantanément.
- D. Le GPU plante.

---
## 10. L’exploding gradient correspond à :

- A. Des gradients très proches de zéro.
- B. Des gradients très grands causant des instabilités.
- C. Des gradients toujours négatifs.
- D. Une erreur du CPU.

---
## 11. Pourquoi les fonctions sigmoid/tanh causent-elles du vanishing gradient ?

- A. Leur dérivée est toujours égale à 1.
- B. Leur dérivée s’annule en dehors d’une région étroite.
- C. Elles ne sont pas différentiables.
- D. Elles sont trop rapides à calculer.

---
## 12. Quelle méthode moderne permet d’atténuer le vanishing gradient ?

- A. ReLU
- B. Sigmoid
- C. Linear
- D. Step function

---
## 13. Quel mécanisme aide à stabiliser les activations pendant l’entraînement ?

- A. Momentum
- B. Batch Normalization
- C. MaxPooling
- D. Dropout

---
## 14. Quelle technique améliore la propagation du gradient dans des réseaux très profonds ?

- A. Convolutions 1×1
- B. Skip connections (ResNet)
- C. Data augmentation
- D. MaxPool

---
## 15. L’initialisation Xavier/Glorot sert à :

- A. Augmenter la variance des poids.
- B. Réguler la variance des activations et des gradients.
- C. Accélérer le CPU.
- D. Réduire le nombre de paramètres.

---
## 16. Le nombre de régions linéaires représentables par un réseau ReLU :

- A. Augmente linéairement avec la profondeur.
- B. Augmente exponentiellement avec la profondeur.
- C. Reste constant.
- D. Diminue avec la profondeur.

---
## 17. L’une des raisons historiques de l’échec des réseaux profonds avant 2010 était :

- A. Manque de données
- B. Vanishing gradients
- C. Absence de GPU performants
- D. Toutes les réponses ci-dessus

---
## 18. Le vanishing gradient affecte principalement :

- A. Les couches de sortie
- B. Les couches proches de l’entrée
- C. Les couches convolutives uniquement
- D. Les réseaux récurrents uniquement

---
## 19. Quel symptôme indique typiquement un vanishing gradient ?

- A. La loss explose
- B. Les premières couches ont des gradients ≈ 0
- C. Le modèle apprend très vite au début
- D. Les poids deviennent infiniment grands

---
## 20. Quelle combinaison résume le mieux les remèdes modernes ?

- A. ReLU, Xavier/He initialization, BatchNorm, ResNet
- B. Sigmoid, petits learning rates, tanh
- C. Step function, AdaBoost
- D. Softmax, RMSProp uniquement