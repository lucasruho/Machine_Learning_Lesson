## 1. Qu’est-ce qu’un GPU ?

Un **GPU (Graphics Processing Unit)** est un processeur spécialisé dans le calcul parallèle massif.  
Historiquement conçu pour le rendu graphique, il est devenu essentiel pour le Deep Learning.

Caractéristiques principales :

- Très grand nombre de coeurs (CUDA cores)
- Architecture massivement parallèle
- Optimisé pour des opérations vectorielles et matricielles
- Beaucoup plus performant qu’un CPU pour les tâches de DL

Exemple : GPU Turing TU102 (NVIDIA)

- 6 GPC (Graphics Processing Clusters)
- 72 SM (Streaming Multiprocessors)
- 4608 CUDA cores
- 576 Tensor Cores
- 72 RT Cores

---
## 2. Architecture d’un GPU

### 2.1 CUDA Cores

- Petites unités de calcul réalisant une opération simple par cycle.
- Exécutent les threads.

### 2.2 Streaming Multiprocessors (SM)

Chaque SM contient :

- 64 CUDA cores
- Tensor cores
- Registres
- Mémoire partagée (Shared Memory)
- Cache L1

Le SM exécute les threads groupés en _warps_.

### 2.3 Threads, Warps, Blocks, Grid

- **Thread** : unité d’exécution la plus petite
- **Warp** : groupe de 32 threads exécutés simultanément
- **Block** : groupe de threads (ex. 1 à 1024)
- **Grid** : ensemble de blocks lancés par un kernel

Règles importantes :

- Tous les threads d’un warp doivent exécuter la même instruction (sinon divergence).
- Taille max d’un block : généralement 1024 threads.
- Nombre max de blocks par dimension : 65535 en général.

---
## 3. Hétérogénéité CPU / GPU

Le système est divisé en deux parties :

- **Host** : CPU + mémoire RAM
- **Device** : GPU + mémoire GPU

Le GPU ne peut pas accéder directement à la RAM du CPU.  
Il est nécessaire de copier les données via PCIe.

Schéma typique d’exécution :

1. Copier données CPU → GPU
2. Lancement d’un kernel CUDA
3. Exécution parallèle sur le GPU
4. Copier résultats GPU → CPU

---
## 4. Introduction à CUDA

CUDA = Compute Unified Device Architecture  
Plateforme de programmation parallèle de NVIDIA.

Permet :

- De programmer en C/C++/Python de manière parallèle
- De gérer threads, blocks, grilles
- D’accéder aux bibliothèques GPU optimisées (cuDNN, cuBLAS, cuSPARSE…)

Limites :

- Exclusif aux GPU NVIDIA
- Nécessite une gestion explicite des transferts CPU ↔ GPU
- Sensible aux divergences de threads et aux accès mémoire non optimisés

---
## 5. Kernels CUDA

Un kernel CUDA est une fonction exécutée en parallèle par plusieurs threads.

Définition C++ :

`__global__ void kernelFunc(...) { ... }`

Appel :

`kernelFunc<<<numBlocks, threadsPerBlock>>>(arguments);`

Variables internes :

- `gridDim` : dimension de la grille
- `blockIdx` : index du block dans la grille
- `blockDim` : dimension du block
- `threadIdx` : index du thread dans le block

---
## 6. Organisation mémoire du GPU

Le GPU possède plusieurs types de mémoire, avec des latences différentes.

### 6.1 Registres

- Par thread
- Ultra rapides
- Capacité limitée

### 6.2 Shared Memory (mémoire partagée)

- Par block
- Très rapide
- Utile pour la coopération entre threads d’un même block

### 6.3 Global Memory

- Accessible par tous les threads
- Lente (200 à 300 cycles)
- Accessible par le CPU

### 6.4 Constant Memory

- Lecture seule
- Très utile pour les valeurs constantes

### 6.5 Texture Memory

- Spécialisée pour les accès 2D/3D

Pour optimiser :

- Minimiser les accès à la global memory
- Utiliser shared memory quand possible

---
## 7. Tensor Cores

Les Tensor Cores (NVIDIA) sont spécialisés dans la multiplication de matrices.

Avantages :

- Accélèrent considérablement le produit matriciel
- Support de FP16, INT8, INT4
- Idéal pour l’inférence et l’entraînement

---

## 8. CUDA et bibliothèques Deep Learning

NVIDIA fournit une suite optimisée :

### 8.1 cuDNN

- Optimisé pour les convolutions
- Implémentations rapides pour forward et backward
- Utilisé par PyTorch, TensorFlow…

### 8.2 cuBLAS

- Version GPU du BLAS
- Produit matriciel très optimisé

### 8.3 cuSPARSE

- Opérations pour matrices creuses

### 8.4 TensorRT

- Optimisation pour l’inférence

### 8.5 NCCL

- Communication multi-GPU (all-reduce, broadcast)

---

## 9. CUDA dans PyTorch

PyTorch utilise CUDA de manière transparente.

### 9.1 Vérification du GPU

`import torch torch.cuda.is_available()`

### 9.2 Déplacer un tensor vers GPU

`x = torch.tensor([...]).cuda() # ou x = x.to("cuda")`

### 9.3 Déplacer un modèle vers GPU

`model = model.to("cuda")`

### 9.4 Particularité

- Les opérations CUDA sont **asynchrones**
- Le GPU exécute une file de travaux

---

## 10. Règles essentielles pour exploiter le GPU

1. Toujours déplacer **modèle et données** sur le même device
2. Préférer les **batchs plus grands** sur GPU
3. Éviter les copies inutiles host ↔ device
4. Utiliser des tenseurs `pin_memory=True` pour accélérer les transferts
5. Utiliser les fonctions PyTorch optimisées :
    - convolutions
    - matmul
    - einsum
6. Utiliser AMP (Mixed Precision Training) si disponible

---

## 11. Résumé express à mémoriser

- GPU = matériel optimisé pour la parallélisation massive
- Un SM exécute des warps de 32 threads
- CUDA = API pour programmer le GPU
- Organisation : threads → warps → blocks → grid
- Mémoires : registres < shared < global (en vitesse)
- Divergence de warp = perte de performance
- cuDNN = accélération des convolutions
- PyTorch utilise CUDA automatiquement
- Transferts CPU ↔ GPU doivent être minimisés

# QCM
## 1. Un GPU est principalement conçu pour :

- A. Exécuter un petit nombre d’opérations très complexes
- ==B. Exécuter un grand nombre d’opérations simples en parallèle==
- C. Remplacer entièrement le CPU
- D. Stocker des données d'entraînement

---
## 2. Les CUDA cores sont :

- A. Des unités spécialisées pour le ray tracing
- ==B. Des unités de calcul simples effectuant une opération par cycle==
- C. Des modules mémoire
- D. Des coeurs CPU miniatures

---
## 3. Un Streaming Multiprocessor (SM) contient notamment :

- A. Uniquement des RT cores
- ==B. Les CUDA cores et la shared memory==
- C. La totalité de la global memory
- D. Le PCIe controller

---
## 4. Un warp est :

- A. Un block de 1024 threads
- B. Un groupe de 64 threads
- ==C. Un groupe de 32 threads exécutés ensemble==
- D. Un thread unique

---
## 5. Une divergence de warp se produit quand :

- A. Plusieurs threads deviennent inactifs
- ==B. Les threads d’un même warp suivent des chemins d’exécution différents==
- C. Le GPU manque de mémoire
- D. Le CPU n’arrive plus à alimenter le GPU

---
## 6. Dans CUDA, un kernel est :

- A. Un programme exécuté par un seul thread
- ==B. Une fonction exécutée en parallèle par plusieurs threads==
- C. Une unité matérielle du GPU
- D. Un module de compilation

---
## 7. Quelle est la hiérarchie correcte dans CUDA ?

- ==A. Thread → Warp → Block → Grid==
- B. Warp → Thread → Grid → Block
- C. Block → Warp → Thread → Grid
- D. Thread → Block → Warp → Grid

---
## 8. La global memory a pour caractéristique :

- A. Très faible latence
- ==B. Accessible par tous les threads==
- C. Capacité extrêmement faible
- D. Non accessible par le CPU

---
## 9. La shared memory est :

- A. Partagée entre tous les blocks
- ==B. Partagée uniquement à l’intérieur d’un block==
- C. Stockée dans la RAM du CPU
- D. Lente mais très grande

---
## 10. Les registres GPU sont :

- A. Des mémoires lentes accessibles par le CPU
- ==B. Des mémoires rapides propres à chaque thread==
- C. Partagés entre tous les threads
- D. Utilisés uniquement pour le stockage temporaire CPU

---
## 11. L’ordre d’exécution typique pour un travail GPU est :

- A. CPU calcule → GPU copie vers CPU → GPU exécute
- B. GPU exécute puis transfère au CPU
- ==C. Transfert CPU → GPU, exécution GPU, transfert GPU → CPU==
- D. Exécution directe sans transfert de données

---
## 12. CUDA ne fonctionne que sur :

- A. Tous les GPUs, AMD et NVIDIA
- B. CPU modernes
- ==C. GPU NVIDIA uniquement==
- D. Smartphones Android

---
## 13. Quelle bibliothèque accélère les convolutions ?

- A. NumPy
- B. cuBLAS
- ==C. cuDNN==
- D. OpenCV

---
## 14. TensorRT est principalement utilisé pour :

- A. L’entraînement des modèles
- ==B. L’inférence optimisée==
- C. La visualisation
- D. La génération de données

---
## 15. NCCL permet :

- A. La gestion multi-CPU
- ==B. Les communications multi-GPU==
- C. Le calcul des pertes
- D. L’optimisation du graphe

---
## 16. Dans PyTorch, pour envoyer un modèle sur GPU :

- ==A. model.to("cuda")==
- B. model.cuda(False)
- C. model.enable_gpu()
- D. model.run_gpu()

---
## 17. Les opérations CUDA dans PyTorch sont :

- A. Toujours synchrones
- B. Toujours bloquantes
- ==C. Asynchrones==
- D. Non parallèles

---
## 18. Le principal goulot d’étranglement entre CPU et GPU est :

- A. La vitesse du CPU
- ==B. Le bus PCIe==
- C. Le nombre de coeurs GPU
- D. Le système de fichiers

---
## 19. Les Tensor Cores sont optimisés pour :

- A. Les opérations de tri
- ==B. Le produit matriciel==
- C. Le stockage mémoire
- D. Le traitement des chaînes de caractères

---
## 20. Pour minimiser les copies CPU ↔ GPU dans PyTorch, il faut :

- A. Alterner CPU et GPU pendant le batch
- ==B. Tout déplacer sur GPU : modèle + données==
- C. Laisser les données sur CPU
- D. Ne jamais utiliser .to("cuda")