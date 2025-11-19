## 1. Un GPU est principalement conçu pour :

- A. Exécuter un petit nombre d’opérations très complexes
- B. Exécuter un grand nombre d’opérations simples en parallèle
- C. Remplacer entièrement le CPU
- D. Stocker des données d'entraînement

---
## 2. Les CUDA cores sont :

- A. Des unités spécialisées pour le ray tracing
- B. Des unités de calcul simples effectuant une opération par cycle
- C. Des modules mémoire
- D. Des coeurs CPU miniatures

---
## 3. Un Streaming Multiprocessor (SM) contient notamment :

- A. Uniquement des RT cores
- B. Les CUDA cores et la shared memory
- C. La totalité de la global memory
- D. Le PCIe controller

---
## 4. Un warp est :

- A. Un block de 1024 threads
- B. Un groupe de 64 threads
- C. Un groupe de 32 threads exécutés ensemble
- D. Un thread unique

---
## 5. Une divergence de warp se produit quand :

- A. Plusieurs threads deviennent inactifs
- B. Les threads d’un même warp suivent des chemins d’exécution différents
- C. Le GPU manque de mémoire
- D. Le CPU n’arrive plus à alimenter le GPU

---
## 6. Dans CUDA, un kernel est :

- A. Un programme exécuté par un seul thread
- B. Une fonction exécutée en parallèle par plusieurs threads
- C. Une unité matérielle du GPU
- D. Un module de compilation

---
## 7. Quelle est la hiérarchie correcte dans CUDA ?

- A. Thread → Warp → Block → Grid
- B. Warp → Thread → Grid → Block
- C. Block → Warp → Thread → Grid
- D. Thread → Block → Warp → Grid

--
## 8. La global memory a pour caractéristique :

- A. Très faible latence
- B. Accessible par tous les threads
- C. Capacité extrêmement faible
- D. Non accessible par le CPU

---
## 9. La shared memory est :

- A. Partagée entre tous les blocks
- B. Partagée uniquement à l’intérieur d’un block
- C. Stockée dans la RAM du CPU
- D. Lente mais très grande

---
## 10. Les registres GPU sont :

- A. Des mémoires lentes accessibles par le CPU
- B. Des mémoires rapides propres à chaque thread
- C. Partagés entre tous les threads
- D. Utilisés uniquement pour le stockage temporaire CPU

---
## 11. L’ordre d’exécution typique pour un travail GPU est :

- A. CPU calcule → GPU copie vers CPU → GPU exécute
- B. GPU exécute puis transfère au CPU
- C. Transfert CPU → GPU, exécution GPU, transfert GPU → CPU
- D. Exécution directe sans transfert de données

---
## 12. CUDA ne fonctionne que sur :

- A. Tous les GPUs, AMD et NVIDIA
- B. CPU modernes
- C. GPU NVIDIA uniquement
- D. Smartphones Android

---
## 13. Quelle bibliothèque accélère les convolutions ?

- A. NumPy
- B. cuBLAS
- C. cuDNN
- D. OpenCV

---
## 14. TensorRT est principalement utilisé pour :

- A. L’entraînement des modèles
- B. L’inférence optimisée
- C. La visualisation
- D. La génération de données

---
## 15. NCCL permet :

- A. La gestion multi-CPU
- B. Les communications multi-GPU
- C. Le calcul des pertes
- D. L’optimisation du graphe

---
## 16. Dans PyTorch, pour envoyer un modèle sur GPU :

- A. model.to("cuda")
- B. model.cuda(False)
- C. model.enable_gpu()
- D. model.run_gpu()

---
## 17. Les opérations CUDA dans PyTorch sont :

- A. Toujours synchrones
- B. Toujours bloquantes
- C. Asynchrones
- D. Non parallèles

---
## 18. Le principal goulot d’étranglement entre CPU et GPU est :

- A. La vitesse du CPU
- B. Le bus PCIe
- C. Le nombre de coeurs GPU
- D. Le système de fichiers

---
## 19. Les Tensor Cores sont optimisés pour :

- A. Les opérations de tri
- B. Le produit matriciel
- C. Le stockage mémoire
- D. Le traitement des chaînes de caractères

---
## 20. Pour minimiser les copies CPU ↔ GPU dans PyTorch, il faut :

- A. Alterner CPU et GPU pendant le batch
- B. Tout déplacer sur GPU : modèle + données
- C. Laisser les données sur CPU
- D. Ne jamais utiliser .to("cuda")