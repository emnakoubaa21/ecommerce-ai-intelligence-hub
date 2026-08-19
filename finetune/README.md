# Module Fine-tuning — Spécialisation d'un LLM open-source (QLoRA)

Fine-tuning de Mistral-7B-Instruct sur un dataset Q&A généré à partir des 2255
produits scrapés, pour que le modèle adopte nativement le ton, le format et
les réflexes d'un assistant e-commerce — en complément du RAG, pas à sa place.

## Objectif et positionnement par rapport au RAG

Le RAG (module précédent) fournit au modèle les **faits exacts et à jour**
(prix, stock) à chaque question, en temps réel. Le fine-tuning, lui, modifie
durablement le **comportement** du modèle : le ton, la structure de réponse,
le vocabulaire du domaine — un travail fait une fois, à l'avance, gravé dans
les poids du modèle plutôt que répété dans chaque prompt.

**Principe important respecté ici** : on ne fine-tune jamais le modèle pour
qu'il mémorise des prix ou du stock (données qui changent) — uniquement pour
qu'il apprenne un comportement stable. Les faits précis restent la
responsabilité du RAG en production.

## Rôle de chaque fichier

### `config.py`
Réglages de génération : modèle utilisé (`mistral-small-latest`, API
gratuite), nombre de questions par produit, débit de requêtes, seuils du
split train/validation.

### `generate_qa_dataset.py`
Génère les paires question/réponse via l'API Mistral, une par produit, en
lui donnant le contexte réel du produit (prix, specs, description) pour
ancrer la génération sur des faits. Contient deux mécanismes de protection
contre les hallucinations (détaillés plus bas) : un prompt renforcé, et un
**filtre de validation automatique post-génération**.

### `audit_dataset.py`
Vérifie objectivement la qualité du dataset final : doublons, réponses
suspicieusement courtes, diversité des questions, couverture par produit —
avec un échantillon aléatoire pour relecture humaine.

### `split_dataset.py`
Divise le dataset final en train (90%) / validation (10%), et nettoie les
champs internes utilisés seulement pour l'audit.

### `kaggle_notebook/finetune_mistral_qlora.ipynb`
Notebook d'entraînement QLoRA, à exécuter sur Kaggle (GPU T4 gratuit).

### `load_finetuned_model.py`
Charge le modèle de base + l'adaptateur LoRA entraîné, pour tester ou
utiliser le modèle spécialisé (nécessite un GPU, voir limites plus bas).

## Démarche / méthodologie

### 1. Génération du dataset — un vrai processus itératif, pas un one-shot

Le dataset n'a **pas** été généré en un seul passage validé aveuglément.
Processus réel suivi :

1. **Génération par templates envisagée, puis écartée** au profit d'une
   génération par LLM (Mistral API) pour des questions plus naturelles et
   variées — au prix d'un vrai risque d'hallucination à gérer activement
2. **Premier bug trouvé** : le LLM confondait RAM et stockage (deux
   caractéristiques différentes) à cause d'une formulation ambiguë dans les
   données sources (`"RAM 2 Go Extensible jusqu'à 4Go"`) — corrigé en
   nettoyant la donnée à la source (`clean_spec_value()`), pas seulement en
   renforçant le prompt
3. **Deuxième bug trouvé, plus sournois** : une fois la confusion RAM/stockage
   réglée, le LLM a comblé le vide en **inventant une carte microSD**
   inexistante dans les données — la preuve concrète qu'un prompt, même bien
   écrit, ne garantit jamais l'absence d'hallucination
4. **Solution finale : un filtre de vérification mécanique** après chaque
   génération (`validate_qa_pair()`), indépendant de la confiance dans le
   prompt :
   - Tout chiffre cité dans la réponse doit exister dans le contexte source
   - Une liste de mots-clés à risque (carte SD, étanche, NFC, GPS,
     Bluetooth...) déclenche un rejet automatique si absents du contexte
   - Testé et validé sur le cas réel d'hallucination rencontré, avant
     d'être déployé sur l'ensemble du dataset

### 2. Audit indépendant du dataset final

Un script d'audit séparé (pas juste une relecture des logs de génération) a
vérifié objectivement : couverture par produit, doublons, longueur des
réponses, diversité des questions — avec vérification manuelle croisée d'un
cas limite (voir Résultats).

### 3. Entraînement QLoRA — debugging d'environnement réel

L'entraînement sur Kaggle a nécessité une résolution méthodique de plusieurs
incompatibilités de version entre bibliothèques (`trl`, `transformers`,
`bitsandbytes`) :
- Renommage d'API (`max_seq_length` → `max_length` dans une mise à jour de `trl`)
- Incompatibilité entre la nouvelle méthode de calcul de perte par défaut de
  `trl` (`chunked_nll`) et un modèle quantifié + LoRA
- Conflit de types numériques (`bfloat16` vs `float16`) entre le modèle de
  base et le mécanisme de "loss scaling" de l'entraînement mixte
- Lenteur anormale (ETA de 9h+) causée par une mauvaise gestion du GPU
  double (T4 x2) par la pile `transformers`/`accelerate` standard

**Décision d'ingénierie** : plutôt que de continuer à corriger un bug à la
fois sur la pile `transformers`/`peft`/`trl` brute, **pivot vers Unsloth** —
bibliothèque spécialisée dans le fine-tuning efficace sur GPU gratuit,
documentée spécifiquement pour le cas "Kaggle avec 2 GPU T4". Résultat :
passage d'une ETA de **9h+ à 1h44**, entraînement stable sans erreur.

## Bibliothèques utilisées

- **mistralai** : génération du dataset Q&A via l'API Mistral (tier gratuit)
- **unsloth** : chargement optimisé du modèle, LoRA, et accélération
  d'entraînement (2-5x plus rapide que la pile standard, gère automatiquement
  la sélection GPU sur Kaggle)
- **transformers**, **peft**, **bitsandbytes**, **trl** : socle standard
  Hugging Face pour la quantification 4-bit, les adaptateurs LoRA, et
  l'entraînement supervisé (`SFTTrainer`)
- **datasets** : chargement et manipulation du dataset JSONL

## Résultats

### Dataset généré

| Métrique | Valeur |
|---|---|
| Produits traités | 2255 |
| Paires Q&A générées (après filtre) | 5736 |
| Produits couverts | 2205/2255 (98%) |
| Doublons exacts | 236 (~4%, normal — vraies infos répétées sur variantes couleur) |
| Diversité des questions | 70% de formulations uniques |
| Split final | 5163 train / 573 validation |

**Cas d'hallucination vérifié manuellement** : une réponse mentionnant une
"prise casque 3.5mm" a été vérifiée contre les vraies données du produit —
confirmée exacte (présente dans la description source), démontrant que le
filtre ne rejette pas excessivement les réponses correctes reformulées.

### Entraînement

| Métrique | Valeur |
|---|---|
| Modèle de base | Mistral-7B-Instruct-v0.3 |
| Méthode | QLoRA (4-bit NF4 + adaptateurs LoRA, r=16) |
| Paramètres entraînés | 41,9M / 7,29 milliards (**0.58%**) |
| Matériel | GPU Kaggle T4 (gratuit) |
| Durée d'entraînement | 1h44 (969 étapes, 3 epochs) |
| Training loss (début → fin) | 1.01 → 0.52 |
| Validation loss (début → meilleur point) | 1.07 → 0.86 (atteint vers l'étape 600) |

### Interprétation

La baisse continue et saine de la training loss, combinée à une validation
loss qui baisse également (pas de divergence), confirme un apprentissage
réussi sans instabilité. Un léger signal de sur-apprentissage a été identifié
en toute fin de 3e epoch (la validation loss remonte légèrement entre les
étapes 600 et 900 pendant que la training loss continue de baisser) — signal
mineur et attendu, non bloquant, mais documenté plutôt qu'ignoré : le
checkpoint de l'epoch 2 (sauvegardé automatiquement) offrirait probablement
une généralisation légèrement meilleure si une exigence supérieure était
nécessaire.

**Test qualitatif final** : sur une question sans produit précis désigné
("un smartphone Samsung avec 8 Go de RAM"), le modèle répond dans le format
et le ton exacts attendus (assistant e-commerce, réponse directe avec prix en
DT) — preuve que le comportement visé a bien été appris. Le chiffre exact
généré n'est pas garanti factuellement exact (le modèle généralise depuis les
exemples vus), ce qui **confirme la nécessité de garder le RAG en amont** pour
les faits précis en production — le fine-tuning ne remplace pas le RAG, il
améliore la qualité de ce qui se passe après sa recherche.

## Limite connue : utilisation en production locale

Le modèle fine-tuné (7 milliards de paramètres, même quantifié en 4-bit)
nécessite plusieurs Go de VRAM pour tourner de façon fluide — non adapté à
une exécution locale sur un ordinateur sans GPU dédié. Pour une interface
utilisateur en temps réel, l'architecture recommandée reste l'API Mistral
(légère, rapide, sans prérequis matériel) branchée sur le pipeline RAG ; le
modèle fine-tuné constitue un livrable de démonstration/portfolio distinct,
utilisable depuis un environnement avec GPU (Kaggle, Colab, ou service
d'hébergement de modèles).

## Comment relancer le pipeline

```bash
cd finetune
python generate_qa_dataset.py     # nécessite MISTRAL_API_KEY, ~45-50 min pour 2255 produits
python audit_dataset.py
python split_dataset.py
```

Puis importer `kaggle_notebook/finetune_mistral_qlora.ipynb` sur Kaggle
(GPU T4 activé), suivre les instructions en tête de notebook (compte
HuggingFace, token, dataset uploadé), exécuter les cellules dans l'ordre.

Pour tester le modèle fine-tuné une fois téléchargé (sur une machine avec
GPU) :
```bash
python load_finetuned_model.py "Ta question ici"
```
