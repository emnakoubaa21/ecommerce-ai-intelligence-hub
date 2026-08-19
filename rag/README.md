# Module RAG — Assistant produit avec recherche sémantique

Pipeline RAG (Retrieval-Augmented Generation) : permet de poser des questions
en langage naturel sur le catalogue produit et d'obtenir des réponses
fiables, sourcées sur les vrais produits scrapés — sans halluciner.

## Objectif

Un LLM seul ne connaît rien du catalogue Tunisianet (il n'existait pas dans
ses données d'entraînement). Le RAG comble ce manque : au moment de la
question, on **recherche** les produits pertinents dans les données réelles,
puis on les **donne au LLM** pour qu'il réponde en s'appuyant dessus, avec
prix et caractéristiques exacts.

## Rôle de chaque fichier

### `config.py`
Centralise le modèle d'embedding utilisé, les chemins des fichiers générés,
le nombre de résultats retournés par recherche (`TOP_K`), et le modèle de
génération (Mistral).

### `prepare_documents.py`
Transforme chaque ligne du CSV produits en **un texte cohérent et lisible**
(nom, catégorie, marque, prix — avec la promotion mentionnée explicitement
si applicable —, description, caractéristiques techniques). C'est ce texte,
pas les données brutes du CSV, qui sera transformé en vecteur — un modèle
d'embedding comprend mieux du texte naturel qu'un tas de colonnes
déconnectées.

### `build_index.py`
Deux étapes : (1) transforme chaque document texte en vecteur numérique
(embedding) via un modèle multilingue, (2) construit un index FAISS pour la
recherche rapide par similarité. Les embeddings sont normalisés, ce qui
permet d'utiliser un simple produit scalaire (`IndexFlatIP`) comme
équivalent de la similarité cosinus.

### `query.py`
Le pipeline de requête complet : transforme la question en vecteur (avec le
même modèle d'embedding), cherche les `TOP_K` produits les plus proches dans
FAISS, assemble leur texte en contexte, puis appelle l'API Mistral avec un
prompt système qui contraint la réponse à se baser uniquement sur ces
produits — c'est cette contrainte qui empêche le LLM d'inventer un produit
ou un prix inexistant.

## Démarche / méthodologie

1. **Choix du modèle d'embedding** : `paraphrase-multilingual-MiniLM-L12-v2`
   — multilingue (couvre le français, langue de 100% des données), léger
   (tourne sur CPU sans GPU), 384 dimensions
2. **Pas de chunking** : chaque document (un produit) est déjà court et
   auto-suffisant, largement sous la limite de longueur du modèle
   d'embedding — découper inutilement casserait des textes déjà cohérents.
   Le chunking n'est nécessaire que pour des documents longs (articles,
   avis détaillés), pas pour de courtes fiches produit
3. **Choix d'API de génération** : Mistral AI plutôt qu'une API sans niveau
   gratuit — entreprise française, bonne qualité en français (langue des
   données), tier gratuit suffisant (~1 milliard de tokens/mois)
4. **Prompt système contraignant** : la réponse doit se baser uniquement sur
   les produits fournis dans le contexte — mécanisme central qui rend le
   système fiable plutôt qu'un chatbot généraliste qui pourrait halluciner
   un prix ou un produit inexistant

## Bibliothèques utilisées

- **sentence-transformers** : transforme du texte en vecteurs (embeddings)
- **faiss-cpu** : indexation et recherche vectorielle par similarité
- **numpy** : manipulation des vecteurs en interne
- **mistralai** : appel à l'API Mistral pour la génération de réponse

## Résultats

| Métrique | Valeur |
|---|---|
| Documents indexés | 2255 |
| Dimension des vecteurs | 384 |
| Temps de calcul des embeddings | ~55s (CPU standard) |
| Modèle de génération | mistral-small-latest |

**Exemple de requête testée** : *"Quels sont les meilleurs PC portables en
promotion ?"* → FAISS retrouve 5 PC portables pertinents (scores de
similarité 0.59-0.60, cohérents — ni quasi-identiques ni hors-sujet) malgré
l'absence du mot "promotion" dans les titres de produits, preuve que la
recherche fonctionne sémantiquement et pas par simple correspondance de
mots-clés. Mistral génère ensuite une réponse citant les vrais prix et
pourcentages de réduction, sans invention.

## Interprétation des résultats

Le système fonctionne comme prévu : la séparation entre **retrieval**
(FAISS, qui trouve les bons produits par le sens, pas par mot-clé exact) et
**génération** (Mistral, qui formule une réponse naturelle à partir de ces
produits) est ce qui rend le système à la fois précis (pas d'hallucination
de prix) et flexible (comprend des questions formulées différemment du
texte source). Les scores de similarité observés (0.55-0.65 sur des
requêtes pertinentes) donnent une bonne référence pour calibrer `TOP_K` ou
détecter une requête hors-catalogue plus tard (score anormalement bas).

## Comment relancer le pipeline

```bash
cd rag
python prepare_documents.py
python build_index.py
python query.py "ta question ici"
```

Nécessite la variable d'environnement `MISTRAL_API_KEY` définie (clé
gratuite sur console.mistral.ai).
