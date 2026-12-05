# Réseau multi-agent de veille scientifique

Ce projet répond à une question en recherchant des informations dans trois corpus : articles scientifiques, brevets et bibliographies. Un superviseur délègue le travail aux spécialistes, puis un rédacteur produit une note et un relecteur peut demander une correction.

## Fichiers

- `README.md` : ce guide d'installation, d'exécution et de description des composants.
- `workflow.py` : point d'entrée `run_workflow(inputs, config)`, modèles de données, appels au LLM et graphe LangGraph des agents.
- `retrieval.py` : lecture des corpus, découpage, indexation Chroma/BM25, recherche et outils remis aux spécialistes.
- `prompts.py` : prompts système du superviseur, des spécialistes, du rédacteur et du relecteur.
- `config.py` : modèle, périphérique, seed, chemins, tailles de chunks et limites d'exécution.
- `scoring.py` : extraction des citations, précision des sources et couverture des faits attendus.
- `baseline.py` : exécution répétée du dataset, calcul des scores et écriture de `baseline_results.json`.
- `evaluation.json` : questions et faits attendus utilisés par la baseline.
- `exemples.md` : exemples de questions et de réponses attendues indicatives.
- `reseau_multi_agent.puml` : diagramme UML du workflow et des dépendances.
- `requirements.txt` : dépendances Python du projet.
- `data/arxiv/` : articles PDF exploités par le spécialiste des articles.
- `data/patents/` : fichiers de brevets exploités par le spécialiste des brevets.
- `data/latex/` : fichiers BibTeX et LaTeX exploités par le spécialiste bibliographique.

## Installation

Depuis la racine du projet, crée et active un environnement virtuel, puis installe PyTorch et les dépendances :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pour utiliser un GPU NVIDIA, PyTorch doit avoir été installé avec le support CUDA correspondant au pilote de la machine. La commande dépend de la version de CUDA prise en charge : utilise le sélecteur officiel [PyTorch](https://pytorch.org/get-started/locally/), installe la commande générée dans `.venv`, puis installe le reste des dépendances avec `pip install -r requirements.txt`.

Vérifie que PyTorch voit le GPU :

```bash
python -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")'
```

Avec `device="auto"` (valeur par défaut), le workflow tente CUDA dès que `torch.cuda.is_available()` est vrai. Le LLM est chargé en précision réduite sur GPU ; si le chargement du LLM ou des index échoue par manque de mémoire CUDA, il libère la mémoire et recommence sur CPU. Avec `device="cuda"`, le GPU est forcé et le repli automatique est désactivé. Si PyTorch est une version CPU-only, ou si le pilote CUDA ne fonctionne pas, le workflow utilise le CPU.

Dans l'environnement de développement où ce README a été écrit, `torch.__version__` indique `2.15.0+cpu` et `torch.cuda.is_available()` vaut `False`. Il faut donc installer une version CUDA de PyTorch pour que ce poste utilise sa carte NVIDIA.

## Exécution

Lancer une question :

```bash
python -c 'from workflow import run_workflow; print(run_workflow("Que protège la revendication 1 du brevet EP0608223 ?"))'
```

Lancer la baseline sur tout le dataset, trois fois par question :

```bash
python baseline.py
```

Pour un essai court sur une seule question :

```bash
python baseline.py --limit 1 --repeats 1
```