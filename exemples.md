# Exemples d'utilisation

Lancer une question depuis la racine du projet :

```bash
.venv/bin/python -c 'from workflow import run_workflow; print(run_workflow("Que protège la revendication 1 du brevet EP0608223 ?"))'
```

Les réponses ci-dessous sont des références plausibles, pas des sorties garanties. Le modèle peut varier ; vérifie les citations et les faits dans le corpus.

## 1. Revendication d'un brevet

**Question**

> Que protège la revendication 1 du brevet EP0608223, et combien de revendications compte-t-il ?

**Réponse attendue, en substance**

> La revendication 1 porte sur un bandage comprenant un élément élastique recouvert d'un matériau tissé et des éléments à crochets. Le brevet comporte huit revendications. [brevet:EP0608223]

## 2. Brevets de biologie moléculaire

**Question**

> Quels brevets du corpus relèvent de la biologie moléculaire ou du génie génétique ?

**Réponse attendue, en substance**

> Le corpus comprend notamment un brevet sur l'expression de gènes chez les bacilles (EP0600893), la sélection de ribozymes (EP0600877), des séquences d'ADN de nématode utilisées pour le diagnostic (EP0668908), l'utilisation du gène de l'oxalate oxydase chez les plantes (EP0636181) et la production de xylanase (EP0600865). [brevet:EP0600893] [brevet:EP0600877] [brevet:EP0668908] [brevet:EP0636181] [brevet:EP0600865]

## 3. Comparaison article et brevet

**Question**

> Le brevet EP0615422 et la synthèse sur la mesure de la pression artérielle utilisent-ils le même principe ? Compare leur application.

**Réponse attendue, en substance**

> Les deux documents abordent le principe oscillométrique. Le brevet mesure la pression auriculaire avec un ballonnet placé près de l'oreillette gauche ; la pression moyenne est estimée lorsque l'amplitude des oscillations est maximale. La synthèse décrit l'usage d'un manchon et souligne que les algorithmes propriétaires peuvent être une source de biais. [brevet:EP0615422] [article:Blood_Pressure, p. <page à vérifier dans les résultats de recherche>]

Les identifiants de brevets sont connus ; pour l'article, remplace le marqueur de page par le numéro réellement fourni par l'agent.