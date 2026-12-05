"""Chargement des corpus, indexation et outils de recherche des spécialistes."""

import difflib
import html
import re
from collections import Counter
from pathlib import Path

import chromadb
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import Config


def tokenize(text):
    """Découpe le texte en termes normalisés pour la recherche BM25."""
    return re.findall(r"\w+", str(text).lower())


def load_pages(path):
    """Extrait le texte d'un PDF et conserve son identifiant et ses numéros de page."""
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", page.extract_text() or "")
        pages.append({"source": path.stem, "page": number, "text": re.sub(r"\s+", " ", text).strip()})
    return pages


def chunk_text(text, size, overlap):
    """Découpe un texte par mots en conservant le chevauchement demandé."""
    chunks, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            while current and (len(" ".join(current)) > overlap or len(" ".join(current + [word])) > size):
                current.pop(0)
        current.append(word)
    return chunks + ([" ".join(current)] if current else [])


def strip_tags(text):
    """Retire le HTML et normalise le texte des brevets."""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def load_patent(path):
    """Charge les métadonnées, la description et les revendications d'un brevet."""
    patent = {"id": None, "date": None, "title": path.stem, "description": "", "claims": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        _, number, _, date, _, kind, _, text = parts[:8]
        patent["id"], patent["date"] = f"EP{number}", date
        if kind == "TITLE":
            patent["title"] = text.strip()
        elif kind == "DESCR":
            patent["description"] += strip_tags(text)
        elif kind == "CLAIM":
            patent["claims"] += [strip_tags(claim) for claim in re.findall(r"<claim-text>(.*?)</claim>", text, re.DOTALL)]
    return patent


def clean_latex(text):
    """Supprime les commandes et délimiteurs LaTeX usuels d'une valeur BibTeX."""
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[{}~\\$]", " ", text)).strip()


def bib_field(body, name):
    """Extrait puis nettoie un champ d'une entrée BibTeX."""
    match = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", body + "\n", re.IGNORECASE | re.DOTALL)
    return clean_latex(match.group(1)) if match else ""


def load_bibliography(bib_path, find_article):
    """Charge les références BibTeX et compte leurs citations dans le fichier LaTeX associé."""
    article = find_article(bib_path.stem)
    tex_path = bib_path.with_suffix(".tex")
    tex = tex_path.read_text(encoding="utf-8", errors="ignore") if tex_path.exists() else ""
    cited = Counter(
        key.strip()
        for keys in re.findall(r"\\\w*cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex)
        for key in keys.split(",")
    )
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries = []
    pattern = r"^[ \t]*@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=^[ \t]*@\w+\s*\{|\Z)"
    for match in re.finditer(pattern, text, re.MULTILINE | re.DOTALL):
        kind, key, body = match.groups()
        if kind.lower() in {"string", "comment", "preamble"}:
            continue
        year = bib_field(body, "year") or next(iter(re.findall(r"\b(19\d\d|20\d\d)\b", body)[-1:]), "")
        entries.append({
            "article": article,
            "key": key,
            "title": bib_field(body, "title"),
            "author": bib_field(body, "author"),
            "year": int(year[:4]) if year[:4].isdigit() else None,
            "cited": cited.get(key, 0),
        })
    return entries


class KnowledgeBase:
    """Fournit aux spécialistes les index et outils des trois corpus."""

    def __init__(self, config: Config, device: str):
        self.config = config
        self.device = device
        self.embedder = SentenceTransformer(config.embedding_model, device=device)
        self.reranker = CrossEncoder(config.reranker_model, device=device)
        self.chroma = chromadb.EphemeralClient()
        self._load_corpora()

    def _load_corpora(self):
        """Charge les articles, brevets et bibliographies puis construit leurs index."""
        data_dir = Path(self.config.data_dir)
        article_paths = sorted((data_dir / "arxiv").glob("*.pdf"))
        patent_paths = sorted((data_dir / "patents").glob("*.txt"))
        bib_paths = sorted((data_dir / "latex").glob("*.bib"))
        if not article_paths or not patent_paths or not bib_paths:
            raise FileNotFoundError(f"Corpus incomplet dans {data_dir}")

        self.titles = {path.stem: path.stem.replace("_", " ") for path in article_paths}
        self.pages = [page for path in article_paths for page in load_pages(path)]
        article_chunks = [
            {"id": f"{page['source']}-p{page['page']}-{index}", "source": page["source"], "page": page["page"], "text": text}
            for page in self.pages
            for index, text in enumerate(chunk_text(page["text"], self.config.chunk_size, self.config.chunk_overlap))
        ]
        self.collection = self._build_collection(
            "articles", article_chunks, [self.titles[chunk["source"]] for chunk in article_chunks]
        )

        self.patents = {patent["id"]: patent for patent in map(load_patent, patent_paths)}
        patent_chunks = []
        for patent in self.patents.values():
            for index, text in enumerate(chunk_text(patent["description"], self.config.chunk_size, self.config.chunk_overlap)):
                patent_chunks.append({"id": f"{patent['id']}-d{index}", "source": patent["id"], "page": 0, "part": "description", "text": text})
            for number, claim in enumerate(patent["claims"], start=1):
                for index, text in enumerate(chunk_text(claim, self.config.chunk_size, self.config.chunk_overlap)):
                    patent_chunks.append({"id": f"{patent['id']}-c{number}-{index}", "source": patent["id"], "page": number, "part": "revendication", "text": text})
        self.patent_index = self._build_collection(
            "brevets", patent_chunks, [self.patents[chunk["source"]]["title"] for chunk in patent_chunks]
        )

        self.references = [entry for path in bib_paths for entry in load_bibliography(path, self.find_article)]
        self.ref_bm25 = BM25Okapi([
            tokenize(f"{row['title']} {row['author']} {row['key']}") for row in self.references
        ])

    def _embed_passages(self, texts, titles):
        docs = [f"title: {title} | text: {text}" for title, text in zip(titles, texts)]
        return self.embedder.encode(docs, normalize_embeddings=True)

    def _embed_query(self, query):
        return self.embedder.encode(f"task: question answering | query: {query}", normalize_embeddings=True)

    def _build_collection(self, name, chunks, titles, batch_size=2000):
        collection = self.chroma.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
        embed_batch_size = 8 if self.device.startswith("cuda") else 64
        for start in range(0, len(chunks), batch_size):
            batch, batch_titles = chunks[start:start + batch_size], titles[start:start + batch_size]
            embeddings = np.concatenate([
                self._embed_passages(batch[i:i + embed_batch_size], batch_titles[i:i + embed_batch_size])
                for i in range(0, len(batch), embed_batch_size)
            ])
            collection.add(
                ids=[chunk["id"] for chunk in batch],
                embeddings=embeddings,
                documents=[chunk["text"] for chunk in batch],
                metadatas=[{key: value for key, value in chunk.items() if key not in ("id", "text")} for chunk in batch],
            )
        return collection

    def vector_search(self, query, k=5, where=None, index=None):
        index = self.collection if index is None else index
        result = index.query(query_embeddings=[self._embed_query(query)], n_results=k, where=where)
        rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
        return [{"id": item_id, "text": text, "score": 1 - distance, **meta} for item_id, text, meta, distance in rows]

    def rerank_search(self, query, k=5, n_candidates=20, where=None):
        candidates = self.vector_search(query, n_candidates, where=where)
        if not candidates:
            return []
        scores = self.reranker.predict([(query, item["text"]) for item in candidates], batch_size=4)
        order = np.argsort(scores)[::-1][:k]
        return [{**candidates[index], "score": float(scores[index])} for index in order]

    @staticmethod
    def format_context(results):
        return "\n\n".join(f"[{index}] ({item['source']}, page {item['page']})\n{item['text']}" for index, item in enumerate(results, start=1))

    def find_article(self, name):
        norm = lambda value: re.sub(r"[^a-z0-9]+", " ", value.lower().replace("&", "and")).strip()
        exact = [article for article in self.titles if norm(name) and norm(name) in norm(article)]
        if len(exact) == 1:
            return exact[0]
        best = max(self.titles, key=lambda article: difflib.SequenceMatcher(None, norm(name), norm(article)).ratio())
        return best if difflib.SequenceMatcher(None, norm(name), norm(best)).ratio() > 0.5 else None

    def find_patent(self, name):
        name = name.strip()
        if name.upper().replace(" ", "") in self.patents:
            return name.upper().replace(" ", "")
        matches = [identifier for identifier, patent in self.patents.items() if name.lower() in patent["title"].lower()]
        return matches[0] if len(matches) == 1 else None

    def search_articles(self, query: str, source: str = "") -> str:
        """Recherche des extraits d'articles scientifiques (en anglais) sur UN fait précis. Pour plusieurs faits, faire plusieurs recherches.

        Args:
            query: La question ou les mots-clés à rechercher, de préférence en anglais.
            source: Identifiant d'article pour restreindre la recherche (facultatif).
        """
        source = (source or "").strip()
        if source and source not in self.titles:
            return f"Article introuvable : '{source}'. Identifiants valides : {', '.join(sorted(self.titles))}."
        results = self.rerank_search(query, 4, where={"source": source} if source else None)
        return self.format_context(results) if results else "Aucun extrait trouvé."

    def list_articles(self) -> str:
        """Liste les identifiants des articles du corpus et leur nombre de pages."""
        counts = Counter(page["source"] for page in self.pages)
        return "\n".join(f"{source} : {count} pages" for source, count in sorted(counts.items()))

    def read_page(self, source: str, page: str) -> str:
        """Lit le texte complet d'une page d'un article, par exemple pour obtenir le contexte autour d'un extrait.

        Args:
            source: Identifiant de l'article.
            page: Numéro de la page.
        """
        try:
            number = int(str(page).strip())
        except ValueError:
            return f"Numéro de page invalide : '{page}'. Donnez un entier."
        found = next((item for item in self.pages if item["source"] == source and item["page"] == number), None)
        if found is None:
            return f"Page introuvable : {source}, page {number}. Utilisez list_articles pour voir les identifiants et le nombre de pages."
        return found["text"]

    def search_patents(self, query: str, patent: str = "") -> str:
        """Recherche des extraits de brevets européens (en anglais) sur UN fait précis.

        Args:
            query: La question ou les mots-clés à rechercher, de préférence en anglais.
            patent: Numéro du brevet (par exemple EP0608223) pour restreindre la recherche (facultatif).
        """
        where = None
        if patent:
            found = self.find_patent(patent)
            if found is None:
                return f"Brevet inconnu : {patent}. Utilise list_patents."
            where = {"source": found}
        results = self.vector_search(query, 4, where=where, index=self.patent_index)
        return "\n\n".join(
            f"[{index}] ({item['source']}, {item['part']}{' ' + str(item['page']) if item['page'] else ''})\n{item['text']}"
            for index, item in enumerate(results, start=1)
        )

    def list_patents(self) -> str:
        """Liste les brevets du corpus : numéro, date de publication, titre, nombre de revendications."""
        return "\n".join(f"- {patent['id']} ({patent['date']}) : {patent['title']} [{len(patent['claims'])} revendications]" for patent in self.patents.values())

    def read_claims(self, patent: str, first: str = "1", last: str = "3") -> str:
        """Lit les revendications d'un brevet (ce qu'il protège). La revendication 1 est la plus générale.

        Args:
            patent: Numéro de brevet (par exemple EP0608223) ou fragment de son titre.
            first: Numéro de la première revendication à lire.
            last: Numéro de la dernière revendication à lire.
        """
        found = self.find_patent(patent)
        if found is None:
            return f"Brevet inconnu : {patent}. Utilise list_patents."
        claims = self.patents[found]["claims"][int(first) - 1:int(last)]
        if not claims:
            return f"Aucune revendication {first}-{last} pour {found} ({len(self.patents[found]['claims'])} au total)."
        return "\n\n".join(f"Revendication {number} : {claim}" for number, claim in enumerate(claims, start=int(first)))

    @staticmethod
    def format_references(rows):
        return "\n".join(
            f"- {row['article']} / {row['key']} ({row['year'] if row['year'] is not None else 'année ?'}) : "
            f"{row['title'][:200]} ; {row['author'][:80] or 'auteurs ?'} [cité {row['cited']} fois]"
            for row in rows
        )

    def search_references(self, query: str, article: str = "") -> str:
        """Recherche des références bibliographiques (titre, auteurs) citées par les articles du corpus.

        Args:
            query: Mots-clés (titre, nom d'auteur, sujet), en anglais.
            article: Identifiant ou fragment du titre de l'article dont on cherche les références (facultatif).
        """
        scores = self.ref_bm25.get_scores(tokenize(query))
        if article:
            found = self.find_article(article)
            if found is None:
                return f"Article inconnu : {article}. Utilise list_articles."
            scores = [score if row["article"] == found else 0 for score, row in zip(scores, self.references)]
        best = sorted((index for index, score in enumerate(scores) if score > 0), key=lambda index: scores[index], reverse=True)[:5]
        return self.format_references([self.references[index] for index in best]) if best else "Aucune référence trouvée."

    def most_cited(self, article: str, n: str = "5") -> str:
        """Donne les références les plus souvent citées dans le texte d'un article.

        Args:
            article: Identifiant ou fragment du titre de l'article.
            n: Nombre de références à renvoyer.
        """
        found = self.find_article(article)
        rows = [row for row in self.references if row["article"] == found]
        if not rows:
            return f"Pas de bibliographie disponible pour : {article}."
        return self.format_references(sorted(rows, key=lambda row: row["cited"], reverse=True)[:int(n)])

    def reference_stats(self, article: str) -> str:
        """Statistiques sur la bibliographie d'un article : nombre de références, références citées, années.

        Args:
            article: Identifiant ou fragment du titre de l'article.
        """
        found = self.find_article(article)
        rows = [row for row in self.references if row["article"] == found]
        if not rows:
            return f"Pas de bibliographie disponible pour : {article}."
        years = [row["year"] for row in rows if row["year"] is not None]
        years_text = f"{min(years)}-{max(years)}, médiane {int(np.median(years))}" if years else "indisponibles"
        return f"{found} : {len(rows)} références, dont {sum(row['cited'] > 0 for row in rows)} citées dans le texte. Années : {years_text}."

    def tools(self, role):
        """Retourne les outils autorisés au spécialiste demandé."""
        if role == "articles":
            functions = (self.search_articles, self.list_articles, self.read_page)
        elif role == "brevets":
            functions = (self.search_patents, self.list_patents, self.read_claims)
        else:
            functions = (self.search_references, self.most_cited, self.reference_stats)
        return {function.__name__: function for function in functions}

    def cited_text(self, kind, target, claim):
        """Résout une citation vers le passage source utilisé par le juge."""
        if kind == "article":
            name, _, page = target.partition(", p.")
            source = self.find_article(name)
            if source is None:
                return None
            if page.strip().isdigit():
                return next((item["text"] for item in self.pages if item["source"] == source and item["page"] == int(page)), None)
            return self.format_context(self.vector_search(claim, 3, where={"source": source}))
        if kind == "brevet":
            patent = self.find_patent(target.split(",")[0])
            return None if patent is None else "\n\n".join(
                item["text"] for item in self.vector_search(claim, 3, where={"source": patent}, index=self.patent_index)
            )
        article, _, key = target.partition("/")
        found = self.find_article(article)
        rows = [row for row in self.references if row["article"] == found and row["key"] == key.strip()]
        return None if not rows else self.format_references(rows)