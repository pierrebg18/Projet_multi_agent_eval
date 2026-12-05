"""Orchestration LangGraph des agents, appels au modèle et point d'entrée public."""

import gc
import html
import inspect
import operator
import re
import time
from functools import lru_cache
from typing import Annotated, Literal, TypedDict

import torch
from pydantic import BaseModel, Field, ValidationError, model_validator
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from langgraph.graph import END, START, StateGraph

from config import Config, DEFAULT_CONFIG
from prompts import (
    REPORT_INSTRUCTION,
    REVIEWER_PROMPT,
    SPECIALIST_PROMPTS,
    SUPERVISOR_PROMPT,
    WRITER_PROMPT,
)
from retrieval import KnowledgeBase


AGENTS = ("articles", "brevets", "biblio")


def _select_device(config):
    """Résout `auto` vers CUDA quand PyTorch expose un GPU, sinon vers CPU."""
    if config.device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return config.device


class Delegation(BaseModel):
    """Décision du superviseur : spécialiste à appeler ou rédaction finale."""

    agent: Literal["articles", "brevets", "biblio", "rediger"]
    tache: str = Field(description="Sous-question précise pour l'agent, ou '' si rediger")


class Fact(BaseModel):
    """Fait rapporté par un spécialiste avec sa citation source."""

    claim: str = Field(description="Un fait précis, en une phrase")
    citation: str = Field(description="[article:<id>, p. <page>] ou [brevet:<numéro>] ou [réf:<article>/<clé>]")


class Report(BaseModel):
    """Résumé et faits vérifiables transmis au superviseur."""

    summary: str
    facts: list[Fact]

    @model_validator(mode="before")
    @classmethod
    def normalize_empty_fields(cls, value):
        if isinstance(value, dict):
            value = value.copy()
            if value.get("summary") is None:
                value["summary"] = ""
            if value.get("facts") is None:
                value["facts"] = []
        return value


class Review(BaseModel):
    """Verdict et corrections éventuelles du relecteur."""

    ok: bool
    remarques: str = Field(default="", description="Problèmes à corriger (faits non cités, hors-sujet...), '' si ok")


class TeamState(TypedDict, total=False):
    question: str
    reports: Annotated[list, operator.add]
    next: Delegation
    n_delegations: int
    note: str
    review: Review
    revised: bool


def parse_tool_calls(text):
    """Extrait les appels d'outils sérialisés par le spécialiste."""
    calls = []
    pattern = re.compile(r'<tool_call\s+name=["\']([^"\']+)["\']\s*>(.*?)</tool_call>', re.DOTALL)
    for name, body in pattern.findall(text):
        arguments = {
            key: html.unescape(value.strip())
            for key, value in re.findall(r'<arg\s+name=["\']([^"\']+)["\']\s*>(.*?)</arg>', body, re.DOTALL)
        }
        calls.append({"name": name.strip(), "arguments": arguments})
    return calls


def execute(call, tools):
    """Exécute un outil autorisé et renvoie son résultat au modèle."""
    name = call.get("name", "")
    try:
        if name not in tools:
            raise KeyError(f"outil inconnu '{name}'. Outils disponibles : {', '.join(tools)}")
        content = str(tools[name](**call.get("arguments", {})))
    except Exception as error:
        content = f"Erreur : {type(error).__name__} : {error}"
    return {"role": "tool", "name": name, "content": content}


class Runtime:
    """Modèle génératif, compteurs d'usage et accès aux outils documentaires."""

    def __init__(self, config):
        self.config = config
        self.device = _select_device(config)
        set_seed(config.seed)
        self.usage = []
        self.calls = 0
        try:
            self._load_models()
        except torch.cuda.OutOfMemoryError:
            if config.device != "auto" or not self.device.startswith("cuda"):
                raise
            self.model = self.tokenizer = self.knowledge = None
            gc.collect()
            torch.cuda.empty_cache()
            self.device = "cpu"
            self._load_models()

    def _load_models(self):
        """Charge le LLM et la base documentaire sur le périphérique choisi."""
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.config.model_name, torch_dtype=dtype).to(self.device)
        self.knowledge = KnowledgeBase(self.config, self.device)

    def generate(self, messages, agent, tools=None, enable_thinking=False, **kwargs):
        start = time.time()
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        generation_kwargs = {"do_sample": False, **kwargs}
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            **generation_kwargs,
        )
        new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        self.usage.append({
            "agent": agent,
            "prompt_tokens": inputs["input_ids"].shape[1],
            "new_tokens": len(new_ids),
            "seconds": time.time() - start,
        })
        return self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

    def generate_structured(self, messages, schema, agent):
        fields = "\n".join(
            f"- {name} ({field.annotation}) : {field.description}"
            for name, field in schema.model_fields.items()
        )
        instruction = f"\n\nRéponds uniquement avec un objet JSON contenant les champs :\n{fields}"
        messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + instruction}]
        for attempt in range(3):
            raw = self.generate(
                messages,
                agent=agent,
                **({"do_sample": True, "temperature": 0.7} if attempt else {}),
            )
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            try:
                return schema.model_validate_json(match.group(0) if match else raw)
            except ValidationError:
                pass
        raise ValueError(f"Pas de JSON valide après 3 tentatives : {raw}")

    def usage_summary(self):
        """Agrège les appels, tokens et durées de génération par rôle."""
        summary = {}
        for row in self.usage:
            item = summary.setdefault(row["agent"], {"appels": 0, "tokens_lus": 0, "tokens_générés": 0, "secondes": 0.0})
            item["appels"] += 1
            item["tokens_lus"] += row["prompt_tokens"]
            item["tokens_générés"] += row["new_tokens"]
            item["secondes"] += row["seconds"]
        return summary

    def tools(self, role):
        """Expose les outils du corpus associés à un rôle de spécialiste."""
        return self.knowledge.tools(role)

    def cited_text(self, kind, target, claim):
        """Délègue la résolution des citations au module de recherche."""
        return self.knowledge.cited_text(kind, target, claim)


@lru_cache(maxsize=2)
def get_runtime(config=DEFAULT_CONFIG):
    return Runtime(config)


def _format_reports(reports, mode):
    blocks = []
    for item in reports:
        report = item["report"]
        if mode == "resume":
            body = report.summary
        else:
            body = report.summary + "\n" + "\n".join(f"  * {fact.claim} {fact.citation}" for fact in report.facts)
        blocks.append(f"### {item['agent']} — {item['tache']}\n{body}")
    return "\n\n".join(blocks) or "(aucun rapport pour l'instant)"


def _initial_specialist(question):
    text = question.lower()
    if any(word in text for word in ("référence", "bibliograph", "cité", "citation")):
        return "biblio"
    if "article" in text or "synthèse" in text:
        return "articles"
    return "brevets" if any(word in text for word in ("brevet", "revendication", "patent")) else "articles"


def _tools_prompt(tools):
    lines = []
    for name, function in tools.items():
        params = ", ".join(inspect.signature(function).parameters)
        lines.append(f"- {name}({params}) : {(function.__doc__ or '').strip()}")
    example_name = next(iter(tools))
    example_args = "".join(
        f'<arg name="{parameter}">...</arg>' for parameter in inspect.signature(tools[example_name]).parameters
    )
    return (
        "Outils disponibles :\n" + "\n".join(lines) + "\n\n"
        "Pour appeler un outil, écris exactement :\n"
        f'<tool_call name="{example_name}">{example_args}</tool_call>\n'
        "Tu peux faire plusieurs appels. Quand tu as assez d'informations, réponds sans appeler d'outil."
    )


def _run_specialist(runtime, config, role, task):
    tools = runtime.tools(role)
    messages = [
        {"role": "system", "content": SPECIALIST_PROMPTS[role] + "\n\n" + _tools_prompt(tools)},
        {"role": "user", "content": task},
    ]
    for _ in range(config.max_steps):
        if config.max_calls - runtime.calls <= 2:
            break
        runtime.calls += 1
        text = runtime.generate(messages, agent=role)
        messages.append({"role": "assistant", "content": text})
        calls = parse_tool_calls(text)
        if not calls:
            break
        messages.extend(execute(call, tools) for call in calls)
    messages.append({"role": "user", "content": REPORT_INSTRUCTION})
    runtime.calls += 1
    return runtime.generate_structured(messages, Report, role)


def _build_graph(runtime, config):
    """Construit les nœuds et transitions de l'équipe multi-agent."""
    def specialist_node(role):
        def node(state):
            task = state["next"].tache
            report = _run_specialist(runtime, config, role, task)
            return {"reports": [{"agent": role, "tache": task, "report": report}]}
        return node

    def supervisor_node(state):
        count = state.get("n_delegations", 0)
        if count >= config.max_delegations or config.max_calls - runtime.calls < 8:
            return {"next": Delegation(agent="rediger", tache="")}
        messages = [
            {"role": "system", "content": SUPERVISOR_PROMPT},
            {"role": "user", "content": f"Question : {state['question']}\n\nRapports reçus :\n{_format_reports(state.get('reports', []), 'resume')}"},
        ]
        runtime.calls += 1
        decision = runtime.generate_structured(messages, Delegation, "superviseur")
        if not state.get("reports") and decision.agent == "rediger":
            decision = Delegation(agent=_initial_specialist(state["question"]), tache=state["question"])
        return {"next": decision, "n_delegations": count + (decision.agent != "rediger")}

    def route_supervisor(state):
        return state["next"].agent if state["next"].agent in AGENTS else "redacteur"

    def writer_node(state):
        content = f"Question : {state['question']}\n\nRapports :\n{_format_reports(state.get('reports', []), config.transmission)}"
        review = state.get("review")
        if review and not review.ok:
            content += f"\n\nVersion précédente :\n{state['note']}\n\nCorrige selon la relecture : {review.remarques}"
        runtime.calls += 1
        note = runtime.generate([
            {"role": "system", "content": WRITER_PROMPT},
            {"role": "user", "content": content},
        ], agent="redacteur")
        return {"note": note, "revised": bool(review and not review.ok)}

    def reviewer_node(state):
        messages = [
            {"role": "system", "content": REVIEWER_PROMPT},
            {"role": "user", "content": f"Question : {state['question']}\n\nRapports :\n{_format_reports(state['reports'], config.transmission)}\n\nNote :\n{state['note']}"},
        ]
        runtime.calls += 1
        return {"review": runtime.generate_structured(messages, Review, "relecteur")}

    def route_review(state):
        if state["review"].ok or state.get("revised") or config.max_calls - runtime.calls < 3:
            return END
        return "redacteur"

    graph = StateGraph(TeamState)
    graph.add_node("superviseur", supervisor_node)
    for role in AGENTS:
        graph.add_node(role, specialist_node(role))
        graph.add_edge(role, "superviseur")
    graph.add_node("redacteur", writer_node)
    graph.add_node("relecteur", reviewer_node)
    graph.add_edge(START, "superviseur")
    graph.add_conditional_edges("superviseur", route_supervisor, {**{role: role for role in AGENTS}, "redacteur": "redacteur"})
    graph.add_edge("redacteur", "relecteur")
    graph.add_conditional_edges("relecteur", route_review, {END: END, "redacteur": "redacteur"})
    return graph.compile()


def run_workflow(inputs: str, config: Config = DEFAULT_CONFIG) -> str:
    """Exécute le réseau d'agents pour une question et retourne la note finale."""
    runtime = get_runtime(config)
    runtime.calls = 0
    runtime.usage.clear()
    final = _build_graph(runtime, config).invoke({"question": inputs, "reports": [], "n_delegations": 0})
    return final["note"]