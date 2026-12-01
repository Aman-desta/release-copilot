"""What the risk node and the writer retrieve, and how they show it to their model.

- **Risk** (``policy_guidance``): one query per rule that fired (its id and reason: the words the policy uses for
  it), over policy documents only, the best section each, deduplicated, at most ``max_policy_sections``. The
  rationale must cite every one: the CAB sees which written rule each part of the decision rests on.
- **Writer** (``template_guidance``): one query per section of the release document, over the template, the best
  section each: what that section must contain. The writer also gets the risk's policy sections, so the risks
  section can cite the same rules the rationale did. Citing them is allowed, not required.

Retrieval runs after the rules decided, and nothing it returns reaches the rules: a policy section explains a
decision, it can't make one. A knowledge base that can't be read is a gap; the node goes on without guidance.
"""

import openai
import psycopg

from release_copilot.documents.template import BODY_RULES, SECTIONS, DocumentDraft
from release_copilot.evidence.model import EvidenceGap
from release_copilot.knowledge.model import KnowledgeRecall, RetrievedSection
from release_copilot.knowledge.search import hybrid_search
from release_copilot.knowledge.store import KnowledgeBase
from release_copilot.risk.model import RiskAssessment
from release_copilot.risk.policy import KnowledgePolicy

KNOWLEDGE_ERRORS = (OSError, psycopg.Error, openai.APIError)  # the database or the embeddings API is unreachable
EXCERPT = 600  # characters of a section shown to a model


def _gap(section: str, exc: Exception) -> EvidenceGap:
    name = type(exc).__name__
    return EvidenceGap(source="agent", section=section, kind="unavailable", error_type=name,
                       message=f"retrieving guidance failed: {name}", retryable=True)


def rule_query(rule_id: str, reason: str) -> str:
    return f"{rule_id.replace('-', ' ')}: {reason}"


async def policy_guidance(kb: KnowledgeBase, risk: RiskAssessment, policy: KnowledgePolicy) -> KnowledgeRecall:
    queries = tuple(rule_query(f.rule_id, f.reason) for f in risk.factors)
    found: dict[str, RetrievedSection] = {}
    try:
        for query in queries:
            for section in await hybrid_search(kb, query, k=policy.per_rule, kinds=("policy",), pool=policy.pool, rrf_k=policy.rrf_k):
                found.setdefault(section.id, section)
    except KNOWLEDGE_ERRORS as exc:
        return KnowledgeRecall(queries=queries, gaps=(_gap("knowledge.risk", exc),))
    return KnowledgeRecall(queries=queries, sections=tuple(found.values())[: policy.max_policy_sections])


async def template_guidance(kb: KnowledgeBase, policy: KnowledgePolicy) -> KnowledgeRecall:
    queries = tuple(
        f"{spec.title}: {(DocumentDraft.model_fields[spec.key].description or '').removesuffix(BODY_RULES).strip()}"
        for spec in SECTIONS
    )
    found: dict[str, RetrievedSection] = {}
    try:
        for query in queries:
            for section in await hybrid_search(kb, query, k=1, kinds=("template",), pool=policy.pool, rrf_k=policy.rrf_k):
                found.setdefault(section.id, section)
    except KNOWLEDGE_ERRORS as exc:
        return KnowledgeRecall(queries=queries, gaps=(_gap("knowledge.document", exc),))
    return KnowledgeRecall(queries=queries, sections=tuple(found.values()))


def section_line(section: RetrievedSection) -> str:
    """One section in a model's brief: its id, where it is, and an excerpt."""
    text = " ".join(section.content.split())
    excerpt = text if len(text) <= EXCERPT else text[:EXCERPT].rsplit(" ", 1)[0] + " ..."
    return f"- [{section.id}] {section.heading}: {excerpt}"
