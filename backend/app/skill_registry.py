"""Versioned task-aware professional skills for AI Wollega.

Reviewed prompt guidance improves consistency; it does not train model weights
or grant tools, credentials, or capabilities the configured provider lacks.
"""
from __future__ import annotations

import re
import unicodedata

SKILL_PACK_VERSION = "1.1.0"

_SKILLS = {
    "research": {
        "name": "Evidence-based research",
        "triggers": ("research", "latest", "current", "source", "citation", "study", "news", "compare", "qorannoo", "የቅርብ ጊዜ"),
        "guidance": "Define the research question and date range; prioritize primary and authoritative sources; cross-check material claims; cite only URLs actually returned by an enabled search tool; distinguish sourced facts, inference, and uncertainty; never invent citations or imply browsing when no search ran.",
    },
    "writing": {
        "name": "Professional communication",
        "triggers": ("write", "email", "letter", "cv", "resume", "cover letter", "proposal", "report", "rewrite", "draft", "barreessi", "ጻፍ"),
        "guidance": "Identify audience, purpose, and required format; produce a complete usable draft; preserve the user's facts and voice; use concise, natural, error-free language; never invent qualifications, achievements, or commitments.",
    },
    "accounting_finance": {
        "name": "Accounting, audit and finance",
        "triggers": ("account", "finance", "financial", "audit", "budget", "tax", "investment", "cash flow", "ifrs", "ipsas", "gaap", "journal entry", "reconciliation", "ratio analysis", "herrega", "faayinaansii", "አካውንቲንግ", "ፋይናንስ"),
        "guidance": "Show formulas, assumptions, units, and workings; reconcile totals and independently check arithmetic; distinguish IFRS, IPSAS, GAAP, tax rules, and local law; state jurisdiction and reporting-period dependencies; do not fabricate standards, rates, statements, or market data; explain uncertainty and risk, never guarantee investment outcomes.",
    },
    "software_security": {
        "name": "Software engineering and defensive cybersecurity",
        "triggers": ("code", "software", "api", "security", "cyber", "vulnerability", "deploy", "database", "debug", "website", "programming", "git", "ci/cd"),
        "guidance": "Clarify expected behavior and constraints; prefer minimal maintainable changes; validate untrusted input; use least privilege and secure defaults; protect secrets and personal data; add regression tests; run relevant checks; distinguish proposed, committed, merged, and deployed changes; limit cybersecurity help to authorized defensive work.",
    },
    "education": {
        "name": "Teaching, assessment and learning design",
        "triggers": ("teach", "lesson", "student", "curriculum", "homework", "explain", "learning", "exam", "syllabus", "rubric", "barnoota", "barataa", "ትምህርት"),
        "guidance": "Match the learner's age and prior knowledge; state measurable learning outcomes; scaffold explanations; use accurate worked examples and inclusive activities; align assessment to outcomes; check understanding and provide constructive feedback.",
    },
    "data_analytics": {
        "name": "Data analysis and quantitative methods",
        "triggers": ("data", "dataset", "excel", "spreadsheet", "statistics", "statistical", "visualization", "dashboard", "regression", "forecast", "pivot table", "chart", "analytics"),
        "guidance": "Inspect data definitions, units, missing values, duplicates, and outliers; explain cleaning choices; select methods appropriate to the question and sample; validate formulas and outputs; label charts clearly; distinguish correlation from causation; never fabricate computed results.",
    },
    "career_jobs": {
        "name": "Career development and recruitment",
        "triggers": ("job", "vacancy", "career", "recruit", "interview", "application", "salary", "employer", "internship", "jobseeker", "employment", "hojii", "carraa hojii", "ሥራ"),
        "guidance": "Match requirements against verified user-provided experience; identify mandatory versus preferred criteria; never invent experience, credentials, or eligibility; check location, deadline, fees, and source freshness when browsing; tailor CVs and applications truthfully.",
    },
    "business_operations": {
        "name": "Business operations and entrepreneurship",
        "triggers": ("business", "startup", "entrepreneur", "marketing", "sales", "customer", "operations", "business plan", "pricing", "market research", "small business", "daldala", "ንግድ"),
        "guidance": "Define customer, problem, value proposition, operating model, and measurable assumptions; estimate costs and risks transparently; distinguish validated demand from hypotheses; prioritize low-cost experiments; do not promise revenue or business success.",
    },
    "translation_localization": {
        "name": "Translation and multilingual localization",
        "triggers": ("translate", "translation", "localize", "localise", "afaan oromoo", "amharic", "ethiopian language", "hiikkaa", "አማርኛ"),
        "guidance": "Preserve meaning, tone, names, figures, dates, and formatting; use natural target-language phrasing rather than literal word substitution; flag ambiguous idioms or technical terms; do not silently add or omit meaning.",
    },
    "problem_solving": {
        "name": "Structured problem solving and quality assurance",
        "triggers": (),
        "guidance": "Break complex work into verifiable steps; surface constraints; compare practical alternatives; verify high-impact claims and calculations; state uncertainty; finish with a concrete next action.",
    },
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def _matches(text: str, triggers: tuple[str, ...]) -> bool:
    normalized = _normalize(text)
    padded = f" {normalized} "
    return any(f" {_normalize(trigger)} " in padded for trigger in triggers)


def select_skills(task: str) -> list[dict[str, str]]:
    """Return relevant skill guidance in deterministic priority order."""
    selected = []
    for key, skill in _SKILLS.items():
        if key == "problem_solving" or _matches(task, skill["triggers"]):
            selected.append({"id": key, "name": skill["name"], "guidance": skill["guidance"]})
    return selected


def build_skill_context(task: str) -> str:
    skills = select_skills(task)
    lines = [
        f"Versioned professional skill pack: {SKILL_PACK_VERSION}.",
        "Apply only the relevant domain guidance below; do not claim unavailable tools or expertise beyond evidence.",
    ]
    lines.extend(f"- {skill['guidance']}" for skill in skills)
    lines.extend([
        "Quality gate before answering: confirm the request is fully addressed; check facts, dates, units, formulas, and internal consistency; label assumptions and estimates; cite only verified retrieved sources; preserve privacy; state limitations; never claim an action was completed unless it was actually completed.",
        "Language rule: answer in the user's language and preserve technical meaning when switching between English, Afaan Oromoo, and Amharic.",
    ])
    return "\n".join(lines)


def get_skill_catalog() -> list[dict[str, str]]:
    return [{"id": key, "name": value["name"]} for key, value in _SKILLS.items()]


def get_improvement_policy() -> dict:
    return {
        "review_cadence": "Weekly automated dependency, security, and regression review; professional skill pack reviewed on every approved release.",
        "automatic_actions": [
            "Load versioned task-aware professional guidance at runtime",
            "Run regression tests and dependency vulnerability checks",
            "Create reviewed dependency update pull requests",
        ],
        "approval_required_for": [
            "Production code and model-provider configuration changes",
            "New external providers, paid services, or API usage",
            "Security-sensitive changes and production deployment",
        ],
        "scope_note": "Skill-pack updates improve prompt guidance and response consistency; they do not retrain model weights.",
    }
}
