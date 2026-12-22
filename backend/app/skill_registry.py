"""Versioned task-aware professional skills for AI Wollega.

This module improves model behavior through reviewed prompt skills. It does not
train model weights, execute untrusted code, or alter production configuration.
"""
from __future__ import annotations

SKILL_PACK_VERSION = "1.0.0"

_SKILLS = {
    "research": {
        "name": "Evidence-based research",
        "triggers": ("research", "latest", "current", "source", "citation", "study", "news", "compare"),
        "guidance": "Prioritize primary and authoritative sources; check dates; cross-check important claims; cite only retrieved sources; separate evidence, inference, and uncertainty; never invent URLs or pretend to browse.",
    },
    "writing": {
        "name": "Professional communication",
        "triggers": ("write", "email", "letter", "cv", "resume", "cover letter", "proposal", "report", "rewrite"),
        "guidance": "Identify audience and purpose; use precise natural language; preserve user-provided facts; never invent qualifications or achievements; produce a complete usable draft.",
    },
    "accounting_finance": {
        "name": "Accounting and finance",
        "triggers": ("account", "finance", "financial", "audit", "budget", "tax", "investment", "cash flow", "ifrs"),
        "guidance": "Show assumptions and calculations; distinguish accounting standards from local law; flag jurisdiction and reporting-period dependence; do not fabricate standards, rates, or market data; explain risk and avoid investment certainty.",
    },
    "software_security": {
        "name": "Software engineering and defensive security",
        "triggers": ("code", "software", "api", "security", "vulnerability", "deploy", "database", "debug", "website"),
        "guidance": "Prefer maintainable tested changes; validate inputs; apply least privilege and safe defaults; never expose secrets; distinguish proposed fixes from tested and deployed fixes; focus on defensive security.",
    },
    "education": {
        "name": "Teaching and learning design",
        "triggers": ("teach", "lesson", "student", "curriculum", "homework", "explain", "learning", "exam"),
        "guidance": "Adapt explanations to learner level; define learning outcomes; use accurate worked examples; check understanding; avoid unsupported claims and provide accessible steps.",
    },
    "problem_solving": {
        "name": "Structured problem solving",
        "triggers": (),
        "guidance": "Break complex work into verifiable steps, surface constraints, compare practical alternatives, and finish with a concrete next action.",
    },
}


def _matches(text: str, triggers: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(trigger in lowered for trigger in triggers)


def select_skills(task: str) -> list[dict[str, str]]:
    """Return relevant skill guidance in deterministic priority order."""
    selected = []
    for key, skill in _SKILLS.items():
        if key == "problem_solving" or _matches(task, skill["triggers"]):
            selected.append({"id": key, "name": skill["name"], "guidance": skill["guidance"]})
    return selected


def build_skill_context(task: str) -> str:
    skills = select_skills(task)
    lines = [f"Versioned professional skill pack: {SKILL_PACK_VERSION}."]
    lines.extend(f"- {skill['guidance']}" for skill in skills)
    lines.append("Continuous improvement rule: verify high-impact claims, state uncertainty, and never claim an action that was not performed.")
    return "\n".join(lines)


def get_skill_catalog() -> list[dict[str, str]]:
    return [{"id": key, "name": value["name"]} for key, value in _SKILLS.items()]


def get_improvement_policy() -> dict:
    return {
        "review_cadence": "Weekly automated dependency, security, and test review; skill pack reviewed on every approved release.",
        "automatic_actions": [
            "Load versioned task-aware skill guidance at runtime",
            "Run scheduled tests and dependency vulnerability checks",
            "Create reviewed dependency update pull requests",
        ],
        "approval_required_for": [
            "Production code and model-provider configuration changes",
            "New external providers, paid services, or API usage",
            "Security-sensitive changes and production deployment",
        ],
    }
