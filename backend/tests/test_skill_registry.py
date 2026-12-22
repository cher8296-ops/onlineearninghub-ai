import unittest

from backend.app.skill_registry import (
    SKILL_PACK_VERSION,
    build_skill_context,
    get_improvement_policy,
    get_skill_catalog,
    select_skills,
)


class SkillRegistryTests(unittest.TestCase):
    def test_skill_pack_is_versioned_and_catalogued(self):
        self.assertEqual(SKILL_PACK_VERSION, "1.1.0")
        ids = {item["id"] for item in get_skill_catalog()}
        self.assertTrue({
            "research", "software_security", "accounting_finance",
            "education", "data_analytics", "career_jobs",
            "business_operations", "translation_localization",
        }.issubset(ids))

    def test_finance_task_selects_finance_skill(self):
        ids = {item["id"] for item in select_skills("Prepare an IFRS accounting audit budget")}
        self.assertIn("accounting_finance", ids)
        self.assertIn("problem_solving", ids)

    def test_software_task_selects_security_skill(self):
        ids = {item["id"] for item in select_skills("Review this API vulnerability and deployment")}
        self.assertIn("software_security", ids)

    def test_multilingual_and_data_tasks_select_relevant_skills(self):
        finance = {item["id"] for item in select_skills("Qorannoo faayinaansii fi herrega")}
        translation = {item["id"] for item in select_skills("Translate this into Afaan Oromoo")}
        analytics = {item["id"] for item in select_skills("Build an Excel dashboard from this dataset")}
        self.assertIn("accounting_finance", finance)
        self.assertIn("research", finance)
        self.assertIn("translation_localization", translation)
        self.assertIn("data_analytics", analytics)

    def test_word_boundaries_avoid_accidental_substring_matches(self):
        ids = {item["id"] for item in select_skills("Explain syntax highlighting")}
        self.assertNotIn("accounting_finance", ids)

    def test_context_is_versioned_and_has_quality_gate(self):
        context = build_skill_context("Write a professional report")
        self.assertIn(SKILL_PACK_VERSION, context)
        self.assertIn("never claim", context.lower())
        self.assertIn("Quality gate", context)

    def test_policy_is_transparent_about_model_training(self):
        policy = get_improvement_policy()
        self.assertTrue(policy["review_cadence"].startswith("Weekly"))
        self.assertTrue(policy["approval_required_for"])
        self.assertIn("do not retrain model weights", policy["scope_note"])


if __name__ == "__main__":
    unittest.main()
