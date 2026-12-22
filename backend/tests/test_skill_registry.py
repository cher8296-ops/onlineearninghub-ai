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
        self.assertRegex(SKILL_PACK_VERSION, r"^\d+\.\d+\.\d+$")
        ids = {item["id"] for item in get_skill_catalog()}
        self.assertIn("research", ids)
        self.assertIn("software_security", ids)
        self.assertIn("accounting_finance", ids)

    def test_finance_task_selects_finance_skill(self):
        ids = {item["id"] for item in select_skills("Prepare an IFRS accounting audit budget")}
        self.assertIn("accounting_finance", ids)
        self.assertIn("problem_solving", ids)

    def test_software_task_selects_security_skill(self):
        ids = {item["id"] for item in select_skills("Review this API vulnerability and deployment")}
        self.assertIn("software_security", ids)

    def test_context_is_versioned_and_honest(self):
        context = build_skill_context("Write a professional report")
        self.assertIn(SKILL_PACK_VERSION, context)
        self.assertIn("never claim", context.lower())

    def test_policy_requires_approval_for_production_changes(self):
        policy = get_improvement_policy()
        self.assertTrue(policy["review_cadence"].startswith("Weekly"))
        self.assertTrue(policy["approval_required_for"])


if __name__ == "__main__":
    unittest.main()
