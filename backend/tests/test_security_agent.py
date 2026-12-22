import unittest

from backend.app.security_agent import SecurityAgent


class DefensiveCyberAgentTests(unittest.TestCase):
    def test_allows_normal_paths_and_queries(self):
        agent = SecurityAgent()
        self.assertEqual(agent.inspect("198.51.100.10", "/plan", "topic=accounting"), (True, None))

    def test_detects_sensitive_file_probe(self):
        agent = SecurityAgent()
        allowed, reason = agent.inspect("198.51.100.10", "/.env", "")
        self.assertFalse(allowed)
        self.assertEqual(reason, "sensitive_path_probe")

    def test_detects_encoded_traversal_in_query(self):
        agent = SecurityAgent()
        allowed, reason = agent.inspect("198.51.100.10", "/search", "q=%2e%2e%2fetc%2fpasswd")
        self.assertFalse(allowed)
        self.assertEqual(reason, "malicious_query_pattern")

    def test_contains_repeated_probe_source(self):
        agent = SecurityAgent()
        for _ in range(8):
            allowed, _ = agent.inspect("198.51.100.10", "/.git/config", "")
            self.assertFalse(allowed)
        allowed, reason = agent.inspect("198.51.100.10", "/health", "")
        self.assertFalse(allowed)
        self.assertEqual(reason, "temporary_containment")

    def test_snapshot_does_not_expose_source_addresses(self):
        agent = SecurityAgent()
        agent.inspect("203.0.113.7", "/.env", "")
        snapshot = agent.snapshot()
        self.assertEqual(snapshot["detections_total"], 1)
        self.assertNotIn("203.0.113.7", str(snapshot))


if __name__ == "__main__":
    unittest.main()
