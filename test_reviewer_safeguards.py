from reviewer import _parse_response

# Test 1: Hallucinated score of 85 with critical order error
mock_json_1 = '''
{
  "score": 85,
  "passed": true,
  "issues": [
    {
      "issue_type": "order_error",
      "severity": "critical",
      "description": "Scene 4 appears before Scene 1",
      "affected_script_section": "Scene 1 and 4",
      "suggestion": "Move Scene 1 to the start"
    }
  ],
  "feedback_summary": "Video is out of order",
  "iteration": 1
}
'''
res1 = _parse_response(mock_json_1)
print("Test 1 (Enforced Failure):")
print("  Score:", res1.score, "(expected <= 65)")
print("  Passed:", res1.passed, "(expected False)")
assert res1.passed is False, "Should fail when critical issue present!"
assert res1.score <= 65, "Score should be capped at 65!"

# Test 2: Truly passing review
mock_json_2 = '''
{
  "score": 92,
  "passed": true,
  "issues": [
    {
      "issue_type": "bad_pacing",
      "severity": "minor",
      "description": "Slightly quick cut on scene 2",
      "affected_script_section": "Scene 2",
      "suggestion": "Extend by 1 sec"
    }
  ],
  "feedback_summary": "Excellent compliance with script",
  "iteration": 1
}
'''
res2 = _parse_response(mock_json_2)
print("Test 2 (True Pass):")
print("  Score:", res2.score, "(expected >= 80)")
print("  Passed:", res2.passed, "(expected True)")
assert res2.passed is True, "Should pass with only minor issue!"

print("ALL PROGRAMMATIC REVIEWER TESTS PASSED!")
