"""CPU-only checks for the synthetic speech-agent evaluator."""
import json
from pathlib import Path
import sys
import unittest

SKILL = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "speech-eval"
sys.path.insert(0, str(SKILL / "scripts"))
from score_pairs import score

GOLD = {"name": "price", "arguments": {"market": "नागौर", "n": 1}}
ASK = {"name": "ask_clarification", "arguments": {}}


def row(clean, asr, gold=GOLD):
    return json.dumps(dict(id="a", clean=clean, asr=asr, gold=gold), ensure_ascii=False)


class SpeechTest(unittest.TestCase):
    def test_existing_farmer_schema(self):
        from src.slm.sft_gemma import DUMMY_FARMER_EXAMPLES

        for example in DUMMY_FARMER_EXAMPLES:
            target = example["assistant_target"]
            call = json.loads(target.split("<tool_call>")[1].split("</tool_call>")[0])
            if call["intent"] in {"clarify", "out_of_scope"}:
                with self.assertRaises(ValueError):
                    score([row(None, None, call)])
                continue
            result = score([row(call, call, call)])
            self.assertEqual(result["both_correct"], 1)

    def test_mandi_and_abstentions(self):
        gold = {"intent": "mandi_price", "mandi": "nagaur", "crop": "jeera", "day": "today"}
        wrong = dict(gold, mandi="nagpur")
        self.assertEqual(score([row(gold, wrong, gold)])["lost_ids"], ["a"])
        ask = {"intent": "clarify", "missing": ["mandi"]}
        decline = {"intent": "out_of_scope", "reason": "non_agriculture"}
        result = score([row(ask, decline, gold)])
        self.assertEqual(result["clean_policy"]["asked"], 1)
        self.assertEqual(result["asr_policy"]["declined"], 1)
        self.assertEqual(result["asr_policy"]["attempted_calls"], 0)
        with self.assertRaises(ValueError):
            score([row(GOLD, wrong, gold)])

    def test_demo_pairs(self):
        with (SKILL / "examples/demo.jsonl").open(encoding="utf-8") as stream:
            data = score(stream)
        self.assertEqual((data["pairs"], data["clean_correct"], data["asr_correct"]), (4, 2, 2))
        self.assertEqual(data["lost_ids"], ["demo-01"])
        self.assertEqual(data["recovered_ids"], ["demo-03"])
        self.assertEqual(data["clean_minus_asr_pp"], 0)
        self.assertEqual(data["asr_policy"]["coverage_pct"], 75)
        self.assertEqual(data["asr_policy"]["error_among_attempts_pct"], 33.3333)

    def test_all_clarifications(self):
        policy = score([row(ASK, None)])["clean_policy"]
        self.assertEqual((policy["coverage_pct"], policy["asked"], policy["invalid"]), (0, 1, 0))
        self.assertIsNone(policy["error_among_attempts_pct"])

    def test_invalid_prediction_stays_in_denominator(self):
        result = score([row(None, GOLD)])
        self.assertEqual(result["clean_policy"]["invalid"], 1)
        self.assertEqual(result["clean_minus_asr_pp"], -100)

    def test_values_keep_their_json_types(self):
        reordered = {"arguments": {"n": 1, "market": "नागौर"}, "name": "price"}
        wrong = {"name": "price", "arguments": {"market": "नागौर", "n": True}}
        self.assertEqual(score([row(reordered, wrong)])["clean_minus_asr_pp"], 100)

    def test_bad_rows_are_rejected(self):
        good = row(GOLD, GOLD)
        for lines in [[], [good, good], [row(None, None, ASK)], ['{"id":"a","id":"b"}'],
                      [row(GOLD, None, None)], [good.replace("1", "NaN")], [row({}, None)]]:
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                score(lines)
