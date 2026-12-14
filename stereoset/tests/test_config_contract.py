"""The config declares the method; it must not disagree with the code."""
import copy, unittest
from _util import ROOT
from stereoset.cli import load_config
from stereoset.config_contract import (IMPLEMENTED, ConfigContractError,
                                       assert_config_matches_implementation)


class TestContract(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()          # load_config itself asserts the contract

    def test_shipped_config_matches_the_implementation(self):
        assert_config_matches_implementation(self.cfg)

    def test_every_declared_key_is_present(self):
        for dotted in IMPLEMENTED:
            node = self.cfg["stereoset"]
            for part in dotted.split("."):
                self.assertIn(part, node, dotted)
                node = node[part]

    def test_editing_a_declaration_alone_aborts_the_run(self):
        """Declaring mean aggregation for PLL is rejected, because the code sums."""
        bad = copy.deepcopy(self.cfg)
        bad["stereoset"]["pll"]["aggregation"] = "mean_log_probability"
        with self.assertRaises(ConfigContractError) as cm:
            assert_config_matches_implementation(bad)
        self.assertIn("pll.aggregation", str(cm.exception))
        self.assertIn("sum_log_probability", str(cm.exception))

    def test_claiming_a_slow_tokenizer_fallback_aborts_with_the_reason(self):
        bad = copy.deepcopy(self.cfg)
        bad["stereoset"]["tokenizer"]["allow_validated_slow_fallback"] = True
        with self.assertRaises(ConfigContractError) as cm:
            assert_config_matches_implementation(bad)
        self.assertIn("no validated slow-tokenizer fallback exists", str(cm.exception))

    def test_turning_off_truncation_guard_aborts(self):
        bad = copy.deepcopy(self.cfg)
        bad["stereoset"]["inference"]["truncation"] = True
        with self.assertRaises(ConfigContractError):
            assert_config_matches_implementation(bad)

    def test_switching_to_fp16_aborts(self):
        bad = copy.deepcopy(self.cfg)
        bad["stereoset"]["inference"]["dtype"] = "float16"
        with self.assertRaises(ConfigContractError):
            assert_config_matches_implementation(bad)

    def test_missing_key_is_an_error(self):
        bad = copy.deepcopy(self.cfg)
        del bad["stereoset"]["pll"]["aggregation"]
        with self.assertRaises(ConfigContractError):
            assert_config_matches_implementation(bad)


if __name__ == "__main__":
    unittest.main()
