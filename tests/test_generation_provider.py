"""Offline provider routing checks. Client construction is replaced in every test."""
import os
import sys
import unittest
from unittest.mock import patch

from scripts.generation import generate_answers as cli
from pathlib import Path
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts/evaluation"), *sys.path]):
    from scripts.evaluation import evaluate_generation as judge
from financial_report_rag.generation.answer_service import FLASH_BASE_URL, FLASH_MODEL


class GenerationProviderTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "DEEPSEEK_API_KEY": "offline-deepseek",
            "OPENAI_API_KEY": "offline-openai",
            "GATEWAY_KEY": "offline-gateway",
        }, clear=True))
        self.client = self.enterContext(patch.object(cli, "OpenAIChatClient"))
        self.connect = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network disabled")))

    def tearDown(self):
        self.connect.assert_not_called()

    def args(self, *options):
        with patch.object(sys, "argv", ["generate_answers.py", "--query", "示例", *options]):
            return cli.parse_args()

    def config(self, *options):
        cli.build_llm_client(self.args(*options))
        return self.client.call_args.args[0]

    def test_deepseek_default_uses_only_its_own_key_and_endpoint(self):
        os.environ.update(OPENAI_BASE_URL="https://gateway.example/v1", OPENAI_MODEL="gateway-model")
        config = self.config()
        self.assertEqual((config.api_key, config.base_url, config.model, config.max_retries),
                         ("offline-deepseek", FLASH_BASE_URL, "deepseek-chat", 0))

    def test_openai_arguments_honor_legacy_configuration_and_overrides(self):
        os.environ.update(OPENAI_BASE_URL="https://gateway.example/v1", OPENAI_MODEL="legacy-model")
        for selector in (("--api-key-env", "OPENAI_API_KEY"), ("--provider", "openai")):
            with self.subTest(selector=selector):
                config = self.config(*selector)
                self.assertEqual((config.api_key, config.base_url, config.model),
                                 ("offline-openai", "https://gateway.example/v1", "legacy-model"))
        config = self.config("--provider", "openai", "--base-url", "https://api.openai.com/v1", "--model", "override")
        self.assertEqual((config.base_url, config.model), ("https://api.openai.com/v1", "override"))

    def test_openai_without_a_configured_gateway_uses_official_origin(self):
        config = self.config("--api-key-env", "OPENAI_API_KEY")
        self.assertEqual((config.api_key, config.base_url, config.model),
                         ("offline-openai", "https://api.openai.com/v1", "gpt-4o-mini"))

    def test_incompatible_provider_key_and_host_rejected_before_client(self):
        for options in (
            ("--provider", "deepseek", "--api-key-env", "OPENAI_API_KEY"),
            ("--provider", "openai", "--api-key-env", "DEEPSEEK_API_KEY"),
            ("--api-key-env", "OPENAI_API_KEY", "--base-url", "https://API.DEEPSEEK.COM.:443/v1"),
            ("--base-url", "https://gateway.example/v1"),
            ("--base-url", "http://api.deepseek.com/v1"),
            ("--base-url", "https://api.deepseek.com:8443/v1"),
            ("--provider", "custom", "--api-key-env", "OPENAI_API_KEY", "--model", "x", "--base-url", "https://api.deepseek.com/v1"),
            ("--provider", "custom", "--base-url", "https://gateway.example/v1", "--model", "x"),
            ("--api-key-env", "GATEWAY_KEY", "--model", "x"),
            ("--api-key-env", "GATEWAY_KEY", "--base-url", "https://gateway.example/v1"),
            ("--api-key-env", "GATEWAY_KEY", "--model", "x", "--base-url", "https://user:offline-password@gateway.example/v1"),
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError) as err:
                    self.config(*options)
                self.assertNotIn("offline-", str(err.exception))
                self.client.assert_not_called()

    def test_legacy_openai_environment_cannot_redirect_key_to_deepseek(self):
        os.environ.update(OPENAI_BASE_URL=FLASH_BASE_URL, OPENAI_MODEL=FLASH_MODEL)
        with self.assertRaises(ValueError):
            self.config("--api-key-env", "OPENAI_API_KEY")
        self.client.assert_not_called()

    def test_explicit_custom_compatible_gateway_and_loopback(self):
        for base in ("https://gateway.example/v1", "http://127.0.0.1:8000/v1"):
            with self.subTest(base=base):
                config = self.config("--api-key-env", "GATEWAY_KEY", "--base-url", base, "--model", "gateway-model")
                self.assertEqual((config.api_key, config.base_url, config.model),
                                 ("offline-gateway", base, "gateway-model"))

    def test_cli_rejects_bad_route_before_retrieving_or_reading_credentials(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": FLASH_BASE_URL}), \
             patch.object(sys, "argv", ["generate_answers.py", "--query", "示例", "--api-key-env", "OPENAI_API_KEY"]), \
             patch.object(cli, "write_jsonl") as write, patch.object(cli, "read_index_identity") as read_index:
            with self.assertRaises(SystemExit) as err:
                cli.main()
        self.assertNotIn("offline-", str(err.exception))
        write.assert_not_called()
        read_index.assert_not_called()
        self.client.assert_not_called()

    def test_dry_run_uses_no_generation_credentials(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(cli.build_llm_client(self.args("--dry-run")))
        self.client.assert_not_called()


    def judge_config(self, *options):
        with patch.object(sys, "argv", ["evaluate_generation.py", "--pred", "offline.jsonl", "--llm-judge", *options]), \
             patch.object(judge, "OpenAIChatClient") as factory:
            judge.build_judge_client(judge.parse_args())
            return factory.call_args.args[0]

    def test_both_entries_reject_ambiguous_authorities_before_construction(self):
        for host in ("gateway。example", "ｇateway.example", "gateway%2eexample"):
            base = "https://" + host + "/v1"
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    self.config("--provider", "openai", "--base-url", base)
                with self.assertRaises(ValueError):
                    self.judge_config("--judge-base-url", base)
                self.client.assert_not_called()

    def test_judge_defaults_to_official_openai_and_preserves_legacy_settings(self):
        default = self.judge_config()
        self.assertEqual((default.api_key, default.base_url, default.model),
                         ("offline-openai", "https://api.openai.com/v1", "gpt-5.4-mini"))
        os.environ.update(OPENAI_BASE_URL="https://gateway.example/v1", OPENAI_MODEL="legacy-fallback",
                          OPENAI_JUDGE_MODEL="legacy-judge")
        for options in ((), ("--judge-provider", "openai"), ("--judge-api-key-env", "OPENAI_API_KEY")):
            with self.subTest(options=options):
                config = self.judge_config(*options)
                self.assertEqual((config.api_key, config.base_url, config.model),
                                 ("offline-openai", "https://gateway.example/v1", "legacy-judge"))

    def test_judge_rejects_implicit_and_explicit_cross_provider_credentials(self):
        os.environ.update(OPENAI_BASE_URL=FLASH_BASE_URL, OPENAI_MODEL=FLASH_MODEL)
        for options in ((), ("--judge-base-url", FLASH_BASE_URL),
                        ("--judge-provider", "deepseek", "--judge-api-key-env", "OPENAI_API_KEY"),
                        ("--judge-provider", "openai", "--judge-api-key-env", "DEEPSEEK_API_KEY"),
                        ("--judge-provider", "deepseek", "--judge-api-key-env", "GATEWAY_KEY")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.judge_config(*options)
        with patch.object(judge, "OpenAIChatClient") as factory, patch.object(judge, "load_generated_rows") as read, \
             patch.object(sys, "argv", ["evaluate_generation.py", "--pred", "offline.jsonl", "--llm-judge"]):
            with self.assertRaises(SystemExit) as err:
                judge.main()
            self.assertNotIn("offline-", str(err.exception))
            factory.assert_not_called()
            read.assert_not_called()

    def test_explicit_deepseek_and_custom_judge(self):
        os.environ.update(OPENAI_BASE_URL="https://other.example/v1", OPENAI_JUDGE_MODEL="other-model")
        for options in (("--judge-provider", "deepseek"), ("--judge-api-key-env", "DEEPSEEK_API_KEY")):
            config = self.judge_config(*options)
            self.assertEqual((config.api_key, config.base_url, config.model),
                             ("offline-deepseek", FLASH_BASE_URL, FLASH_MODEL))
        custom = self.judge_config("--judge-provider", "custom", "--judge-api-key-env", "GATEWAY_KEY",
                                   "--judge-base-url", "https://GATEWAY.example:443/v1", "--judge-model", "judge-x")
        self.assertEqual((custom.api_key, custom.base_url, custom.model),
                         ("offline-gateway", "https://gateway.example/v1", "judge-x"))
