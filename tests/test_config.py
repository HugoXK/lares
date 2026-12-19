import json
import os
import unittest
from unittest.mock import patch

from lares.config import Config, ConfigError
from lares.tracing import clean_attributes, configure_redaction, redact_text


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        config = Config()
        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 8787)
        self.assertEqual(config.sqlite_path, "lares.db")

    def test_is_postgres(self):
        self.assertTrue(Config(database_url="postgresql://x").is_postgres)
        self.assertTrue(Config(database_url="postgres://x").is_postgres)
        self.assertFalse(Config(database_url="sqlite:///x").is_postgres)
        self.assertFalse(Config(database_url="memory").is_postgres)

    def test_sqlite_path_variants(self):
        self.assertEqual(Config(database_url="memory").sqlite_path, ":memory:")
        self.assertEqual(
            Config(database_url="sqlite:///tmp/lares.db").sqlite_path, "tmp/lares.db"
        )
        self.assertEqual(Config(database_url="/tmp/x.db").sqlite_path, "/tmp/x.db")

    def test_from_env(self):
        env = {
            "LARES_HOST": "0.0.0.0",
            "LARES_PORT": "9000",
            "LARES_DATABASE_URL": "sqlite:///data/lares.db",
            "LARES_TOKEN": "secret",
            "LARES_LOG_JSON": "false",
            "LARES_RATE_LIMIT_PER_MINUTE": "30",
            "LARES_RATE_LIMIT_BURST": "5",
            "LARES_ALLOWED_ORIGINS": "https://a.example,https://b.example",
        }
        with patch.dict(os.environ, env, clear=False):
            config = Config.from_env()
        self.assertEqual(config.host, "0.0.0.0")
        self.assertEqual(config.port, 9000)
        self.assertEqual(config.token, "secret")
        self.assertFalse(config.log_json)
        self.assertEqual(config.rate_limit_per_minute, 30)
        self.assertEqual(config.rate_limit_burst, 5)
        self.assertEqual(
            config.allowed_origins, ("https://a.example", "https://b.example")
        )

    def test_invalid_numbers_fall_back(self):
        with patch.dict(os.environ, {"LARES_PORT": "not-a-number"}, clear=False):
            config = Config.from_env()
        self.assertEqual(config.port, 8787)

    def test_model_output_budget(self):
        self.assertEqual(Config().model_max_tokens, 2048)
        with patch.dict(
            os.environ, {"LARES_MODEL_MAX_TOKENS": "4096"}, clear=False
        ):
            self.assertEqual(Config.from_env().model_max_tokens, 4096)
        with patch.dict(
            os.environ, {"LARES_MODEL_MAX_TOKENS": "nonsense"}, clear=False
        ):
            self.assertEqual(Config.from_env().model_max_tokens, 2048)
        with patch.dict(os.environ, {"LARES_MODEL_MAX_TOKENS": "0"}, clear=False):
            self.assertEqual(Config.from_env().model_max_tokens, 1)

    def test_model_required_flag(self):
        self.assertFalse(Config().model_required)
        with patch.dict(os.environ, {"LARES_MODEL_REQUIRED": "1"}, clear=False):
            self.assertTrue(Config.from_env().model_required)
        with patch.dict(os.environ, {"LARES_MODEL_REQUIRED": "0"}, clear=False):
            self.assertFalse(Config.from_env().model_required)

    def test_model_continuations_are_bounded(self):
        self.assertEqual(Config().model_continuations, 0)
        with patch.dict(
            os.environ, {"LARES_MODEL_CONTINUATIONS": "2"}, clear=False
        ):
            self.assertEqual(Config.from_env().model_continuations, 2)
        with patch.dict(
            os.environ, {"LARES_MODEL_CONTINUATIONS": "-3"}, clear=False
        ):
            self.assertEqual(Config.from_env().model_continuations, 0)
        with patch.dict(
            os.environ, {"LARES_MODEL_CONTINUATIONS": "99"}, clear=False
        ):
            self.assertEqual(Config.from_env().model_continuations, 8)

    def test_embedding_and_retention_config(self):
        env = {
            "LARES_EMBEDDING_BASE_URL": "https://api.test/v1",
            "LARES_EMBEDDING_API_KEY": "key",
            "LARES_EMBEDDING_MODEL": "embed-1",
            "LARES_EMBEDDING_DIM": "64",
            "LARES_EMBEDDING_TIMEOUT": "2.5",
            "LARES_RETENTION_DAYS": "30",
        }
        with patch.dict(os.environ, env, clear=False):
            config = Config.from_env()
        self.assertEqual(config.embedding_base_url, "https://api.test/v1")
        self.assertEqual(config.embedding_api_key, "key")
        self.assertEqual(config.embedding_model, "embed-1")
        self.assertEqual(config.embedding_dim, 64)
        self.assertEqual(config.embedding_timeout, 2.5)
        self.assertEqual(config.retention_days, 30.0)

    def test_hnsw_tuning_config(self):
        self.assertEqual(Config().embedding_hnsw_m, 16)
        self.assertEqual(Config().embedding_hnsw_ef_construction, 64)
        self.assertEqual(Config().embedding_hnsw_ef_search, 40)
        self.assertEqual(Config().embedding_hnsw_ef_search_max, 200)
        env = {
            "LARES_EMBEDDING_HNSW_M": "32",
            "LARES_EMBEDDING_HNSW_EF_CONSTRUCTION": "128",
            "LARES_EMBEDDING_HNSW_EF_SEARCH": "80",
            "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX": "160",
        }
        with patch.dict(os.environ, env, clear=True):
            config = Config.from_env()
        self.assertEqual(config.embedding_hnsw_m, 32)
        self.assertEqual(config.embedding_hnsw_ef_construction, 128)
        self.assertEqual(config.embedding_hnsw_ef_search, 80)
        self.assertEqual(config.embedding_hnsw_ef_search_max, 160)

    def test_hnsw_tuning_rejects_a_bad_value_by_name(self):
        for name in (
            "LARES_EMBEDDING_HNSW_M",
            "LARES_EMBEDDING_HNSW_EF_CONSTRUCTION",
            "LARES_EMBEDDING_HNSW_EF_SEARCH",
            "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX",
        ):
            for value in ("0", "-3", "not-a-number"):
                with self.subTest(name=name, value=value):
                    with patch.dict(os.environ, {name: value}, clear=True):
                        with self.assertRaises(ConfigError) as caught:
                            Config.from_env()
                    self.assertIn(name, str(caught.exception))

    def test_hnsw_ceiling_must_not_be_below_the_query_value(self):
        with patch.dict(
            os.environ,
            {
                "LARES_EMBEDDING_HNSW_EF_SEARCH": "80",
                "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX": "79",
            },
            clear=True,
        ):
            with self.assertRaises(ConfigError) as caught:
                Config.from_env()
        self.assertIn("LARES_EMBEDDING_HNSW_EF_SEARCH_MAX", str(caught.exception))
        with patch.dict(
            os.environ,
            {
                "LARES_EMBEDDING_HNSW_EF_SEARCH": "80",
                "LARES_EMBEDDING_HNSW_EF_SEARCH_MAX": "80",
            },
            clear=True,
        ):
            self.assertEqual(Config.from_env().embedding_hnsw_ef_search_max, 80)

    def test_stripe_config(self):
        with patch.dict(
            os.environ,
            {
                "LARES_STRIPE_WEBHOOK_SECRET": "whsec",
                "LARES_WEBHOOK_TOLERANCE": "60",
            },
            clear=False,
        ):
            config = Config.from_env()
        self.assertEqual(config.stripe_webhook_secret, "whsec")
        self.assertEqual(config.webhook_tolerance, 60)

    def test_idempotency_ttl(self):
        self.assertEqual(Config().idempotency_ttl, 24 * 3600)
        with patch.dict(
            os.environ, {"LARES_IDEMPOTENCY_TTL": "3600"}, clear=False
        ):
            self.assertEqual(Config.from_env().idempotency_ttl, 3600)

    def test_stream_include_usage_defaults_on_and_can_be_disabled(self):
        self.assertTrue(Config().stream_include_usage)
        with patch.dict(
            os.environ, {"LARES_STREAM_INCLUDE_USAGE": "false"}, clear=False
        ):
            self.assertFalse(Config.from_env().stream_include_usage)
        with patch.dict(
            os.environ, {"LARES_STREAM_INCLUDE_USAGE": "1"}, clear=False
        ):
            self.assertTrue(Config.from_env().stream_include_usage)

    def test_stream_replay_bounds_defaults(self):
        config = Config()
        self.assertEqual(config.stream_replay_ttl, 300.0)
        self.assertEqual(config.stream_replay_max_frames, 1024)
        self.assertEqual(config.stream_replay_max_turns, 64)

    def test_stream_replay_bounds_from_env(self):
        with patch.dict(
            os.environ,
            {
                "LARES_STREAM_REPLAY_TTL": "12.5",
                "LARES_STREAM_REPLAY_MAX_FRAMES": "7",
                "LARES_STREAM_REPLAY_MAX_TURNS": "3",
            },
            clear=False,
        ):
            config = Config.from_env()
        self.assertEqual(config.stream_replay_ttl, 12.5)
        self.assertEqual(config.stream_replay_max_frames, 7)
        self.assertEqual(config.stream_replay_max_turns, 3)

    def test_stream_replay_bounds_reject_invalid_values(self):
        cases = [
            ("LARES_STREAM_REPLAY_TTL", "0"),
            ("LARES_STREAM_REPLAY_TTL", "-1"),
            ("LARES_STREAM_REPLAY_TTL", "soon"),
            ("LARES_STREAM_REPLAY_TTL", "nan"),
            ("LARES_STREAM_REPLAY_TTL", "inf"),
            ("LARES_STREAM_REPLAY_MAX_FRAMES", "0"),
            ("LARES_STREAM_REPLAY_MAX_FRAMES", "-1"),
            ("LARES_STREAM_REPLAY_MAX_FRAMES", "many"),
            ("LARES_STREAM_REPLAY_MAX_TURNS", "0"),
            ("LARES_STREAM_REPLAY_MAX_TURNS", "-1"),
            ("LARES_STREAM_REPLAY_MAX_TURNS", "many"),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=value):
                with patch.dict(os.environ, {name: value}, clear=False):
                    with self.assertRaisesRegex(ValueError, name):
                        Config.from_env()

    def test_budget_config(self):
        self.assertEqual(Config().budget_mode, "off")
        self.assertEqual(Config().budget_period, "month")
        with patch.dict(
            os.environ,
            {
                "LARES_BUDGET_MODE": "reject",
                "LARES_BUDGET_PERIOD": "day",
                "LARES_BUDGET_TENANT_MICROS": "5000000",
                "LARES_BUDGET_CHARACTER_MICROS": "500000",
                "LARES_BUDGET_CACHE_SECONDS": "0.5",
            },
            clear=False,
        ):
            config = Config.from_env()
        self.assertEqual(config.budget_mode, "reject")
        self.assertEqual(config.budget_period, "day")
        self.assertEqual(config.budget_tenant_micros, 5_000_000)
        self.assertEqual(config.budget_character_micros, 500_000)
        self.assertEqual(config.budget_cache_seconds, 0.5)

        with patch.dict(
            os.environ, {"LARES_BUDGET_MODE": "enforce"}, clear=False
        ):
            with self.assertRaises(ValueError):
                Config.from_env()
        with patch.dict(
            os.environ,
            {"LARES_BUDGET_MODE": "reject", "LARES_BUDGET_PERIOD": "week"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                Config.from_env()


    def test_tracing_and_otlp_config(self):
        env = {
            "LARES_TRACE_SAMPLE_RATE": "2.5",
            "LARES_TRACE_ATTRIBUTE_ALLOWLIST": "tenant_id,model",
            "LARES_TRACE_TENANT_ATTRIBUTE_ALLOWLIST": '{"acme": ["tenant_id", "cost_micros"]}',
            "LARES_TRACE_REDACT_PATTERNS": json.dumps([r"\bZYX-\d{4}\b"]),
            "LARES_OTLP_ENDPOINT": "http://collector:4318",
            "LARES_OTLP_SERVICE_NAME": "lares-api",
            "LARES_OTLP_TIMEOUT": "2.5",
            "LARES_OTLP_HEADERS": '{"Authorization": "Bearer token"}',
        }
        with patch.dict(os.environ, env, clear=False):
            config = Config.from_env()
        self.assertEqual(config.trace_sample_rate, 1.0)
        self.assertEqual(config.trace_attribute_allowlist, ("tenant_id", "model"))
        self.assertEqual(
            dict(config.trace_tenant_attribute_allowlists)["acme"],
            ("tenant_id", "cost_micros"),
        )
        self.assertEqual(
            config.trace_redact_patterns, (r"\bZYX-\d{4}\b",)
        )
        self.assertEqual(config.otlp_endpoint, "http://collector:4318")
        self.assertEqual(config.otlp_service_name, "lares-api")
        self.assertEqual(config.otlp_timeout, 2.5)
        self.assertEqual(
            dict(config.otlp_headers)["Authorization"], "Bearer token"
        )

    def test_redact_patterns_keep_brace_quantifiers_intact(self):
        pattern = r"\b\d{2,3}\b"
        with patch.dict(
            os.environ,
            {"LARES_TRACE_REDACT_PATTERNS": json.dumps([pattern])},
            clear=False,
        ):
            config = Config.from_env()
        self.assertEqual(config.trace_redact_patterns, (pattern,))

    def test_json_redact_pattern_with_quantifier_redacts_end_to_end(self):
        pattern = r"\b\d{2,3}\b"
        with patch.dict(
            os.environ,
            {"LARES_TRACE_REDACT_PATTERNS": json.dumps([pattern])},
            clear=False,
        ):
            config = Config.from_env()
        self.addCleanup(configure_redaction)
        configure_redaction(config.trace_redact_patterns)
        self.assertEqual(redact_text("postal 123 end"), "postal [redacted] end")
        self.assertEqual(redact_text("year 2024 stays"), "year 2024 stays")

    def test_comma_separated_redact_patterns_fail_fast(self):
        with patch.dict(
            os.environ,
            {"LARES_TRACE_REDACT_PATTERNS": r"token=[a-z]{2,4}"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                Config.from_env()

    def test_configured_pattern_redacts_identifier_attributes_end_to_end(self):
        pattern = r"tenant=[a-z]+"
        with patch.dict(
            os.environ,
            {"LARES_TRACE_REDACT_PATTERNS": json.dumps([pattern])},
            clear=False,
        ):
            config = Config.from_env()
        self.addCleanup(configure_redaction)
        configure_redaction(config.trace_redact_patterns)
        cleaned = clean_attributes(
            {
                "tenant_id": "tenant=acme",
                "conversation_id": "conv_423730561100",
                "note": "tenant=acme called 13800138000",
            }
        )
        self.assertEqual(cleaned["tenant_id"], "[redacted]")
        # The phone-rule exemption for identifier keys still holds: an opaque
        # digit-heavy handle is not a phone number.
        self.assertEqual(cleaned["conversation_id"], "conv_423730561100")
        self.assertEqual(cleaned["note"], "[redacted] called [number]")

    def test_bad_trace_allowlist_json_fails_fast(self):
        with patch.dict(
            os.environ,
            {"LARES_TRACE_TENANT_ATTRIBUTE_ALLOWLIST": "not-json"},
            clear=False,
        ):
            with self.assertRaises(ValueError):
                Config.from_env()


if __name__ == "__main__":
    unittest.main()
