import pytest
from pydantic import ValidationError

from veriops.config import Settings


def test_settings_default(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    assert settings.request_timeout_s == 30
    assert settings.max_retries == 3
    assert settings.smart_model == "gemini-3.5-flash"


def test_settings_reads_env_overrides(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("VERIOPS_MAX_RETRIES", "5")

    settings = Settings(_env_file=None)

    assert settings.max_retries == 5
    assert isinstance(settings.max_retries, int)
    assert settings.gemini_api_key.get_secret_value() == "test-key"


def test_settings_rejects_invalid_timeout():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, request_timeout_s=-1)


def test_settings_parses_comma_separated_gemini_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " key1 , key2, ,key3 ")
    settings = Settings(_env_file=None)

    assert settings.get_gemini_api_keys() == ["key1", "key2", "key3"]


def test_settings_returns_empty_list_when_no_gemini_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    assert settings.get_gemini_api_keys() == []

