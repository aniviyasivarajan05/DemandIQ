import importlib
import logging
from dataclasses import replace

import pytest

from demandiq.__main__ import main
from demandiq.config import PROJECT_ROOT, load_settings
from demandiq.errors import ConfigurationError, DemandIQError
from demandiq.logging_config import configure_logging


@pytest.mark.parametrize(
    "name",
    [
        "ingestion", "validation", "features", "forecasting", "evaluation",
        "inventory", "analytics", "database", "api", "dashboard",
    ],
)
def test_module_imports(name):
    importlib.import_module(f"demandiq.{name}")


def test_defaults(tmp_path):
    settings = load_settings(tmp_path / "missing.env")
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.m5_dir == PROJECT_ROOT / "data" / "raw" / "m5"
    assert settings.log_level == "INFO"
    assert settings.default_model == "blend_50_50"
    assert settings.fallback_model == "moving_average_28"


def test_environment_overrides_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DEMANDIQ_LOG_LEVEL=debug\nDEMANDIQ_DATA_DIR=from_file\n", encoding="utf-8"
    )
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path / "from_env"))
    settings = load_settings(env_file)
    assert settings.log_level == "DEBUG"
    assert settings.data_dir == tmp_path / "from_env"


def test_relative_data_dir_uses_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", "other")
    assert load_settings(tmp_path / "missing.env").data_dir == PROJECT_ROOT / "other"


def test_env_example_is_valid():
    path = PROJECT_ROOT / ".env.example"
    assert path.is_file()
    # Only the addresses of the databases have no default.
    assert replace(load_settings(path), test_database_url=None) == replace(
        load_settings(PROJECT_ROOT / "missing.env"), test_database_url=None)


def test_invalid_log_level_gives_useful_error(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMANDIQ_LOG_LEVEL", "LOUD")
    with pytest.raises(ConfigurationError, match="DEMANDIQ_LOG_LEVEL.*LOUD") as error:
        load_settings(tmp_path / "missing.env")
    assert isinstance(error.value, DemandIQError)


@pytest.mark.parametrize("name", ["DEMANDIQ_DEFAULT_MODEL", "DEMANDIQ_FALLBACK_MODEL"])
def test_model_settings_are_checked(tmp_path, monkeypatch, name):
    monkeypatch.setenv(name, " Naive ")
    settings = load_settings(tmp_path / "missing.env")
    assert "naive" in (settings.default_model, settings.fallback_model)
    monkeypatch.setenv(name, "arima")  # Runs only on a product sample.
    with pytest.raises(ConfigurationError, match=f"{name}.*arima"):
        load_settings(tmp_path / "missing.env")


def test_logging_filters_by_level_and_does_not_duplicate(capsys):
    configure_logging("INFO")
    configure_logging("WARNING")
    logger = logging.getLogger("demandiq.test")
    logger.info("hidden")
    logger.warning("shown")
    output = capsys.readouterr().err
    assert "hidden" not in output
    assert output.count("shown") == 1


def test_main_creates_dataset_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DEMANDIQ_LOG_LEVEL", "INFO")
    assert main() == 0
    assert (tmp_path / "data" / "raw" / "m5").is_dir()
    output = capsys.readouterr().err
    assert "is ready" in output
    assert "Default forecast model: blend_50_50 (fallback: moving_average_28)" in output


def test_main_reports_bad_config(monkeypatch, capsys):
    monkeypatch.setenv("DEMANDIQ_LOG_LEVEL", "LOUD")
    assert main() == 1
    assert "DEMANDIQ_LOG_LEVEL" in capsys.readouterr().err


def test_main_reports_unusable_data_dir(tmp_path, monkeypatch, capsys):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setenv("DEMANDIQ_DATA_DIR", str(blocker))
    assert main() == 1
    assert "Cannot create data directory" in capsys.readouterr().err
