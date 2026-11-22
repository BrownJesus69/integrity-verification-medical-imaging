"""Verify storage precedence, path construction, and explicit configuration errors."""

from pathlib import Path

import pytest

from medtamper.config import ConfigError, data_dir, data_root, load_toml, repo_root


def write_config(root: Path, data: Path, name: str = "storage.toml") -> None:
    folder = root / "configs"
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(
        f'[storage]\ndata_root = {str(data)!r}\n[storage.subdirs]\nraw = "images"\n',
        encoding="utf-8",
    )


def test_environment_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    write_config(tmp_path, tmp_path / "configured")
    expected = tmp_path / "external"
    monkeypatch.setenv("MEDTAMPER_DATA_ROOT", str(expected))
    assert data_root(root=tmp_path) == expected


def test_data_subpaths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEDTAMPER_DATA_ROOT", raising=False)
    write_config(tmp_path, tmp_path / "artifacts")
    assert data_dir("raw", root=tmp_path) == tmp_path / "artifacts" / "images"
    assert data_dir("cache", root=tmp_path) == tmp_path / "artifacts" / "cache"


def test_local_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEDTAMPER_DATA_ROOT", raising=False)
    write_config(tmp_path, tmp_path / "default")
    write_config(tmp_path, tmp_path / "local", "storage.local.toml")
    assert data_root(root=tmp_path) == tmp_path / "local"


def test_missing_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MEDTAMPER_DATA_ROOT", raising=False)
    with pytest.raises(ConfigError, match="No storage configuration"):
        data_root(root=tmp_path)


def test_root_lookup(tmp_path: Path) -> None:
    write_config(tmp_path, tmp_path / "artifacts")
    nested = tmp_path / "src" / "package"
    nested.mkdir(parents=True)
    assert repo_root(start=nested) == tmp_path


def test_invalid_toml(tmp_path: Path) -> None:
    path = tmp_path / "invalid.toml"
    path.write_text("[broken", encoding="utf-8")
    with pytest.raises(ConfigError, match="Cannot load configuration"):
        load_toml(path)
