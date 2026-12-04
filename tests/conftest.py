"""Synthetic project fixtures; no real datasets or external assets."""

import socket

import pytest
import torch
import yaml

from gridvision.config import load_config


@pytest.fixture(autouse=True)
def offline_cpu_by_default(request, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Tests must not use network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    if request.node.get_closest_marker("gpu") is None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def config_factory(tmp_path):
    def create(**overrides):
        data = {"device": "cpu", **overrides}
        source = tmp_path / "config.yaml"
        source.write_text(yaml.safe_dump(data), encoding="utf-8")
        return load_config(tmp_path, source)

    return create
