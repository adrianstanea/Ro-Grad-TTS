"""Shared pytest configuration for the Grad-TTS fork's tests."""


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: a slow test (the full suite runs it; deselect with -m 'not slow')")
