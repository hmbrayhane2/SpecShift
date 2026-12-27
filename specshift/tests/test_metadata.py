from importlib.metadata import version

import specshift


def test_version_and_public_names():
    assert version("specshift-audit") == specshift.__version__
    assert all(hasattr(specshift, name) for name in specshift.__all__)
