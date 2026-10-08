import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture(scope="session")
def n2_10o():
    from sqd_chemistry.chem import R_EQ, build_system
    return build_system(R_EQ, "10o")


@pytest.fixture(scope="session")
def fez():
    from qcore.hwjob import get_backend
    return get_backend("fake:fez")
