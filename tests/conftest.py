"""Fixtures shared across the suite.

The small policy exists because the shipped one trains a few hundred models per
audit and the suite should not. It is smaller in every dimension and identical in
shape, so a test that passes on it is testing the same code paths; where a test
genuinely needs the shipped configuration it asks for `shipped_policy` and says
why.
"""

from __future__ import annotations

import copy

import pytest
import yaml

from runprov.config import DEFAULT_POLICY_PATH, load_policy, policy_from_mapping
from runprov.inputs import build_inputs


@pytest.fixture(scope="session")
def shipped_policy():
    return load_policy(DEFAULT_POLICY_PATH)


@pytest.fixture
def raw_policy():
    return yaml.safe_load(DEFAULT_POLICY_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def small_policy(raw_policy):
    small = copy.deepcopy(raw_policy)
    small["dataset"]["rows"] = 400
    small["run"]["epochs"] = 3
    small["run"]["batch_size"] = 32
    small["audit"]["replications"] = 3
    return policy_from_mapping(small, source="configs/policy.yaml")


@pytest.fixture
def small_inputs(small_policy):
    return build_inputs(small_policy, environ={})
