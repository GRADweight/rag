from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from gradweight_rag import (
    EVERYONE,
    AccessPolicy,
    Classification,
    ConfigurationError,
    Principal,
    is_authorized,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("öffentlich", Classification.PUBLIC),
        ("Oeffentlich", Classification.PUBLIC),
        ("public", Classification.PUBLIC),
        ("INTERN", Classification.INTERNAL),
        ("vertraulich", Classification.CONFIDENTIAL),
        ("streng vertraulich", Classification.STRICTLY_CONFIDENTIAL),
        ("streng_vertraulich", Classification.STRICTLY_CONFIDENTIAL),
        ("strictly-confidential", Classification.STRICTLY_CONFIDENTIAL),
        (2, Classification.CONFIDENTIAL),
        (Classification.INTERNAL, Classification.INTERNAL),
    ],
)
def test_classification_parse(raw: str | int, expected: Classification) -> None:
    assert Classification.parse(raw) is expected


@pytest.mark.parametrize("raw", ["geheim", "", 7, -1, True])
def test_classification_parse_rejects_unknown(raw: str | int) -> None:
    with pytest.raises(ConfigurationError):
        Classification.parse(raw)


def test_labels_are_german() -> None:
    assert [c.label for c in Classification] == [
        "öffentlich",
        "intern",
        "vertraulich",
        "streng vertraulich",
    ]


@pytest.mark.parametrize(
    "bad",
    ["", " hr", "hr ", "h\x00r", "x" * 257, "a*b"],
)
def test_invalid_names_are_rejected(bad: str) -> None:
    with pytest.raises(ConfigurationError):
        AccessPolicy.create("intern", groups=[bad])
    with pytest.raises(ConfigurationError):
        Principal.create("u", groups=[bad])


def test_everyone_only_in_policies() -> None:
    AccessPolicy.create("intern", groups=[EVERYONE])
    with pytest.raises(ConfigurationError):
        Principal.create("u", groups=[EVERYONE])
    with pytest.raises(ConfigurationError):
        AccessPolicy.create("intern", users=[EVERYONE])
    with pytest.raises(ConfigurationError):
        Principal.create(EVERYONE)


def test_single_string_is_not_a_group_collection() -> None:
    with pytest.raises(ConfigurationError):
        AccessPolicy.create("intern", groups="hr")
    with pytest.raises(ConfigurationError):
        Principal.create("u", groups="hr")


def test_non_string_names_are_rejected() -> None:
    with pytest.raises(ConfigurationError):
        AccessPolicy.create("intern", groups=[1])  # type: ignore[list-item]


def test_policy_roundtrip_and_unknown_fields() -> None:
    policy = AccessPolicy.create("vertraulich", groups=["hr", "gl"], users=["a"])
    assert AccessPolicy.from_dict(policy.to_dict()) == policy
    with pytest.raises(ConfigurationError):
        AccessPolicy.from_dict({"classification": "intern", "role": "x"})
    with pytest.raises(ConfigurationError):
        AccessPolicy.from_dict({"groups": ["hr"]})
    with pytest.raises(ConfigurationError):
        AccessPolicy.from_dict({"classification": "intern", "groups": "hr"})
    with pytest.raises(ConfigurationError):
        AccessPolicy.from_dict({"classification": 1.5})


def test_public_policy_and_empty_policy() -> None:
    assert is_authorized(Principal.create("gast"), AccessPolicy.public())
    nobody = AccessPolicy.create("öffentlich")
    assert not nobody.grants_anyone
    assert not is_authorized(Principal.create("gast", clearance="streng vertraulich"), nobody)


def test_truth_table() -> None:
    hr = Principal.create("b.meier", groups=["hr"], clearance="vertraulich")
    staff = Principal.create("a.keller", groups=["mitarbeitende"], clearance="intern")
    salary = AccessPolicy.create("vertraulich", groups=["hr"])
    personal = AccessPolicy.create("intern", groups=["hr"], users=["a.keller"])
    strategy = AccessPolicy.create("streng vertraulich", groups=["hr"])
    assert is_authorized(hr, salary)
    assert not is_authorized(staff, salary)  # Gruppe fehlt und Stufe zu tief
    assert is_authorized(staff, personal)  # namentlich freigegeben
    assert is_authorized(hr, personal)
    assert not is_authorized(hr, strategy)  # Gruppe stimmt, Stufe zu tief
    named_but_low = Principal.create("a.keller", clearance="öffentlich")
    assert not is_authorized(named_but_low, personal)  # Name allein genügt nicht


def test_principal_is_hashable_and_frozen() -> None:
    p = Principal.create("u", groups=["b", "a"], clearance="intern")
    assert p == Principal.create("u", groups=["a", "b"], clearance=1)
    assert len({p, Principal.create("u", groups=["a", "b"], clearance="intern")}) == 1
    with pytest.raises(AttributeError):
        p.user_id = "x"  # type: ignore[misc]


GROUPS = st.frozensets(st.sampled_from(["a", "b", "c"]))
CLEARANCE = st.sampled_from(list(Classification))
POLICIES = st.builds(
    AccessPolicy,
    classification=CLEARANCE,
    groups=st.frozensets(st.sampled_from(["a", "b", "c", EVERYONE])),
    users=st.frozensets(st.sampled_from(["u1", "u2"])),
)


@given(
    policy=POLICIES,
    user=st.sampled_from(["u1", "u2", "u3"]),
    groups=GROUPS,
    extra=GROUPS,
    clearance=CLEARANCE,
    higher=CLEARANCE,
)
def test_more_rights_never_reduce_access(
    policy: AccessPolicy,
    user: str,
    groups: frozenset[str],
    extra: frozenset[str],
    clearance: Classification,
    higher: Classification,
) -> None:
    base = Principal(user, groups, clearance)
    more = Principal(user, groups | extra, max(clearance, higher))
    if is_authorized(base, policy):
        assert is_authorized(more, policy)


@given(policy=POLICIES, user=st.sampled_from(["u1", "u2", "u3"]), groups=GROUPS, c=CLEARANCE)
def test_clearance_below_classification_always_denies(
    policy: AccessPolicy, user: str, groups: frozenset[str], c: Classification
) -> None:
    if c < policy.classification:
        assert not is_authorized(Principal(user, groups, c), policy)
