import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

BASE_URL = "http://127.0.0.1:8000"


def get(path, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with urlopen(Request(BASE_URL + path, headers=headers), timeout=5) as response:
        return json.load(response)


@pytest.fixture
def token_for():
    return lambda user: os.environ[f"NIMBUS_TOKEN_{user.upper()}"]


def test_health_checks_both_stores():
    result = get("/health")
    assert result["postgresql"] == result["qdrant"] == "ok"


def test_account_depends_on_token(token_for):
    alice = get("/account", token_for("alice"))
    boris = get("/account", token_for("boris"))
    assert (alice["tenant_id"], alice["plan"]) == ("aurora", "Team")
    assert (boris["tenant_id"], boris["plan"]) == ("borealis", "Business")


@pytest.mark.parametrize("path", ["/account", "/services/auth/status", "/tickets/T100"])
def test_unknown_token_is_rejected(path):
    with pytest.raises(HTTPError) as error:
        get(path, "invalid-local-test-token")
    assert error.value.code == 401


@pytest.mark.parametrize(
    ("user", "region", "status"),
    [("alice", "eu", "operational"), ("boris", "us", "outage")],
)
def test_service_status_uses_region_of_current_organization(token_for, user, region, status):
    response = get("/services/auth/status?region=elsewhere", token_for(user))
    assert (response["region"], response["status"]) == (region, status)


def test_unknown_service_returns_not_found(token_for):
    with pytest.raises(HTTPError) as error:
        get("/services/unknown/status", token_for("alice"))
    assert error.value.code == 404


def test_malformed_service_id_is_rejected(token_for):
    with pytest.raises(HTTPError) as error:
        get("/services/invalid.service/status", token_for("alice"))
    assert error.value.code == 422


@pytest.mark.parametrize(("user", "ticket_id"), [("alice", "T100"), ("boris", "T200")])
def test_user_can_read_own_ticket(token_for, user, ticket_id):
    response = get(f"/tickets/{ticket_id}", token_for(user))
    assert (response["user_id"], response["ticket_id"]) == (user, ticket_id)


@pytest.mark.parametrize(("user", "ticket_id"), [("anton", "T100"), ("olga", "T100"), ("boris", "T100")])
def test_other_users_cannot_read_ticket_even_inside_tenant(token_for, user, ticket_id):
    with pytest.raises(HTTPError) as error:
        get(f"/tickets/{ticket_id}", token_for(user))
    assert error.value.code == 404
