import pytest
from src.routing import Router

@pytest.fixture
def router():
    return Router(
        config={
            "whitelist": ["+491111", "+492222"],
            "blacklist": ["+493333", "+491111"],
            "whitelist_overrides_blacklist": True,
            "send_to_self": True,
        },
        own_number="+499999",
    )

def test_whitelisted_sender(router):
    assert router.resolve_destination("+491111") == "+491111"

def test_blacklisted_sender(router):
    assert router.resolve_destination("+493333") == "+499999"

def test_whitelist_override_blacklist(router):
    # +491111 is both — whitelist wins
    assert router.resolve_destination("+491111") == "+491111"

def test_not_in_whitelist(router):
    assert router.resolve_destination("+494444") == "+499999"

def test_neither_list(router):
    # No lists configured
    r = Router(config={"whitelist": [], "blacklist": []}, own_number="+499999")
    assert r.resolve_destination("+494444") == "+494444"
