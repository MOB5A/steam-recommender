"""Tests for the optional Steam OpenID sign-in and local rating storage."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.parse
import urllib.request

import pytest

from desktop import steam_auth

STEAMID = "76561198000000000"
CLAIMED_ID = f"https://steamcommunity.com/openid/id/{STEAMID}"


class _FakeResponse:
    def __init__(self, body: str) -> None:
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc) -> None:
        return None


def _assertion_params(state: str = "") -> dict[str, str]:
    params = {
        "openid.ns": steam_auth.STEAM_OPENID_NS,
        "openid.mode": "id_res",
        "openid.claimed_id": CLAIMED_ID,
        "openid.identity": CLAIMED_ID,
        "openid.return_to": "http://127.0.0.1:1234/callback",
        "openid.response_nonce": "2026-01-01T00:00:00Zabc",
        "openid.assoc_handle": "1234567890",
        "openid.signed": "signed,op_endpoint,claimed_id,identity,return_to,response_nonce,assoc_handle",
        "openid.sig": "abc",
    }
    if state:
        params["state"] = state
    return params


def test_build_login_url_contains_openid_params() -> None:
    url = steam_auth.build_login_url("http://127.0.0.1:5000/callback", "http://127.0.0.1:5000")
    parsed = urllib.parse.urlparse(url)
    query = urllib.parse.parse_qs(parsed.query)
    assert parsed.netloc == "steamcommunity.com"
    assert parsed.path == "/openid/login"
    assert query["openid.mode"] == ["checkid_setup"]
    assert query["openid.ns"] == [steam_auth.STEAM_OPENID_NS]
    assert query["openid.return_to"] == ["http://127.0.0.1:5000/callback"]
    assert query["openid.realm"] == ["http://127.0.0.1:5000"]
    assert query["openid.claimed_id"] == ["http://specs.openid.net/auth/2.0/identifier_select"]
    assert "state" not in query


def test_build_login_url_embeds_state_in_return_to() -> None:
    url = steam_auth.build_login_url("http://127.0.0.1:5000/callback", "http://127.0.0.1:5000", "token-123")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert "state" not in query
    return_to = urllib.parse.urlparse(query["openid.return_to"][0])
    assert return_to.path == "/callback"
    assert urllib.parse.parse_qs(return_to.query)["state"] == ["token-123"]
    assert query["openid.realm"] == ["http://127.0.0.1:5000"]


def test_build_login_url_appends_state_to_return_to_with_query() -> None:
    url = steam_auth.build_login_url("http://127.0.0.1:5000/callback?x=1", "http://127.0.0.1:5000", "token-123")
    query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    return_to = urllib.parse.urlparse(query["openid.return_to"][0])
    assert urllib.parse.parse_qs(return_to.query) == {"x": ["1"], "state": ["token-123"]}


@pytest.mark.parametrize(
    ("claimed_id", "expected"),
    [
        (CLAIMED_ID, STEAMID),
        (CLAIMED_ID + "/", STEAMID),
        ("https://steamcommunity.com/openid/id/12345", None),
        ("https://example.com/openid/id/76561198000000000", None),
        ("", None),
    ],
)
def test_parse_steamid64(claimed_id: str, expected) -> None:
    assert steam_auth.parse_steamid64(claimed_id) == expected


def test_verify_openid_assertion_success(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        captured["data"] = request.data.decode("utf-8")
        return _FakeResponse("ns:http://specs.openid.net/auth/2.0\nis_valid:true\n")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert steam_auth.verify_openid_assertion(_assertion_params()) == STEAMID
    assert captured["url"] == steam_auth.STEAM_OPENID_ENDPOINT
    assert "openid.mode=check_authentication" in captured["data"]


def test_verify_openid_assertion_rejects_invalid(monkeypatch) -> None:
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=0: _FakeResponse("is_valid:false\n"))
    assert steam_auth.verify_openid_assertion(_assertion_params()) is None

    params = _assertion_params()
    params["openid.mode"] = "cancel"
    assert steam_auth.verify_openid_assertion(params) is None

    params = _assertion_params()
    params["openid.claimed_id"] = "https://example.com/openid/id/76561198000000000"
    assert steam_auth.verify_openid_assertion(params) is None


def test_verify_openid_assertion_network_error(monkeypatch) -> None:
    def boom(request, timeout=0):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    assert steam_auth.verify_openid_assertion(_assertion_params()) is None


def _http_get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read().decode("utf-8")


def test_callback_server_accepts_valid_state(monkeypatch) -> None:
    monkeypatch.setattr(steam_auth, "verify_openid_assertion", lambda params: STEAMID if params.get("openid.mode") == "id_res" else None)
    results: list[tuple] = []
    done = threading.Event()

    def on_result(steamid64, error):
        results.append((steamid64, error))
        done.set()

    server = steam_auth.SteamLoginServer(on_result)
    return_to = server.start()
    assert server.state
    query = urllib.parse.urlencode(_assertion_params(state=server.state))
    body = _http_get(f"{return_to}?{query}")
    assert done.wait(5)
    assert "Signed in to Steam" in body
    assert results == [(STEAMID, "")]


def test_callback_server_rejects_wrong_state(monkeypatch) -> None:
    called = {"count": 0}

    def verify(params):
        called["count"] += 1
        return STEAMID

    monkeypatch.setattr(steam_auth, "verify_openid_assertion", verify)
    results: list[tuple] = []
    done = threading.Event()

    def on_result(steamid64, error):
        results.append((steamid64, error))
        done.set()

    server = steam_auth.SteamLoginServer(on_result)
    return_to = server.start()
    query = urllib.parse.urlencode(_assertion_params(state="wrong-state"))
    body = _http_get(f"{return_to}?{query}")
    assert done.wait(5)
    assert called["count"] == 0
    assert "sign-in failed" in body
    assert results[0][0] is None and results[0][1]


def test_callback_server_404_for_unknown_path() -> None:
    server = steam_auth.SteamLoginServer(lambda steamid64, error: None)
    return_to = server.start()
    base = return_to.rsplit("/callback", 1)[0]
    try:
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            _http_get(f"{base}/other")
        assert excinfo.value.code == 404
    finally:
        server.stop()


def test_ratings_roundtrip_and_no_secrets(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)

    path = steam_auth.save_ratings(STEAMID, {413150: 9.0, 1551360: 10.0, 730: 2.5})
    assert path == tmp_path / "SteamRecommender" / "ratings" / f"{STEAMID}.json"
    assert steam_auth.load_saved_ratings(STEAMID) == {413150: 9.0, 1551360: 10.0, 730: 2.5}

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["steamid64"] == STEAMID
    assert set(payload) == {"steamid64", "updated_at", "ratings"}

    session = steam_auth.SteamSession(steamid64=STEAMID, api_key="SECRET-API-KEY-VALUE")
    steam_auth.save_ratings(STEAMID, {413150: 9.0})
    for file in tmp_path.rglob("*"):
        if file.is_file():
            assert "SECRET-API-KEY-VALUE" not in file.read_text(encoding="utf-8", errors="ignore")
    session.clear_secrets()
    assert session.api_key == ""


def test_load_saved_ratings_handles_missing_and_corrupt(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert steam_auth.load_saved_ratings(STEAMID) == {}
    path = steam_auth.ratings_file_for(STEAMID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")
    assert steam_auth.load_saved_ratings(STEAMID) == {}


def test_fetch_owned_games_with_api_key(monkeypatch) -> None:
    captured = {}

    def fake_urlopen(request, timeout=0):
        captured["url"] = request.full_url
        body = json.dumps({"response": {"games": [{"appid": 730}, {"appid": 413150}, {"appid": 730}]}})
        return _FakeResponse(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert steam_auth.fetch_owned_games(STEAMID, api_key="KEY123") == [730, 413150]
    assert "key=KEY123" in captured["url"]
    assert "steamid=76561198000000000" in captured["url"]


def test_fetch_owned_games_public_xml(monkeypatch) -> None:
    xml = "<gamesList><games><game><appID>10</appID></game><game><appID>20</appID></game></games></gamesList>"
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=0: _FakeResponse(xml))
    assert steam_auth.fetch_owned_games(STEAMID) == [10, 20]


def test_fetch_profile_parses_xml(monkeypatch) -> None:
    xml = (
        "<profile><steamID><![CDATA[TestPlayer]]></steamID>"
        "<avatarFull><![CDATA[https://example.com/avatar.jpg]]></avatarFull></profile>"
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=0: _FakeResponse(xml))
    profile = steam_auth.fetch_profile(STEAMID)
    assert profile == {"persona_name": "TestPlayer", "avatar_url": "https://example.com/avatar.jpg"}


def test_fetch_profile_falls_back_on_error(monkeypatch) -> None:
    def boom(request, timeout=0):
        raise OSError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    profile = steam_auth.fetch_profile(STEAMID)
    assert profile["persona_name"].startswith("Steam user")
    assert profile["avatar_url"] == ""
