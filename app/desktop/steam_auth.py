"""Optional Steam sign-in for the Steam Recommender desktop application.

Security model
--------------
* Sign-in uses **Steam OpenID 2.0** ("Sign in through Steam"): the user
  authenticates on the official Steam website in their system browser. The
  application never sees or stores the Steam password.
* The OpenID assertion is verified server-to-server with
  ``steamcommunity.com/openid/login`` (``check_authentication``) and only the
  resulting SteamID64 is kept, in memory.
* An optional Steam Web API key (needed to import the owned-games library) is
  kept in memory for the current session only. It is never written to disk,
  never logged and never included in error messages.
* When signed in, the user's 1-10 game ratings are saved locally in
  ``%LOCALAPPDATA%/SteamRecommender/ratings/<steamid64>.json`` so they can be
  restored on the next sign-in. Without sign-in ratings live in memory only.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Callable, Optional

STEAM_OPENID_ENDPOINT = "https://steamcommunity.com/openid/login"
STEAM_OPENID_NS = "http://specs.openid.net/auth/2.0"
STEAM_CLAIMED_ID_PREFIX = "https://steamcommunity.com/openid/id/"
STEAM_OWNED_GAMES_URL = "https://api.steampowered.com/IPlayerService/GetOwnedGames/v1/"
STEAM_PROFILE_XML_URL = "https://steamcommunity.com/profiles/{steamid64}?xml=1"
STEAM_GAMES_XML_URL = "https://steamcommunity.com/profiles/{steamid64}/games?tab=all&xml=1"
USER_AGENT = "SteamRecommender/1.0"


def build_login_url(return_to: str, realm: str, state: str = "") -> str:
    # Steam preserves query parameters of openid.return_to across the sign-in
    # redirect, but drops any non-openid parameter placed directly on
    # /openid/login (such as a top-level "state"). The anti-forgery token must
    # therefore ride inside return_to, or it never reaches the callback.
    if state:
        separator = "&" if urllib.parse.urlsplit(return_to).query else "?"
        return_to = f"{return_to}{separator}{urllib.parse.urlencode({'state': state})}"
    params = {
        "openid.ns": STEAM_OPENID_NS,
        "openid.mode": "checkid_setup",
        "openid.return_to": return_to,
        "openid.realm": realm,
        "openid.identity": "http://specs.openid.net/auth/2.0/identifier_select",
        "openid.claimed_id": "http://specs.openid.net/auth/2.0/identifier_select",
    }
    return f"{STEAM_OPENID_ENDPOINT}?{urllib.parse.urlencode(params)}"


def parse_steamid64(claimed_id: str) -> Optional[str]:
    if not claimed_id or not claimed_id.startswith(STEAM_CLAIMED_ID_PREFIX):
        return None
    candidate = claimed_id[len(STEAM_CLAIMED_ID_PREFIX):].strip("/")
    return candidate if candidate.isdigit() and len(candidate) == 17 else None


def verify_openid_assertion(params: dict[str, str], timeout: float = 15.0) -> Optional[str]:
    """Verify a Steam OpenID assertion and return the SteamID64 or None."""
    if params.get("openid.mode") != "id_res":
        return None
    claimed_id = params.get("openid.claimed_id", "")
    steamid64 = parse_steamid64(claimed_id)
    if steamid64 is None:
        return None
    payload = {key: value for key, value in params.items() if key.startswith("openid.")}
    payload["openid.mode"] = "check_authentication"
    data = urllib.parse.urlencode(payload).encode("utf-8")
    request = urllib.request.Request(
        STEAM_OPENID_ENDPOINT,
        data=data,
        headers={"User-Agent": USER_AGENT, "Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "ignore")
    except Exception:
        return None
    if "is_valid:true" not in body:
        return None
    return steamid64


def fetch_profile(steamid64: str, timeout: float = 10.0) -> dict[str, str]:
    """Best-effort public profile lookup (nickname + avatar) without an API key."""
    result = {"persona_name": f"Steam user {steamid64[-6:]}", "avatar_url": ""}
    try:
        request = urllib.request.Request(
            STEAM_PROFILE_XML_URL.format(steamid64=steamid64),
            headers={"User-Agent": USER_AGENT},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            xml = response.read().decode("utf-8", "ignore")
    except Exception:
        return result
    name_match = re.search(r"<steamID><!\[CDATA\[(.*?)\]\]></steamID>", xml)
    if name_match:
        result["persona_name"] = name_match.group(1).strip()
    avatar_match = re.search(r"<avatarFull><!\[CDATA\[(.*?)\]\]></avatarFull>", xml)
    if avatar_match:
        result["avatar_url"] = avatar_match.group(1).strip()
    return result


def fetch_owned_games(steamid64: str, api_key: Optional[str] = None, timeout: float = 20.0) -> list[int]:
    """Return owned Steam AppIDs.

    Uses the Steam Web API ``IPlayerService/GetOwnedGames`` when an API key is
    supplied (session-only, never stored). Without a key it falls back to the
    public profile games list, which works only for public profiles.
    """
    if api_key:
        query = urllib.parse.urlencode(
            {
                "key": api_key,
                "steamid": steamid64,
                "include_appinfo": 0,
                "include_played_free_games": 1,
                "format": "json",
            }
        )
        request = urllib.request.Request(f"{STEAM_OWNED_GAMES_URL}?{query}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "ignore"))
        games = payload.get("response", {}).get("games", []) or []
        return sorted({int(game["appid"]) for game in games if "appid" in game})

    request = urllib.request.Request(
        STEAM_GAMES_XML_URL.format(steamid64=steamid64), headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        xml = response.read().decode("utf-8", "ignore")
    return sorted({int(match) for match in re.findall(r"<appID>(\d+)</appID>", xml)})


def ratings_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME")
    if base:
        root = Path(base) / "SteamRecommender"
    else:
        root = Path.home() / ".local" / "share" / "SteamRecommender"
    return root / "ratings"


def ratings_file_for(steamid64: str) -> Path:
    return ratings_dir() / f"{steamid64}.json"


def load_saved_ratings(steamid64: str) -> dict[int, float]:
    path = ratings_file_for(steamid64)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    ratings: dict[int, float] = {}
    for key, value in (payload.get("ratings") or {}).items():
        try:
            ratings[int(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return ratings


def save_ratings(steamid64: str, ratings: dict[int, float]) -> Path:
    directory = ratings_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = ratings_file_for(steamid64)
    payload = {
        "steamid64": steamid64,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "ratings": {str(int(appid)): float(rating) for appid, rating in sorted(ratings.items())},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@dataclass
class SteamSession:
    steamid64: str
    persona_name: str = ""
    avatar_url: str = ""
    owned_appids: list[int] = field(default_factory=list)
    api_key: str = ""  # session-only, never persisted

    def clear_secrets(self) -> None:
        self.api_key = ""


class SteamLoginServer:
    """One-shot local HTTP server that receives the Steam OpenID callback."""

    def __init__(self, on_result: Callable[[Optional[str], str], None]) -> None:
        self._on_result = on_result
        self._server: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._done = threading.Event()
        self.port = 0
        self.state = ""

    def start(self) -> str:
        outer = self
        self.state = secrets.token_urlsafe(16)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != "/callback":
                    self.send_response(404)
                    self.end_headers()
                    return
                params = {key: values[-1] for key, values in urllib.parse.parse_qs(parsed.query).items()}
                steamid64 = None
                if params.get("state") == outer.state:
                    steamid64 = verify_openid_assertion(params)
                body = (
                    "<html><body style='font-family:Segoe UI,sans-serif;background:#0e141b;color:#e8eef5;"
                    "display:flex;align-items:center;justify-content:center;height:100vh;margin:0'>"
                    "<div style='text-align:center'>"
                    + (
                        "<h2>Signed in to Steam</h2><p>You can close this tab and return to Steam Recommender.</p>"
                        if steamid64
                        else "<h2>Steam sign-in failed</h2><p>Return to Steam Recommender and try again.</p>"
                    )
                    + "</div></body></html>"
                )
                encoded = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                outer._finish(steamid64)

            def do_POST(self) -> None:  # noqa: N802
                self.send_response(405)
                self.end_headers()

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}/callback"

    def _finish(self, steamid64: Optional[str]) -> None:
        if self._done.is_set():
            return
        self._done.set()
        self._on_result(steamid64, "" if steamid64 else "Steam did not confirm the sign-in.")
        threading.Thread(target=self.stop, daemon=True).start()

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
