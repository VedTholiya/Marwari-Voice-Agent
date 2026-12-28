"""
Mobile-first FastAPI recording studio + optional HTTPS share tunnel for the
100-clip Marwari Gold Eval dataset.

Usage:
  .venv/bin/python -m src.data.gold_recorder_app --share
  .venv/bin/python -m src.data.gold_recorder_app --local-only
"""

from __future__ import annotations

import argparse
import asyncio
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlencode

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from src.data.gold_recorder import (
    AudioDecodeError,
    AudioQualityError,
    GoldEvalStore,
    VALID_SLICES,
    clip_in_slice,
    pack_and_push_gold_dataset,
)

UI_HTML_PATH = Path(__file__).resolve().parent / "gold_recorder_ui.html"
DEFAULT_JSONL = Path(__file__).resolve().parents[2] / "marwari_gold_eval_kit" / "marwari_gold_100_prompts.jsonl"
DEFAULT_REPO = "Ved-iitm/marwari-farmer-voice-eval-100"
COOKIE_NAME = "recorder_key"


@dataclass(frozen=True)
class AuthSession:
    role: str  # "admin" | "guest"
    allowed_slice: str  # "all" | "batch2_a" | "batch2_b" | ...
    locked_speaker: Optional[str] = None


@dataclass
class AccessConfig:
    """
    Role-based key registry.

    Important reverse-proxy safety rule:
    When an HTTPS share tunnel (e.g., frpc/Gradio tunnel or SSH reverse tunnel) forwards
    external internet traffic to 127.0.0.1:<port>, the TCP peer IP looks like 127.0.0.1.
    Therefore `require_auth` MUST be True whenever a tunnel is active, and authentication
    never trusts source IP.
    """

    require_auth: bool = False
    admin_key: str = ""
    guest_sessions: Dict[str, AuthSession] = field(default_factory=dict)

    @classmethod
    def create_for_share(cls, admin_pin: Optional[str] = None) -> "AccessConfig":
        admin_key = admin_pin.strip() if admin_pin else secrets.token_urlsafe(9)
        spk2_b1_key = secrets.token_urlsafe(9)
        spk2_b2_key = secrets.token_urlsafe(9)
        spk3_b2_key = secrets.token_urlsafe(9)
        return cls(
            require_auth=True,
            admin_key=admin_key,
            guest_sessions={
                spk2_b1_key: AuthSession(
                    role="guest",
                    allowed_slice="batch1_b",
                    locked_speaker="spk_02",
                ),
                spk2_b2_key: AuthSession(
                    role="guest",
                    allowed_slice="batch2_a",
                    locked_speaker="spk_02",
                ),
                spk3_b2_key: AuthSession(
                    role="guest",
                    allowed_slice="batch2_b",
                    locked_speaker="spk_03",
                ),
            },
        )

    def resolve(self, key: Optional[str]) -> Optional[AuthSession]:
        if not self.require_auth:
            return AuthSession(role="admin", allowed_slice="all", locked_speaker=None)
        if not key:
            return None
        if self.admin_key and secrets.compare_digest(key, self.admin_key):
            return AuthSession(role="admin", allowed_slice="all", locked_speaker=None)
        for token, session in self.guest_sessions.items():
            if secrets.compare_digest(key, token):
                return session
        return None

    def build_share_links(self, base_url: str) -> Dict[str, str]:
        base = base_url.rstrip("/")
        if not self.require_auth:
            return {
                "Ved (Batch #1A · 15 clips · spk_01)": f"{base}/?slice=batch1_a&speaker=spk_01",
                "All Batch #1 (30 clips)": f"{base}/?slice=batch1&speaker=spk_01",
                "All 100 Clips": f"{base}/?slice=all&speaker=spk_01",
            }
        links: Dict[str, str] = {
            "Admin (Ved · Batch #1A · 15)": f"{base}/?{urlencode({'key': self.admin_key, 'slice': 'batch1_a', 'speaker': 'spk_01'})}",
        }
        for token, sess in self.guest_sessions.items():
            label = f"Guest ({sess.locked_speaker} · {sess.allowed_slice})"
            links[label] = f"{base}/?{urlencode({'key': token})}"
        return links


def create_app(
    jsonl_path: Path | str = DEFAULT_JSONL,
    repo: str = DEFAULT_REPO,
    access_config: Optional[AccessConfig] = None,
    public_url: Optional[str] = None,
) -> FastAPI:
    store = GoldEvalStore(jsonl_path)
    all_clips = store.list_clips("all")
    # Two-way fail-closed guard (Codex M17): non-Gold cannot bind to Gold repo, AND ANY Gold clip cannot bind to Dev-60 repo!
    if all_clips:
        all_gold_ids = all(str(c["id"]).startswith("gold_") for c in all_clips)
        any_gold_ids = any(str(c["id"]).startswith("gold_") for c in all_clips)
        if repo == DEFAULT_REPO and not all_gold_ids:
            raise ValueError(
                f"Refusing to bind non-Gold prompts ({Path(jsonl_path).name}) to sealed Gold HF repo {DEFAULT_REPO!r}. "
                "Pass a dedicated --repo (e.g. Ved-iitm/marwari-farmer-voice-dev-60)."
            )
        if any_gold_ids and "dev-60" in repo.lower():
            raise ValueError(
                f"Refusing to bind Gold-100 prompts ({Path(jsonl_path).name}) to Dev-60 HF repo {repo!r}."
            )

    access = access_config or AccessConfig(require_auth=False)
    ui_html = UI_HTML_PATH.read_text(encoding="utf-8")
    has_batch1_clips = any(c["slice"] in ("batch1_a", "batch1_b") for c in all_clips)

    app = FastAPI(title="Marwari Gold Eval Recording Studio", docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.access = access
    app.state.repo = repo
    app.state.public_url = public_url

    def _extract_key(request: Request) -> Optional[str]:
        return (
            request.headers.get("X-Recorder-Key")
            or request.query_params.get("key")
            or request.cookies.get(COOKIE_NAME)
        )

    def get_session(request: Request) -> AuthSession:
        sess = access.resolve(_extract_key(request))
        if sess is None:
            raise HTTPException(status_code=401, detail="Valid access key required.")
        return sess

    def require_admin(session: AuthSession = Depends(get_session)) -> AuthSession:
        if session.role != "admin":
            raise HTTPException(status_code=403, detail="Admin access required.")
        return session

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        resp = HTMLResponse(content=ui_html, headers={"Cache-Control": "no-store"})
        key_param = request.query_params.get("key")
        if key_param and access.resolve(key_param) is not None:
            is_https = request.url.scheme == "https" or (
                request.headers.get("x-forwarded-proto", "").lower() == "https"
            )
            resp.set_cookie(
                key=COOKIE_NAME,
                value=key_param,
                httponly=True,
                samesite="lax",
                secure=is_https,
                max_age=60 * 60 * 24 * 7,
            )
        return resp

    @app.get("/api/session")
    def session_info(session: AuthSession = Depends(get_session)) -> Dict[str, Any]:
        share_links: Dict[str, str] = {}
        if session.role == "admin" and app.state.public_url:
            share_links = access.build_share_links(app.state.public_url)
        return {
            "role": session.role,
            "allowed_slice": session.allowed_slice,
            "locked_speaker": session.locked_speaker,
            "default_slice": ("batch1_a" if has_batch1_clips else "all") if session.role == "admin" else session.allowed_slice,
            "default_speaker": "spk_01" if session.role == "admin" else session.locked_speaker,
            "repo": app.state.repo,
            "public_url": app.state.public_url if session.role == "admin" else None,
            "share_links": share_links,
        }

    @app.get("/api/clips")
    def list_clips(
        slice: str = Query(default="all"),
        session: AuthSession = Depends(get_session),
    ) -> Dict[str, Any]:
        requested = slice if session.role == "admin" else session.allowed_slice
        if requested not in VALID_SLICES:
            raise HTTPException(status_code=400, detail=f"Invalid slice '{requested}'.")
        clips = store.list_clips(requested)
        summary = store.get_summary()
        if session.role == "guest":
            # Keep guest summary scoped to their assigned slice
            summary = {
                "slice": requested,
                "total": len(clips),
                "recorded": sum(1 for c in clips if c["recorded"]),
                "remaining": sum(1 for c in clips if not c["recorded"]),
            }
        return {"clips": clips, "summary": summary}

    @app.post("/api/clips/{clip_id}")
    async def upload_clip(
        clip_id: str,
        audio: UploadFile = File(...),
        speaker_id: str = Form("spk_01"),
        source: str = Form("browser_mic"),
        session: AuthSession = Depends(get_session),
    ) -> Dict[str, Any]:
        raw_bytes = await audio.read()
        effective_speaker = session.locked_speaker or speaker_id
        allowed_slice = None if session.role == "admin" else session.allowed_slice

        try:
            clip = await asyncio.to_thread(
                store.save_clip_audio,
                clip_id=clip_id,
                raw_bytes=raw_bytes,
                filename=audio.filename or f"{clip_id}.wav",
                speaker_id=effective_speaker,
                source=source,
                allowed_slice=allowed_slice,
            )
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        except PermissionError as err:
            raise HTTPException(status_code=403, detail=str(err)) from err
        except AudioQualityError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        except (AudioDecodeError, ValueError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

        summary = store.get_summary()
        if session.role == "guest":
            slice_clips = store.list_clips(session.allowed_slice)
            summary = {
                "slice": session.allowed_slice,
                "total": len(slice_clips),
                "recorded": sum(1 for c in slice_clips if c["recorded"]),
                "remaining": sum(1 for c in slice_clips if not c["recorded"]),
            }
        return {"clip": clip, "summary": summary}

    @app.get("/api/clips/{clip_id}/audio")
    def get_clip_audio(clip_id: str, session: AuthSession = Depends(get_session)) -> FileResponse:
        try:
            clip = store.get_clip(clip_id)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

        if session.role == "guest" and not clip_in_slice(clip["id"], clip["slice"], session.allowed_slice):
            raise HTTPException(status_code=403, detail="Clip outside your assigned slice.")

        audio_path = store.get_audio_file_path(clip_id)
        if audio_path is None or not audio_path.exists():
            raise HTTPException(status_code=404, detail=f"No audio recorded yet for {clip_id}.")

        media_type = "audio/wav" if audio_path.suffix.lower() == ".wav" else "application/octet-stream"
        return FileResponse(
            path=str(audio_path),
            media_type=media_type,
            headers={"Cache-Control": "no-store"},
        )

    @app.delete("/api/clips/{clip_id}/audio")
    def delete_clip_audio(clip_id: str, session: AuthSession = Depends(get_session)) -> Dict[str, Any]:
        try:
            clip = store.get_clip(clip_id)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err

        if session.role == "guest" and not clip_in_slice(clip["id"], clip["slice"], session.allowed_slice):
            raise HTTPException(status_code=403, detail="Clip outside your assigned slice.")

        updated = store.delete_clip_audio(clip_id)
        summary = store.get_summary()
        if session.role == "guest":
            slice_clips = store.list_clips(session.allowed_slice)
            summary = {
                "slice": session.allowed_slice,
                "total": len(slice_clips),
                "recorded": sum(1 for c in slice_clips if c["recorded"]),
                "remaining": sum(1 for c in slice_clips if not c["recorded"]),
            }
        return {"clip": updated, "summary": summary}

    @app.post("/api/hf/dry-run")
    async def hf_dry_run(_: AuthSession = Depends(require_admin)) -> JSONResponse:
        summary = await asyncio.to_thread(
            pack_and_push_gold_dataset,
            jsonl_path=store.jsonl_path,
            repo=app.state.repo,
            public=False,
            dry_run=True,
        )
        return JSONResponse(summary)

    @app.post("/api/hf/push")
    async def hf_push(_: AuthSession = Depends(require_admin)) -> JSONResponse:
        try:
            summary = await asyncio.to_thread(
                pack_and_push_gold_dataset,
                jsonl_path=store.jsonl_path,
                repo=app.state.repo,
                public=False,
                dry_run=False,
            )
        except (ValueError, RuntimeError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return JSONResponse(summary)

    return app


def _wait_for_port(host: str, port: int, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.25)
            if sock.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.1)
    return False


def _start_https_tunnel(local_host: str, local_port: int) -> str:
    """Start a public HTTPS tunnel via Gradio's bundled frpc client."""
    import gradio.networking as gn

    # Keep Gradio's downloaded root CA inside user cache instead of cluttering the git repo
    cache_cert = Path.home() / ".cache" / "huggingface" / "gradio" / "certificate.pem"
    cache_cert.parent.mkdir(parents=True, exist_ok=True)
    gn.CERTIFICATE_PATH = str(cache_cert)

    share_token = secrets.token_urlsafe(24)
    return gn.setup_tunnel(
        local_host=local_host,
        local_port=local_port,
        share_token=share_token,
        share_server_address=None,
        share_server_tls_certificate=None,
    )


def _print_banner(local_url: str, public_url: Optional[str], access: AccessConfig) -> None:
    print("\n" + "=" * 72)
    print("  Marwari Gold Eval Recording Studio")
    print("=" * 72)
    if access.require_auth:
        local_links = access.build_share_links(local_url)
        print(f"  Laptop (Admin)  : {local_links['Admin (Ved · Batch #1A · 15)']}")
    else:
        print(f"  Laptop (Local)  : {local_url}/?slice=batch1_a&speaker=spk_01")

    if public_url:
        print("\n  Shareable HTTPS Links (works on Android Chrome & iOS Safari):")
        for label, link in access.build_share_links(public_url).items():
            print(f"    - {label:30s}: {link}")
        print("\n  Notes:")
        print("    * Guest links lock speaker_id and slice (cannot access HF Push or other slices).")
        print("    * Keep this terminal running while remote speakers record.")
    else:
        print("\n  Running in local-only mode (no public HTTPS tunnel).")
        print("  For phone or remote family recording, relaunch with `--share`.")
    print("=" * 72 + "\n", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the mobile-first Marwari Gold Eval audio recording studio."
    )
    parser.add_argument("--jsonl", default=str(DEFAULT_JSONL), help="Path to prompts JSONL.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="HF dataset repo for one-click sync.")
    parser.add_argument("--host", default="127.0.0.1", help="Local bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Local port (default: 8765).")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Open a public HTTPS tunnel (for phone mic + remote speakers) with key-protected links.",
    )
    parser.add_argument(
        "--pin",
        default=None,
        help="Optional custom admin key/PIN (auto-generated random key when --share is used).",
    )
    args = parser.parse_args()

    if args.share or args.pin:
        access = AccessConfig.create_for_share(admin_pin=args.pin)
    else:
        access = AccessConfig(require_auth=False)

    app = create_app(jsonl_path=args.jsonl, repo=args.repo, access_config=access)

    import uvicorn

    local_url = f"http://{args.host}:{args.port}"

    def _launch_tunnel_once_ready() -> None:
        if not _wait_for_port(args.host, args.port, timeout_sec=15.0):
            print("Warning: server did not open local port in time; skipping tunnel.", flush=True)
            return
        if args.share:
            try:
                pub_url = _start_https_tunnel(args.host, args.port)
                app.state.public_url = pub_url
                _print_banner(local_url, pub_url, access)
            except Exception as err:
                print(f"\nWarning: Could not start Gradio HTTPS tunnel: {err}", flush=True)
                print(
                    f"Fallback HTTPS tunnel command (in another terminal):\n"
                    f"  ssh -R 80:localhost:{args.port} nokey@localhost.run\n",
                    flush=True,
                )
                _print_banner(local_url, None, access)
        else:
            _print_banner(local_url, None, access)

    threading.Thread(target=_launch_tunnel_once_ready, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
