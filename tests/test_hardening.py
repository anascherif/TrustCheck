"""Security headers, slim installs, server defaults and background warm-up."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def ui_client(make_client, fakes, monkeypatch, tmp_path):
    import app as app_module

    out = tmp_path / "frontend" / "out"
    (out / "_next" / "static" / "chunks").mkdir(parents=True)
    (out / "index.html").write_text(
        '<html><head><meta http-equiv="Content-Security-Policy" content="default-src \'self\'"></head></html>'
    )
    (out / "_next" / "static" / "chunks" / "app-0123abcd.js").write_text("console.log(1)")
    (out / "icon.svg").write_text("<svg/>")
    monkeypatch.setattr(app_module, "find_ui_dir", lambda base_dir=None: str(out))
    return make_client()


BASELINE = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
}


@pytest.mark.parametrize(
    "path", ["/health", "/ui/", "/ui/icon.svg", "/ui/_next/static/chunks/app-0123abcd.js"]
)
def test_baseline_headers_everywhere(ui_client, path):
    r = ui_client.get(path)
    assert r.status_code == 200
    for name, value in BASELINE.items():
        assert r.headers[name] == value, name


def test_error_responses_carry_headers(ui_client):
    r = ui_client.get("/nope")
    assert r.status_code == 404
    for name, value in BASELINE.items():
        assert r.headers[name] == value


def test_html_gets_frame_ancestors_csp_only(ui_client):
    r = ui_client.get("/ui/")
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["content-security-policy"] == "frame-ancestors 'none'"
    assert "Content-Security-Policy" in r.text  # the page's own meta CSP is untouched
    assert r.headers["cache-control"] == "no-cache"
    assert "content-security-policy" not in ui_client.get("/health").headers


def test_hashed_static_assets_are_immutable(ui_client):
    r = ui_client.get("/ui/_next/static/chunks/app-0123abcd.js")
    assert r.headers["cache-control"] == "public, max-age=31536000, immutable"
    missing = ui_client.get("/ui/_next/static/chunks/gone-ffff.js")
    assert missing.status_code == 404 and "immutable" not in missing.headers["cache-control"]
    assert ui_client.get("/health").headers["cache-control"] == "no-store"


def test_root_redirects_to_ui_when_built(ui_client):
    r = ui_client.get("/", follow_redirects=False)
    assert r.headers["location"] == "/ui/"


def test_app_imports_without_heavy_ml_packages():
    """A slim install (requirements-core.txt) must still import and build the app."""
    code = (
        "import sys\n"
        "for m in ('torch', 'torchvision', 'diffusers', 'librosa', 'scipy', 'transformers'):\n"
        "    sys.modules[m] = None\n"
        "import app\n"
        "import voice_analyzer\n"
        "assert sorted(voice_analyzer.missing_dependencies()) == ['librosa', 'scipy']\n"
        "assert app.app.title == 'TrustCheck API'\n"
        "print('slim-ok')\n"
    )
    env = {**os.environ, "PRELOAD_MODELS": "false", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("GROQ_API_KEY", "DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "HF_API_KEY", "SUPABASE_URL"):
        env[key] = ""
    out = subprocess.run(  # noqa: S603 - fixed interpreter and a constant script
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert "slim-ok" in out.stdout


def test_main_defaults_to_localhost_without_reload(monkeypatch):
    import uvicorn

    import app as app_module

    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda target, **kw: seen.update(target=target, **kw))
    for key in ("HOST", "PORT", "RELOAD"):
        monkeypatch.delenv(key, raising=False)
    app_module._main()
    assert seen == {"target": "app:app", "host": "127.0.0.1", "port": 8000, "reload": False}

    monkeypatch.setenv("HOST", "0.0.0.0")  # noqa: S104 - the test checks the override
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("RELOAD", "1")
    app_module._main()
    assert seen["host"] == "0.0.0.0" and seen["port"] == 9001 and seen["reload"] is True  # noqa: S104


def test_preload_warms_the_vae_in_background(make_client, fakes, monkeypatch):
    import threading

    import app as app_module
    import latent_manifold_detector as lmd

    started = threading.Event()
    release = threading.Event()

    def slow_load():
        started.set()
        release.wait(5)
        raise OSError("weights unreachable")

    monkeypatch.setattr(lmd, "_load_vae", slow_load)
    monkeypatch.setattr(app_module, "PRELOAD_MODULES", ("latent_manifold_detector",))
    client = make_client(preload_models=True)  # startup must not wait for the loader
    assert client.get("/health").status_code == 200
    assert started.wait(5)
    release.set()
    tasks = client.app.state.preload_tasks
    assert len(tasks) == 1


def test_vae_preload_never_raises(monkeypatch):
    import latent_manifold_detector as lmd

    def boom():
        raise RuntimeError("no torch")

    monkeypatch.setattr(lmd, "_load_vae", boom)
    assert lmd.preload_models() is False


def test_vae_revision_pin(monkeypatch):
    diffusers = pytest.importorskip("diffusers")
    pytest.importorskip("torch")

    import latent_manifold_detector as lmd

    seen = {}

    class Fake:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen.update(kwargs, model_id=model_id)
            raise OSError("offline")

    monkeypatch.setattr(diffusers, "AutoencoderKL", Fake)
    monkeypatch.delenv("TRUSTCHECK_DISABLE_VAE", raising=False)
    monkeypatch.setenv("TRUSTCHECK_VAE_REVISION", "0123456789abcdef")
    lmd.set_vae_model(None)
    assert lmd._load_vae() is None
    assert seen["revision"] == "0123456789abcdef"

    seen.clear()
    monkeypatch.delenv("TRUSTCHECK_VAE_REVISION")
    lmd.set_vae_model(None)
    lmd._load_vae()
    assert "revision" not in seen
    lmd.set_vae_model(None)
