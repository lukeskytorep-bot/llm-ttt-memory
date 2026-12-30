#!/usr/bin/env python3
"""
CPU-only regression suite for rv_ttt_gateway.py (target runtime under 3 seconds, no GPU or 31B weights required).

Test coverage
1. Isolation between head10 and itHead (learn_queue, switch_model_variant, and background thread races).
2. Memory modes (AUTO / RV / BASELINE) and independent filtering by the Distiller in AUTO (sync and SSE streaming).
3. TTT-2 contract (X-RV-Run-State: busy, Bearer authentication for POST /v1/rv/idle, and run_busy_timeout_sec).
4. HTTP 503 SLEEPING (Retry-After: 30, no 'detail' key) and GET /v1/ttt/status.
5. Startup precedence (RV_MODEL_VARIANT, active_variant.txt, then itHead by default) and RV_MODEL_ID validation.
"""

import json
import os
import queue
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["RV_SKIP_DEP_CHECK"] = "1"

import pytest
from fastapi.testclient import TestClient

import rv_ttt_gateway as gw


# =====================================================================
# CPU-ONLY MOCKS FOR THE MODEL, TOKENIZER, AND TENSORS
# =====================================================================
class FakeTensor:
    """Lightweight 1D/2D tensor mock implemented in pure Python (0 MB VRAM)."""

    def __init__(self, data: Any):
        self.data = data

    @property
    def shape(self):
        if isinstance(self.data, list) and self.data and isinstance(self.data[0], list):
            return (len(self.data), len(self.data[0]))
        if isinstance(self.data, list):
            return (len(self.data),)
        return ()

    @property
    def device(self) -> str:
        return "cpu"

    def to(self, _dev: Any) -> "FakeTensor":
        return self

    def detach(self) -> "FakeTensor":
        return self

    def cpu(self) -> "FakeTensor":
        return self

    def clone(self) -> "FakeTensor":
        if isinstance(self.data, list):
            return FakeTensor([list(x) if isinstance(x, list) else x for x in self.data])
        return FakeTensor(self.data)

    def numel(self) -> int:
        if isinstance(self.data, list) and self.data and isinstance(self.data[0], list):
            return sum(len(r) for r in self.data)
        if isinstance(self.data, list):
            return len(self.data)
        return 1

    def __getitem__(self, idx: Any) -> "FakeTensor":
        res = self.data[idx]
        return res if isinstance(res, FakeTensor) else FakeTensor(res)


class FakeTokenizer:
    eos_token = "<eos>"
    pad_token = "<eos>"
    eos_token_id = 2

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def __call__(self, text: str, return_tensors: Optional[str] = None, add_special_tokens: bool = True) -> Dict[str, Any]:
        n = max(1, len(str(text).split()))
        ids = list(range(10, 10 + n))
        if return_tensors == "pt":
            return {"input_ids": FakeTensor([ids])}
        return {"input_ids": ids}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        raw = ids.data if isinstance(ids, FakeTensor) else ids
        if raw == [901, 902, 903]:
            return "Understood. I'll remember this important test information."
        return f"decoded_{len(raw)}"


class FakeStreamer:
    """Mock TextIteratorStreamer for testing generate_chat_stream without a real streamer."""

    def __init__(self, tokenizer: Any, skip_prompt: bool = True, skip_special_tokens: bool = True, timeout: float = 5.0):
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._timeout = min(timeout, 0.05)

    def put_text(self, piece: str) -> None:
        self._q.put(piece)

    def end(self) -> None:
        self._q.put(None)

    def __iter__(self):
        return self

    def __next__(self) -> str:
        item = self._q.get(timeout=self._timeout)
        if item is None:
            raise StopIteration
        return item


class FakeModel:
    def __init__(self, variant_tag: str):
        self.variant_tag = variant_tag
        self.adapter_weights: Dict[str, Any] = {"lora_marker": f"init_{variant_tag}"}

    def eval(self):
        return self

    def train(self):
        return self

    def set_adapter(self, _name: str):
        return None

    def disable_adapter(self):
        return nullcontext()

    def named_parameters(self):
        return []

    def parameters(self):
        return []

    def modules(self):
        return []

    def generate(self, input_ids: FakeTensor, **kwargs: Any) -> FakeTensor:
        in_row = list(input_ids.data[0])
        logits_proc = kwargs.get("logits_processor") or []
        for proc in logits_proc:
            if hasattr(proc, "temps_log"):
                proc.temps_log.extend([0.85, 0.85, 0.85])
        streamer = kwargs.get("streamer")
        if streamer is not None and hasattr(streamer, "put_text"):
            streamer.put_text("Understood. ")
            streamer.put_text("This is a streamed response.")
            streamer.end()
        return FakeTensor([in_row + [901, 902, 903]])


@pytest.fixture
def isolated_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up an isolated STATE_DIR under tmp_path and a lightweight CPU-only RVTTTEngine mock."""
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(gw, "BASE_DIR", tmp_path)
    monkeypatch.setattr(gw, "GATEWAY_DIR", tmp_path / "rv_ttt_gateway")
    monkeypatch.setattr(gw, "STATE_DIR", state_dir)
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "")
    monkeypatch.setattr(gw, "TextIteratorStreamer", FakeStreamer)

    def _fake_get_sd(model: FakeModel, adapter_name: str = "ttt_hybrid") -> Dict[str, FakeTensor]:
        return {k: FakeTensor([v]) for k, v in model.adapter_weights.items()}

    def _fake_set_sd(model: FakeModel, sd: Dict[str, Any], adapter_name: str = "ttt_hybrid") -> None:
        cleaned = {}
        for k, v in sd.items():
            cleaned[k] = v.data[0] if isinstance(v, FakeTensor) and isinstance(v.data, list) and v.data else v
        model.adapter_weights = dict(cleaned)

    monkeypatch.setattr(gw, "get_peft_model_state_dict", _fake_get_sd)
    monkeypatch.setattr(gw, "set_peft_model_state_dict", _fake_set_sd)
    monkeypatch.setattr(
        gw.torch,
        "save",
        lambda obj, fp: Path(fp).write_text(
            json.dumps(
                {k: (v.data if isinstance(v, FakeTensor) else v) for k, v in obj.items()},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        ),
    )
    monkeypatch.setattr(
        gw.torch,
        "load",
        lambda fp, **kw: json.loads(Path(fp).read_text(encoding="utf-8")),
    )

    def _fake_load_model_and_adapter(self: gw.RVTTTEngine):
        self.tokenizer = FakeTokenizer()
        self.model = FakeModel(self.state.model_variant)
        self._zero_state = {"lora_marker": FakeTensor([f"zero_{self.state.model_variant}"])}
        self._base_scalings = []

    def _fake_cache_control_baseline(self: gw.RVTTTEngine):
        self.control_inputs = []
        self.control_base_logprobs = []

    def _fake_measure_kl_stats_unlocked(self: gw.RVTTTEngine):
        self.state.last_kl = 0.05
        self.state.last_p99_kl = 0.12
        return 0.05, 0.12, 0.20

    def _fake_distill_exchange_unlocked(self: gw.RVTTTEngine, user_txt: str, asst_txt: str):
        if "JUNK_TRIGGER" in user_txt:
            return []
        return [
            {
                "q": f"Test question about {user_txt[:60]}",
                "a": f"Long-term knowledge extracted from the response: {user_txt[:60]} -> {asst_txt[:60]}",
                "source_text": f"USER: {user_txt}\nASSISTANT: {asst_txt}",
                "weight": 1.0,
                "repeats": 1,
                "importance": "IMPORTANT",
                "kind": "FACT",
            }
        ]

    def _fake_burn_cd_unlocked(
        self: gw.RVTTTEngine,
        items: List[Dict[str, Any]],
        max_steps: int,
        lr: float,
        reset_before: bool,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        self.model.adapter_weights["burned_ids"] = [it["id"] for it in items]
        self.model.adapter_weights["burned_queries"] = [it["q"] for it in items]
        self.model.adapter_weights["burned_under_variant"] = self.state.model_variant
        self.save_state_unlocked()
        return {
            "burned": len(items),
            "steps": max_steps,
            "loss": "1.10->0.25",
            "kl": 0.05,
            "p99_kl": 0.12,
            "max_kl": 0.20,
            "retried": False,
            "rolled_back": False,
            "sec": 0.01,
        }

    monkeypatch.setattr(gw.RVTTTEngine, "_load_model_and_adapter", _fake_load_model_and_adapter)
    monkeypatch.setattr(gw.RVTTTEngine, "_cache_control_baseline", _fake_cache_control_baseline)
    monkeypatch.setattr(gw.RVTTTEngine, "measure_kl_stats_unlocked", _fake_measure_kl_stats_unlocked)
    monkeypatch.setattr(gw.RVTTTEngine, "_distill_exchange_unlocked", _fake_distill_exchange_unlocked)
    monkeypatch.setattr(gw.RVTTTEngine, "_burn_cd_unlocked", _fake_burn_cd_unlocked)

    st = gw.GatewayState()
    st.last_request_ts = time.time() - 30.0
    eng = gw.RVTTTEngine(st)
    eng.last_reply_ts = time.time() - 30.0

    monkeypatch.setattr(gw, "state", st)
    monkeypatch.setattr(gw, "engine", eng)

    yield st, eng, state_dir

    # Shut down the _background_learn_loop thread cleanly after the test.
    eng.state.switching = False
    eng.state.run_busy = False
    eng.live_waiting = 0
    eng.state.last_request_ts = 0.0
    eng.last_reply_ts = 0.0
    eng.learn_queue.put(None)
    eng.worker.join(timeout=1.5)


def _make_engine_quiet(eng: gw.RVTTTEngine) -> None:
    """Backdate timestamps by over six seconds so _wait_for_quiet_gpu returns immediately."""
    past = time.time() - 20.0
    eng.state.last_request_ts = past
    eng.last_reply_ts = past


# =====================================================================
# SCENARIO 1 — ISOLATION BETWEEN head10 AND itHead (QUEUE AND BACKGROUND THREAD RACES)
# =====================================================================
def test_1_variant_isolation_head10_never_leaks_into_ithead(isolated_gateway):
    st, eng, state_dir = isolated_gateway

    # Switch to head10 first.
    eng.switch_model_variant("head10")
    assert st.model_variant == "head10"
    assert eng.variant_epoch == 1
    head10_epoch = eng.variant_epoch

    # Pause background processing with run_busy=True to keep head10 entries in the queue.
    st.run_busy = True
    eng.learn_queue.put(("SECRET_HEAD10_QUEUE_1", "head10 response 1", "rv/post", "head10", head10_epoch))
    eng.learn_queue.put(("SECRET_HEAD10_QUEUE_2", "head10 response 2", "rv/post", "head10", head10_epoch))
    assert eng.learn_queue.qsize() == 2

    # Switching to itHead must clear the head10 queue before the engine adopts the itHead paths.
    eng.switch_model_variant("itHead")
    assert st.model_variant == "itHead"
    assert eng.variant_epoch == 2
    assert eng.learn_queue.qsize() == 0

    # Simulate a race by queuing a late head10 entry and a legacy three-item tuple after the switch.
    # Follow them with a valid entry from the current itHead epoch.
    _make_engine_quiet(eng)
    eng.learn_queue.put(("SECRET_HEAD10_LATE", "Late response from head10", "rv/post", "head10", head10_epoch))
    eng.learn_queue.put(("SECRET_HEAD10_NO_EPOCH", "Legacy three-item tuple", "rv/post"))
    eng.learn_queue.put(("VALID_ENTRY_ITHEAD_OK", "Valid knowledge for itHead", "chat", "itHead", eng.variant_epoch))

    # Wait for _background_learn_loop to process the batch.
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if eng.learn_queue.empty() and not eng.is_learning and len(eng.ledger) >= 1:
            break
        time.sleep(0.02)

    ledger_ithead_file = state_dir / "ledger_itHead.json"
    journal_ithead_file = state_dir / "journal_itHead.md"
    adapter_ithead_file = state_dir / "ttt_hybrid_itHead.pt"

    assert ledger_ithead_file.exists()
    assert journal_ithead_file.exists()
    assert adapter_ithead_file.exists()

    ledger_raw = ledger_ithead_file.read_text(encoding="utf-8")
    journal_raw = journal_ithead_file.read_text(encoding="utf-8")
    adapter_raw = adapter_ithead_file.read_text(encoding="utf-8")

    # Verify that no head10 data reached the itHead files.
    for forbidden in ("SECRET_HEAD10_QUEUE_1", "SECRET_HEAD10_QUEUE_2", "SECRET_HEAD10_LATE", "SECRET_HEAD10_NO_EPOCH"):
        assert forbidden not in ledger_raw
        assert forbidden not in journal_raw
        assert forbidden not in adapter_raw

    # Verify that all three files contain the valid itHead entry.
    assert "VALID_ENTRY_ITHEAD_OK" in ledger_raw
    assert "VALID_ENTRY_ITHEAD_OK" in journal_raw
    assert "VALID_ENTRY_ITHEAD_OK" in adapter_raw


def test_1b_mid_distill_variant_switch_discards_inflight_item(isolated_gateway, monkeypatch):
    """Test a race where the Distiller picks up a head10 entry before switch_model_variant runs."""
    st, eng, state_dir = isolated_gateway
    eng.switch_model_variant("head10")
    head10_ep = eng.variant_epoch

    distill_entered = threading.Event()
    orig_distill = eng._distill_exchange_unlocked

    def _slow_distill(u_txt: str, a_txt: str):
        distill_entered.set()
        time.sleep(0.08)
        return orig_distill(u_txt, a_txt)

    monkeypatch.setattr(eng, "_distill_exchange_unlocked", _slow_distill)
    _make_engine_quiet(eng)

    # Queue a head10 entry so the worker calls _distill_exchange_unlocked while holding gpu_lock.
    eng.learn_queue.put(("INFLIGHT_HEAD10_RACE", "In-flight response from head10", "chat", "head10", head10_ep))
    assert distill_entered.wait(timeout=1.5)

    # Switch to itHead while the Distiller runs. The switch waits for gpu_lock and increments the epoch.
    eng.switch_model_variant("itHead")
    _make_engine_quiet(eng)

    # Give the worker time to finish this iteration.
    deadline = time.time() + 1.5
    while eng.is_learning and time.time() < deadline:
        time.sleep(0.02)

    assert st.model_variant == "itHead"
    assert all("INFLIGHT_HEAD10_RACE" not in json.dumps(e) for e in eng.ledger)
    for fname in ("ledger_itHead.json", "journal_itHead.md", "ttt_hybrid_itHead.pt"):
        fpath = state_dir / fname
        if fpath.exists():
            assert "INFLIGHT_HEAD10_RACE" not in fpath.read_text(encoding="utf-8")


# =====================================================================
# SCENARIO 2 — MEMORY MODES (AUTO / RV / BASELINE) AND DISTILLER AUTONOMY IN AUTO
# =====================================================================
def test_2_memory_modes_auto_rv_baseline_sync_and_stream(isolated_gateway):
    st, eng, _state_dir = isolated_gateway

    # Pause the worker with run_busy=True so we can inspect learn_queue.
    eng.switch_model_variant("head10")
    expected_ep = eng.variant_epoch
    st.run_busy = True

    # 1) AUTO queues both sync and streaming responses with (variant, epoch) for any X-RV-Activity.
    st.mode = "AUTO"
    res_auto = eng.generate_chat_sync(
        [{"role": "user", "content": "Important calibration rule in AUTO mode"}],
        max_tokens=64,
        activity_tag="blind_rv/touch1",
    )
    assert res_auto["text"]
    assert eng.learn_queue.qsize() == 1
    item_sync = eng.learn_queue.get_nowait()
    assert len(item_sync) == 5
    u_txt, reply, act_tag, item_var, item_ep = item_sync
    assert "Important calibration rule" in u_txt
    assert reply == res_auto["text"]
    assert act_tag == "blind_rv/touch1"
    assert item_var == "head10"
    assert item_ep == expected_ep

    # Check SSE streaming in AUTO mode.
    chunks = list(
        eng.generate_chat_stream(
            [{"role": "user", "content": "Streaming request in AUTO mode"}],
            max_tokens=64,
            activity_tag="chat/stream",
        )
    )
    assert any("[DONE]" in c for c in chunks)
    assert eng.learn_queue.qsize() == 1
    item_stream = eng.learn_queue.get_nowait()
    assert len(item_stream) == 5
    assert item_stream[3] == "head10"
    assert item_stream[4] == expected_ep

    # 2) RV keeps the queue empty for both sync and streaming requests.
    st.mode = "RV"
    eng.generate_chat_sync([{"role": "user", "content": "Blind RV session without memory writes"}], max_tokens=64)
    list(eng.generate_chat_stream([{"role": "user", "content": "Streaming blind RV session"}], max_tokens=64))
    assert eng.learn_queue.empty()

    # 3) BASELINE keeps the queue empty for both sync and streaming requests.
    st.mode = "BASELINE"
    eng.generate_chat_sync([{"role": "user", "content": "Pure baseline without memory writes"}], max_tokens=64)
    list(eng.generate_chat_stream([{"role": "user", "content": "Streaming baseline request"}], max_tokens=64))
    assert eng.learn_queue.empty()


# =====================================================================
# SCENARIO 3 — TTT-2 CONTRACT (BUSY / IDLE, BEARER AUTHENTICATION, 900-SECOND TIMEOUT)
# =====================================================================
def test_3_ttt2_busy_idle_contract_and_timeout(isolated_gateway, monkeypatch):
    st, eng, _state_dir = isolated_gateway
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "secret-rv-token")
    client = TestClient(gw.app)
    auth_hdr = {"Authorization": "Bearer secret-rv-token"}

    assert st.run_busy_timeout_sec == 900
    assert st.run_busy is False

    # 1) A request with X-RV-Run-State: busy sets run_busy=True.
    resp = client.post(
        "/v1/chat/completions",
        headers={**auth_hdr, "X-RV-Run-State": "busy", "X-RV-Activity": "harness", "X-RV-Phase": "step1"},
        json={"model": gw.FIXED_API_MODEL_NAME, "messages": [{"role": "user", "content": "Automated TTT-2 step"}]},
    )
    assert resp.status_code == 200
    assert st.run_busy is True

    # Verify that _wait_for_quiet_gpu blocks the worker when run_busy=True or switching=True.
    _make_engine_quiet(eng)
    # Backdate last_request_ts by 10 seconds, well within the 900-second timeout, to isolate run_busy.
    st.last_request_ts = time.time() - 10.0
    eng.last_reply_ts = time.time() - 10.0

    unblocked = threading.Event()
    t_wait = threading.Thread(target=lambda: (eng._wait_for_quiet_gpu(), unblocked.set()), daemon=True)
    t_wait.start()
    time.sleep(0.12)
    assert not unblocked.is_set(), "_wait_for_quiet_gpu must remain blocked while run_busy=True"

    # A missing or invalid Bearer token on POST /v1/rv/idle must return 401 and leave the worker blocked.
    r_unauth = client.post("/v1/rv/idle", headers={"Authorization": "Bearer wrong-key"})
    assert r_unauth.status_code == 401
    assert st.run_busy is True

    # 2) An authenticated POST /v1/rv/idle clears run_busy and unblocks _wait_for_quiet_gpu.
    r_idle = client.post("/v1/rv/idle", headers=auth_hdr)
    assert r_idle.status_code == 200
    assert r_idle.json() == {"status": "ok", "run_state": "idle"}
    assert st.run_busy is False
    assert unblocked.wait(timeout=1.5), "_wait_for_quiet_gpu must unblock after POST /v1/rv/idle"

    # 3) The 900-second run_busy_timeout_sec safeguard clears run_busy automatically.
    st.run_busy = True
    st.last_request_ts = time.time() - (st.run_busy_timeout_sec + 5)
    eng.last_reply_ts = time.time() - (st.run_busy_timeout_sec + 5)
    assert eng._is_run_busy_effective() is False
    assert st.run_busy is False


# =====================================================================
# SCENARIO 4 — HTTP 503 SLEEPING AND GET /v1/ttt/status
# =====================================================================
def test_4_sleeping_503_contract_and_ttt_status(isolated_gateway, monkeypatch):
    st, _eng, _state_dir = isolated_gateway
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "test-key-503")
    client = TestClient(gw.app)
    headers = {"Authorization": "Bearer test-key-503"}

    # Ready state (sleeping = False)
    st.sleeping = False
    r_ready = client.get("/v1/ttt/status", headers=headers)
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    # Sleeping state (sleeping = True)
    st.sleeping = True
    r_sleep_status = client.get("/v1/ttt/status", headers=headers)
    assert r_sleep_status.status_code == 200
    assert r_sleep_status.json()["status"] == "sleeping"

    r_chat = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": gw.FIXED_API_MODEL_NAME, "messages": [{"role": "user", "content": "Hello?"}]},
    )
    assert r_chat.status_code == 503
    assert r_chat.headers.get("retry-after") == "30"
    body = r_chat.json()
    assert "detail" not in body
    assert "error" in body
    assert body["error"]["code"] == "SLEEPING"
    assert isinstance(body["error"].get("message"), str) and len(body["error"]["message"]) > 0


# =====================================================================
# SCENARIO 5 — STARTUP CONSISTENCY (active_variant.txt) AND RV_MODEL_ID VALIDATION
# =====================================================================
def test_5_active_variant_persistence_and_model_id_validation(isolated_gateway, monkeypatch):
    st, eng, state_dir = isolated_gateway
    av_file = state_dir / "active_variant.txt"

    # 1) Default to itHead when both RV_MODEL_VARIANT and active_variant.txt are absent.
    monkeypatch.delenv("RV_MODEL_VARIANT", raising=False)
    monkeypatch.delenv("RV_MODEL_ID", raising=False)
    assert not av_file.exists()
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # 2) Switching to head10 saves the selection in active_variant.txt for the next startup.
    eng.switch_model_variant("head10")
    assert av_file.exists()
    assert av_file.read_text(encoding="utf-8").strip() == "head10"
    assert gw.resolve_initial_variant(state_dir) == "head10"

    # 3) An explicit RV_MODEL_VARIANT takes precedence over active_variant.txt.
    monkeypatch.setenv("RV_MODEL_VARIANT", "itHead")
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # Switching back to itHead updates active_variant.txt accordingly.
    eng.switch_model_variant("itHead")
    assert av_file.read_text(encoding="utf-8").strip() == "itHead"
    monkeypatch.delenv("RV_MODEL_VARIANT", raising=False)
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # Fall back to itHead if active_variant.txt contains an unknown variant.
    av_file.write_text("unknown_variant_xyz\n", encoding="utf-8")
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # 4) Validate RV_MODEL_ID against RV_MODEL_VARIANT only for DEFAULT_VARIANT so [m] still works.
    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "itHead")
    monkeypatch.setenv("RV_MODEL_ID", "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4")
    with pytest.raises(ValueError, match="head10"):
        gw.resolve_model_id("itHead")

    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "head10")
    monkeypatch.setenv("RV_MODEL_ID", "Presence-Beyond-Form/gemma-4-31B-rv-core40-itHead-BNB-NF4")
    with pytest.raises(ValueError, match="itHead"):
        gw.resolve_model_id("head10")

    monkeypatch.setenv("RV_MODEL_ID", "/workspace/models/gemma4-rv-nf4")
    with pytest.raises(ValueError, match="itHead"):
        gw.resolve_model_id("head10")

    # A matching RV_MODEL_ID and DEFAULT_VARIANT pair passes validation.
    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "head10")
    monkeypatch.setenv("RV_MODEL_ID", "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4")
    assert gw.resolve_model_id("head10") == "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4"


def test_5b_switch_model_variant_succeeds_with_rv_model_id_set_for_startup_variant(isolated_gateway, monkeypatch):
    """Setting RV_MODEL_ID for the startup variant still allows [m] to switch to the other variant.
    On return, an invalid RV_MODEL_ID must stop switch_model_variant before it frees VRAM."""
    st, eng, _state_dir = isolated_gateway

    # The startup variant itHead has an explicit RV_MODEL_ID.
    custom_ithead_id = "/custom/models/my-itHead-nf4"
    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "itHead")
    monkeypatch.setenv("RV_MODEL_ID", custom_ithead_id)
    assert st.model_variant == "itHead"

    # Switching to head10 with [m] uses the head10 configuration from MODEL_VARIANTS.
    eng.switch_model_variant("head10")
    assert st.model_variant == "head10"
    assert eng.model_id in (
        gw.MODEL_VARIANTS["head10"]["hf_repo"],
        str(gw.MODEL_VARIANTS["head10"]["local_dir"]),
    )

    # Switching back to itHead with [m] restores custom_ithead_id.
    eng.switch_model_variant("itHead")
    assert st.model_variant == "itHead"
    assert eng.model_id == custom_ithead_id

    # A conflicting RV_MODEL_ID must raise ValueError before the engine unloads the current model from VRAM.
    eng.switch_model_variant("head10")
    prev_model_obj = eng.model
    prev_epoch = eng.variant_epoch
    monkeypatch.setenv("RV_MODEL_ID", "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4")
    with pytest.raises(ValueError, match="head10"):
        eng.switch_model_variant("itHead")
    assert st.model_variant == "head10"
    assert st.switching is False
    assert eng.variant_epoch == prev_epoch
    assert eng.model is prev_model_obj


def test_6a_json_syntax_auto_repair_without_retry(isolated_gateway, capsys):
    """Mechanical JSON syntax typos (missing comma, trailing comma, missing ']' before '}')
    must be auto-repaired on attempt 1 without triggering an AI retry."""
    _st, eng, _state_dir = isolated_gateway

    # Case 1: missing comma between sublists + trailing comma
    calls_1 = []
    eng._gen_base_greedy_unlocked = lambda prompt, max_new_tokens=512: (
        calls_1.append(prompt) or '{"groups": [["m001", "m002"]\n["m003", "m004"],]}'
    )
    data1, err1, aborted1 = eng._call_json_with_repair(
        "BASE", lambda d: (True, "", ""), label="Stage 2A", is_auto=False
    )
    assert not aborted1 and err1 is None
    assert data1 == {"groups": [["m001", "m002"], ["m003", "m004"]]}
    assert len(calls_1) == 1, "Auto-repair must not trigger an AI retry"
    out1 = capsys.readouterr().out
    assert "[JSON AUTO-REPAIR - Stage 2A]" in out1

    # Case 2: missing closing ']' before '}'
    calls_2 = []
    eng._gen_base_greedy_unlocked = lambda prompt, max_new_tokens=512: (
        calls_2.append(prompt) or '{\n  "groups": [\n    ["m001", "m002"],\n    ["m003", "m004"]\n}'
    )
    data2, err2, aborted2 = eng._call_json_with_repair(
        "BASE", lambda d: (True, "", ""), label="Stage 2A", is_auto=False
    )
    assert not aborted2 and err2 is None
    assert data2 == {"groups": [["m001", "m002"], ["m003", "m004"]]}
    assert len(calls_2) == 1, "Auto-repair for missing ']' must not trigger an AI retry"
    out2 = capsys.readouterr().out
    assert "[JSON AUTO-REPAIR - Stage 2A]" in out2


def test_6b_sleep_stage2a_reports_all_errors_at_once_and_warns_on_failure(isolated_gateway, capsys):
    """Validator _v2a collects all errors in one pass (2 duplicate IDs + 1 non-existent ID + short group),
    and logs a WARNING instead of a misleading OK when all attempts fail."""
    _st, eng, _state_dir = isolated_gateway

    eng.ledger = [
        {"id": f"m00{i}", "turn": f"T000{i}", "status": "ACTIVE", "q": f"Question {i}", "a": f"Answer {i}", "weight": 1.0, "repeats": 1, "kind": "FACT"}
        for i in range(1, 6)
    ]

    prompts_seen: List[str] = []
    stage2a_calls = [0]

    def fake_gen(prompt: str, max_new_tokens: int = 240) -> str:
        prompts_seen.append(prompt)
        if "SLEEP STAGE 1" in prompt:
            return '{"superseded": [], "evict": []}'
        if "SLEEP STAGE 2A" in prompt:
            stage2a_calls[0] += 1
            if stage2a_calls[0] == 1:
                # 2 duplicate IDs (m002, m003) + 1 non-existent (m999) + 1 short group (["m004"])
                return '{"groups": [["m001", "m002"], ["m002", "m003"], ["m003", "m999"], ["m004"]]}'
            return "not json"
        if "SLEEP STAGE 3A" in prompt:
            return '{"ids": []}'
        if "SLEEP STAGE 4" in prompt:
            return '{"ok": true, "extra_evict": [], "extra_merge": []}'
        return "{}"

    eng._gen_base_greedy_unlocked = fake_gen
    eng._burn_sleep_minibatch_unlocked = lambda survivors: {
        "burned": len(survivors), "epochs": 1, "steps": 1, "loss": "0.1->0.05",
        "avg_ce": 0.1, "max_ce": 0.2, "kl": 0.01, "p99_kl": 0.02, "max_kl": 0.05,
        "retried": False, "rolled_back": False, "sec": 0.01,
    }

    eng.run_sleep_cycle(is_auto=False)
    out = capsys.readouterr().out

    # Repair prompt for Stage 2A attempt 2 must list ALL errors at once
    stage2a_retry_prompts = [p for p in prompts_seen if "SLEEP STAGE 2A" in p and "EXACT ERROR:" in p]
    assert len(stage2a_retry_prompts) >= 1
    first_retry = stage2a_retry_prompts[0]
    assert "m002" in first_retry and "m003" in first_retry
    assert "m999" in first_retry
    assert "<2 IDs" in first_retry

    # Failing Stage 2A must log WARNING, NOT a misleading OK
    assert "[SLEEP STAGE 2A WARNING]" in out
    assert "[SLEEP STAGE 2A OK]" not in out


def test_7_distiller_strips_thinking_blocks_and_skips_empty():
    """Distiller strips complete and truncated <|channel>thought blocks from asst_txt before prompting and
    writing source_text, and returns [] without calling GPU if nothing remains."""
    eng = object.__new__(gw.RVTTTEngine)

    # (a) Complete thinking block + final answer
    captured_prompts: List[str] = []

    def fake_gen_ok(prompt: str, max_new_tokens: int = 260) -> str:
        captured_prompts.append(prompt)
        return json.dumps({
            "importance": "IMPORTANT",
            "kind": "FACT",
            "pairs": [{"q": "What is the final answer?", "a": "Final answer without any thinking scratchpad."}],
        }, ensure_ascii=False)

    eng._gen_base_greedy_unlocked = fake_gen_ok
    res = eng._distill_exchange_unlocked(
        "Describe the experiment result.",
        "<|channel>thought Long internal reasoning... <channel|> Final answer.",
    )
    assert len(captured_prompts) == 1
    assert "<|channel>thought" not in captured_prompts[0]
    assert "Long internal reasoning" not in captured_prompts[0]
    assert "Final answer." in captured_prompts[0]
    assert len(res) == 1
    assert "<|channel>thought" not in res[0]["source_text"]
    assert "Long internal reasoning" not in res[0]["source_text"]
    assert res[0]["source_text"].endswith("ASSISTANT: Final answer.")

    # (b) Truncated thinking with no final answer -> returns [] without calling _gen_base_greedy_unlocked
    gpu_calls = []
    eng._gen_base_greedy_unlocked = lambda prompt, max_new_tokens=260: (gpu_calls.append(prompt) or "{}")
    res_trunc = eng._distill_exchange_unlocked(
        "Describe the experiment result.",
        "<|channel>thought scratchpad only...",
    )
    assert res_trunc == []
    assert len(gpu_calls) == 0, "Must not call GPU when truncated thinking leaves no final answer"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled,cut", [(True, False), (False, False), (True, True), (False, True)])
def test_gemma_channels(isolated_gateway, monkeypatch, stream, enabled, cut):
    st, eng, _ = isolated_gateway
    st.enable_thinking = enabled
    st.mode = "AUTO"
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "test-token")
    items = []
    original_put = eng.learn_queue.put
    monkeypatch.setattr(eng.learn_queue, "put", lambda item: original_put(None) if item is None else items.append(item))
    pieces = ["<|chan", "nel>thought\nThought"]
    if not cut:
        pieces += ["<chan", "nel|>\nAnswer<|tu", "rn|>"]

    def decode(self, ids, skip_special_tokens=True):
        assert not skip_special_tokens
        return "".join(pieces)

    class SplitStreamer(FakeStreamer):
        def __init__(self, *args, **kwargs):
            assert kwargs["skip_special_tokens"] is False
            super().__init__(*args, **kwargs)
            self.sent = False

        def put_text(self, text):
            if not self.sent:
                self.sent = True
                for piece in pieces:
                    super().put_text(piece)

    monkeypatch.setattr(FakeTokenizer, "decode", decode)
    monkeypatch.setattr(gw, "TextIteratorStreamer", SplitStreamer)
    result = TestClient(gw.app).post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer test-token"},
        json={
            "model": gw.FIXED_API_MODEL_NAME,
            "stream": stream,
            "messages": [{"role": "user", "content": "Memory test"}],
        },
    )
    assert result.status_code == 200
    if stream:
        frames = [line[6:] for line in result.text.splitlines() if line.startswith("data: ")]
        assert frames.pop() == "[DONE]"
        parts = [json.loads(f)["choices"][0]["delta"] for f in frames]
    else:
        parts = [result.json()["choices"][0]["message"]]
    assert "".join(p.get("content", "") for p in parts) == ("" if cut else "Answer")
    assert "".join(p.get("reasoning_content", "") for p in parts) == ("Thought" if enabled else "")
    if not enabled:
        assert all("reasoning_content" not in p for p in parts)
    assert [item[1] for item in items] == ([] if cut else ["Answer"])


def test_all_channel_boundaries():
    raw = "<bos><|channel>thought\nThought<channel|>\nText<end_of_turn><eos><pad>"
    for i in range(len(raw) + 1):
        parser = gw._ThoughtStreamSplitter()
        out = list(parser.feed(raw[:i])) + list(parser.feed(raw[i:], final=True))
        assert "".join(v for k, v in out if k == "content") == "Text"
        assert "".join(v for k, v in out if k == "reasoning_content") == "Thought"
    assert gw._split_thought_and_content("thought example<|turn|>") == ("", "thought example")


