#!/usr/bin/env python3
"""
Pakiet testów regresyjnych CPU-only dla rv_ttt_gateway.py (< 3s, bez GPU i bez wag 31B).

Pokrywa scenariusze:
1. Izolacja head10 vs itHead (kolejka learn_queue, switch_model_variant, wyścig wątku tła).
2. Tryby pamięci (AUTO / RV / BASELINE) oraz autonomia Destylatora w AUTO (sync + stream SSE).
3. Kontrakt TTT-2 (X-RV-Run-State: busy, POST /v1/rv/idle z Bearer auth, timeout run_busy_timeout_sec).
4. Kontrakt 503 SLEEPING (Retry-After: 30, brak klucza 'detail') oraz GET /v1/ttt/status.
5. Spójność startu (active_variant.txt vs RV_MODEL_VARIANT vs domyślny itHead) i walidacja RV_MODEL_ID.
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
# ATRAPY (MOCKS) MODELU / TOKENIZERA / TENSORÓW CPU-ONLY
# =====================================================================
class FakeTensor:
    """Lekka atrapa tensora 1D/2D działająca na czystym Pythonie (0 MB VRAM)."""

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
            return "Zrozumiałem, zapamiętuję ważną informację testową."
        return f"decoded_{len(raw)}"


class FakeStreamer:
    """Atrapa TextIteratorStreamer pod testy generate_chat_stream bez transformers."""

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
            streamer.put_text("Zrozumiałem, ")
            streamer.put_text("odpowiedź streamowana.")
            streamer.end()
        return FakeTensor([in_row + [901, 902, 903]])


@pytest.fixture
def isolated_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Konfiguruje odizolowany STATE_DIR w tmp_path i lekką atrapę silnika RVTTTEngine bez GPU."""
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
        if "SMIEC_TRIGGER" in user_txt:
            return []
        return [
            {
                "q": f"Pytanie kontrolne o: {user_txt[:60]}",
                "a": f"Trwała wiedza zapisana z odpowiedzi: {user_txt[:60]} -> {asst_txt[:60]}",
                "source_text": f"USER: {user_txt}\nASSISTANT: {asst_txt}",
                "weight": 1.0,
                "repeats": 1,
                "importance": "WAZNE",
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

    # Czyste zamknięcie wątku _background_learn_loop po teście
    eng.state.switching = False
    eng.state.run_busy = False
    eng.live_waiting = 0
    eng.state.last_request_ts = 0.0
    eng.last_reply_ts = 0.0
    eng.learn_queue.put(None)
    eng.worker.join(timeout=1.5)


def _make_engine_quiet(eng: gw.RVTTTEngine) -> None:
    """Ustawia znaczniki czasu >6s wstecz, aby _wait_for_quiet_gpu przepuszczał natychmiast."""
    past = time.time() - 20.0
    eng.state.last_request_ts = past
    eng.last_reply_ts = past


# =====================================================================
# SCENARIUSZ 1: IZOLACJA head10 vs itHead (kolejka + wyścig wątku tła)
# =====================================================================
def test_1_variant_isolation_head10_never_leaks_into_ithead(isolated_gateway):
    st, eng, state_dir = isolated_gateway

    # Przełączamy najpierw na head10
    eng.switch_model_variant("head10")
    assert st.model_variant == "head10"
    assert eng.variant_epoch == 1
    head10_epoch = eng.variant_epoch

    # Zatrzymujemy przetwarzanie w tle (run_busy=True), żeby wpisy z head10 zostały w kolejce
    st.run_busy = True
    eng.learn_queue.put(("SEKRET_HEAD10_KOLEJKA_1", "Odpowiedź head10 nr 1", "rv/post", "head10", head10_epoch))
    eng.learn_queue.put(("SEKRET_HEAD10_KOLEJKA_2", "Odpowiedź head10 nr 2", "rv/post", "head10", head10_epoch))
    assert eng.learn_queue.qsize() == 2

    # Przełączamy na itHead — kolejka z head10 musi zostać opróżniona PRZED podpięciem ścieżek itHead
    eng.switch_model_variant("itHead")
    assert st.model_variant == "itHead"
    assert eng.variant_epoch == 2
    assert eng.learn_queue.qsize() == 0

    # Dodatkowo symulujemy wyścig: spóźniony wpis z head10 (lub stara 3-krotka bez epoki) wpada po przełączeniu,
    # a zaraz po nim legalny wpis z bieżącego wariantu itHead@ep2.
    _make_engine_quiet(eng)
    eng.learn_queue.put(("SEKRET_HEAD10_SPOZNIONY", "Odpowiedź spóźniona z head10", "rv/post", "head10", head10_epoch))
    eng.learn_queue.put(("SEKRET_HEAD10_BEZ_EPOKI", "Stary format 3-krotki", "rv/post"))
    eng.learn_queue.put(("LEGALNY_WPIS_ITHEAD_OK", "Poprawna wiedza dla itHead", "chat", "itHead", eng.variant_epoch))

    # Czekamy aż wątek _background_learn_loop przetworzy paczkę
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

    # Żaden ślad z head10 nie mógł trafić do plików itHead
    for forbidden in ("SEKRET_HEAD10_KOLEJKA_1", "SEKRET_HEAD10_KOLEJKA_2", "SEKRET_HEAD10_SPOZNIONY", "SEKRET_HEAD10_BEZ_EPOKI"):
        assert forbidden not in ledger_raw
        assert forbidden not in journal_raw
        assert forbidden not in adapter_raw

    # Natomiast legalny wpis z itHead został poprawnie zapisany
    assert "LEGALNY_WPIS_ITHEAD_OK" in ledger_raw
    assert "LEGALNY_WPIS_ITHEAD_OK" in journal_raw
    assert "LEGALNY_WPIS_ITHEAD_OK" in adapter_raw


def test_1b_mid_distill_variant_switch_discards_inflight_item(isolated_gateway, monkeypatch):
    """Sprawdza wyścig w trakcie pracy Destylatora: wątek pobrał wpis z head10 przed switch_model_variant."""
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

    # Wrzucamy wpis dla head10 — wątek tła zaraz wejdzie w _distill_exchange_unlocked pod gpu_lock
    eng.learn_queue.put(("INFLIGHT_HEAD10_RACE", "Odpowiedź w locie z head10", "chat", "head10", head10_ep))
    assert distill_entered.wait(timeout=1.5)

    # W tym samym momencie przełączamy model na itHead (czeka na zwolnienie gpu_lock po Destylatorze i podbija epokę)
    eng.switch_model_variant("itHead")
    _make_engine_quiet(eng)

    # Dajemy wątkowi tła chwilę na dokończenie obrotu pętli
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
# SCENARIUSZ 2: TRYBY PAMIĘCI (AUTO / RV / BASELINE) + AUTONOMIA W AUTO
# =====================================================================
def test_2_memory_modes_auto_rv_baseline_sync_and_stream(isolated_gateway):
    st, eng, _state_dir = isolated_gateway

    # Zatrzymujemy konsumpcję kolejki przez wątek tła (run_busy=True), aby precyzyjnie zbadać zawartość learn_queue
    eng.switch_model_variant("head10")
    expected_ep = eng.variant_epoch
    st.run_busy = True

    # 1) Tryb AUTO (sync + stream + dowolne nagłówki X-RV-Activity): wszystko trafia do kolejki z (variant, epoch)
    st.mode = "AUTO"
    res_auto = eng.generate_chat_sync(
        [{"role": "user", "content": "Ważna reguła kalibracyjna w trybie AUTO"}],
        max_tokens=64,
        activity_tag="blind_rv/touch1",
    )
    assert res_auto["text"]
    assert eng.learn_queue.qsize() == 1
    item_sync = eng.learn_queue.get_nowait()
    assert len(item_sync) == 5
    u_txt, reply, act_tag, item_var, item_ep = item_sync
    assert "Ważna reguła kalibracyjna" in u_txt
    assert reply == res_auto["text"]
    assert act_tag == "blind_rv/touch1"
    assert item_var == "head10"
    assert item_ep == expected_ep

    # Sprawdzenie streamu SSE w trybie AUTO
    chunks = list(
        eng.generate_chat_stream(
            [{"role": "user", "content": "Zapytanie streamowane w trybie AUTO"}],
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

    # 2) Tryb RV: kolejka pozostaje pusta (sync i stream)
    st.mode = "RV"
    eng.generate_chat_sync([{"role": "user", "content": "Ślepa sesja RV — bez zapisu"}], max_tokens=64)
    list(eng.generate_chat_stream([{"role": "user", "content": "Ślepa sesja RV stream"}], max_tokens=64))
    assert eng.learn_queue.empty()

    # 3) Tryb BASELINE: kolejka pozostaje pusta (sync i stream)
    st.mode = "BASELINE"
    eng.generate_chat_sync([{"role": "user", "content": "Czysty baseline — bez zapisu"}], max_tokens=64)
    list(eng.generate_chat_stream([{"role": "user", "content": "Czysty baseline stream"}], max_tokens=64))
    assert eng.learn_queue.empty()


# =====================================================================
# SCENARIUSZ 3: KONTRAKT TTT-2 (busy / idle + Bearer + timeout 900s)
# =====================================================================
def test_3_ttt2_busy_idle_contract_and_timeout(isolated_gateway, monkeypatch):
    st, eng, _state_dir = isolated_gateway
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "secret-rv-token")
    client = TestClient(gw.app)
    auth_hdr = {"Authorization": "Bearer secret-rv-token"}

    assert st.run_busy_timeout_sec == 900
    assert st.run_busy is False

    # 1) Zapytanie z X-RV-Run-State: busy ustawia run_busy=True
    resp = client.post(
        "/v1/chat/completions",
        headers={**auth_hdr, "X-RV-Run-State": "busy", "X-RV-Activity": "harness", "X-RV-Phase": "step1"},
        json={"model": gw.FIXED_API_MODEL_NAME, "messages": [{"role": "user", "content": "Krok automatu TTT-2"}]},
    )
    assert resp.status_code == 200
    assert st.run_busy is True

    # Weryfikacja, że _wait_for_quiet_gpu faktycznie wstrzymuje wątek przy run_busy=True (i switching=True)
    _make_engine_quiet(eng)
    # Cofamy last_request_ts o 10s (< 900s timeoutu), żeby tylko run_busy blokowało _wait_for_quiet_gpu
    st.last_request_ts = time.time() - 10.0
    eng.last_reply_ts = time.time() - 10.0

    unblocked = threading.Event()
    t_wait = threading.Thread(target=lambda: (eng._wait_for_quiet_gpu(), unblocked.set()), daemon=True)
    t_wait.start()
    time.sleep(0.12)
    assert not unblocked.is_set(), "_wait_for_quiet_gpu nie powinien przepuścić, gdy run_busy=True"

    # Brak/błędny Bearer na POST /v1/rv/idle zwraca 401 i NIE zdejmuje blokady
    r_unauth = client.post("/v1/rv/idle", headers={"Authorization": "Bearer wrong-key"})
    assert r_unauth.status_code == 401
    assert st.run_busy is True

    # 2) Poprawny POST /v1/rv/idle z Bearerem zdejmuje run_busy i odblokowuje _wait_for_quiet_gpu
    r_idle = client.post("/v1/rv/idle", headers=auth_hdr)
    assert r_idle.status_code == 200
    assert r_idle.json() == {"status": "ok", "run_state": "idle"}
    assert st.run_busy is False
    assert unblocked.wait(timeout=1.5), "_wait_for_quiet_gpu powinien się odblokować po POST /v1/rv/idle"

    # 3) Awaryjny timeout run_busy_timeout_sec (900s) zdejmuje run_busy automatycznie
    st.run_busy = True
    st.last_request_ts = time.time() - (st.run_busy_timeout_sec + 5)
    eng.last_reply_ts = time.time() - (st.run_busy_timeout_sec + 5)
    assert eng._is_run_busy_effective() is False
    assert st.run_busy is False


# =====================================================================
# SCENARIUSZ 4: KONTRAKT 503 SLEEPING i GET /v1/ttt/status
# =====================================================================
def test_4_sleeping_503_contract_and_ttt_status(isolated_gateway, monkeypatch):
    st, _eng, _state_dir = isolated_gateway
    monkeypatch.setattr(gw, "REQUIRED_API_KEY", "test-key-503")
    client = TestClient(gw.app)
    headers = {"Authorization": "Bearer test-key-503"}

    # Stan ready (sleeping = False)
    st.sleeping = False
    r_ready = client.get("/v1/ttt/status", headers=headers)
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    # Stan sleeping (sleeping = True)
    st.sleeping = True
    r_sleep_status = client.get("/v1/ttt/status", headers=headers)
    assert r_sleep_status.status_code == 200
    assert r_sleep_status.json()["status"] == "sleeping"

    r_chat = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": gw.FIXED_API_MODEL_NAME, "messages": [{"role": "user", "content": "Halo?"}]},
    )
    assert r_chat.status_code == 503
    assert r_chat.headers.get("retry-after") == "30"
    body = r_chat.json()
    assert "detail" not in body
    assert "error" in body
    assert body["error"]["code"] == "SLEEPING"
    assert isinstance(body["error"].get("message"), str) and len(body["error"]["message"]) > 0


# =====================================================================
# SCENARIUSZ 5: SPÓJNOŚĆ STARTU (active_variant.txt) i WALIDACJA RV_MODEL_ID
# =====================================================================
def test_5_active_variant_persistence_and_model_id_validation(isolated_gateway, monkeypatch):
    st, eng, state_dir = isolated_gateway
    av_file = state_dir / "active_variant.txt"

    # 1) Brak RV_MODEL_VARIANT i brak active_variant.txt -> domyślnie "itHead"
    monkeypatch.delenv("RV_MODEL_VARIANT", raising=False)
    monkeypatch.delenv("RV_MODEL_ID", raising=False)
    assert not av_file.exists()
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # 2) Przełączenie na head10 zapisuje active_variant.txt, a ponowny wybór przy starcie odtwarza "head10"
    eng.switch_model_variant("head10")
    assert av_file.exists()
    assert av_file.read_text(encoding="utf-8").strip() == "head10"
    assert gw.resolve_initial_variant(state_dir) == "head10"

    # 3) Jawnie ustawione RV_MODEL_VARIANT ma wyższy priorytet niż active_variant.txt
    monkeypatch.setenv("RV_MODEL_VARIANT", "itHead")
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # Powrót na itHead aktualizuje active_variant.txt z powrotem na "itHead"
    eng.switch_model_variant("itHead")
    assert av_file.read_text(encoding="utf-8").strip() == "itHead"
    monkeypatch.delenv("RV_MODEL_VARIANT", raising=False)
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # Uszkodzony plik active_variant.txt bezpiecznie wraca do "itHead"
    av_file.write_text("nieznany_wariant_xyz\n", encoding="utf-8")
    assert gw.resolve_initial_variant(state_dir) == "itHead"

    # 4) Walidacja RV_MODEL_ID vs RV_MODEL_VARIANT (tylko dla DEFAULT_VARIANT, żeby nie blokować [m])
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

    # Spójna para RV_MODEL_ID + DEFAULT_VARIANT przechodzi bez błędu
    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "head10")
    monkeypatch.setenv("RV_MODEL_ID", "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4")
    assert gw.resolve_model_id("head10") == "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4"


def test_5b_switch_model_variant_succeeds_with_rv_model_id_set_for_startup_variant(isolated_gateway, monkeypatch):
    """Ustawiony RV_MODEL_ID dla wariantu startowego nie blokuje przełączenia [m] na drugi wariant,
    a błędny RV_MODEL_ID przy powrocie przerywa switch_model_variant ZANIM zwolni VRAM."""
    st, eng, _state_dir = isolated_gateway

    # Startowy wariant itHead ma jawnie ustawiony własny RV_MODEL_ID
    custom_ithead_id = "/custom/models/my-itHead-nf4"
    monkeypatch.setattr(gw, "DEFAULT_VARIANT", "itHead")
    monkeypatch.setenv("RV_MODEL_ID", custom_ithead_id)
    assert st.model_variant == "itHead"

    # Przełączenie [m] na drugi wariant (head10) przechodzi gładko i używa konfiguracji head10 z MODEL_VARIANTS
    eng.switch_model_variant("head10")
    assert st.model_variant == "head10"
    assert eng.model_id == gw.MODEL_VARIANTS["head10"]["hf_repo"]

    # Powrót [m] na wariant startowy (itHead) również działa i używa custom_ithead_id
    eng.switch_model_variant("itHead")
    assert st.model_variant == "itHead"
    assert eng.model_id == custom_ithead_id

    # Gdyby przełączenie na DEFAULT_VARIANT napotkało sprzeczny RV_MODEL_ID, rzuca ValueError PRZED zwolnieniem modelu z VRAM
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

