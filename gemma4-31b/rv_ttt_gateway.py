#!/usr/bin/env python3
"""
RV TTT Gateway (Port 8000) — Produkcja pod AI RV Harness (OpenAI API)
- Model: Presence-Beyond-Form/gemma-4-31B-rv-core40-itHead-BNB-NF4
- Pamięć TTT: 1 hybrydowy adapter LoRA (10L language_model MLP r=16, Context Distillation KL+0.50*CE)
  + dynamiczne skalowanie (CHAT=1.0 / RV=0.65 / BASELINE=0.0) + szybki Destylator w tle + ręczny Sen
- Sampler: 4_llama_exp100, 3_lin_h185, lin_legacy_h250, B1_fixed_080 + własna stała temperatura [f]
- Myślenie: enable_thinking domyślnie OFF, przełącznik [t] w locie
"""

import os
import warnings, logging
warnings.filterwarnings("ignore", message=".*past_key_values.*", category=FutureWarning)
class _DropCacheDep(logging.Filter):
    def filter(self, rec): return "past_key_values" not in rec.getMessage()
logging.getLogger("transformers").addFilter(_DropCacheDep())
import copy
import gc

MAX_INPUT_TOKENS = 65000  # bezpieczny limit wejścia dla 48 GB VRAM (rezerwa do ~80000)
import re
import sys
import json
import math
import random
import time
import uuid
import queue
import signal
import shutil
import struct
import threading
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

# =====================================================================
# 1. BEZPIECZNIKI ŚRODOWISKOWE RUNPOD / GEESEFS (PRZED IMPORTEM HF!)
# =====================================================================
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
BASE_DIR = Path("/workspace-global") if Path("/workspace-global").exists() else Path("/workspace")
os.environ.setdefault("HF_HOME", str(BASE_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(BASE_DIR / "huggingface" / "hub"))

GATEWAY_DIR = BASE_DIR / "rv_ttt_gateway"
STATE_DIR = GATEWAY_DIR / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
HF_TOKEN_FILE = BASE_DIR / ".hf_token"

MODEL_VARIANTS = {
    "itHead": {
        "label": "Wersja A (itHead — z System Prompt)",
        "local_dir": BASE_DIR / "models" / "gemma4-rv-nf4",
        "hf_repo": "Presence-Beyond-Form/gemma-4-31B-rv-core40-itHead-BNB-NF4",
        "adapter_file": "ttt_hybrid_itHead.pt",
    },
    "head10": {
        "label": "Wersja B (head10 — lekka / bez System Prompt)",
        "local_dir": BASE_DIR / "models" / "gemma4-rv-head10-nf4",
        "hf_repo": "Presence-Beyond-Form/gemma-4-31B-rv-core40-head10-BNB-NF4",
        "adapter_file": "ttt_hybrid_head10.pt",
    },
}
DEFAULT_VARIANT = os.environ.get("RV_MODEL_VARIANT", "itHead")
if DEFAULT_VARIANT not in MODEL_VARIANTS:
    DEFAULT_VARIANT = "itHead"
FIXED_API_MODEL_NAME = "gemma-4-31B-rv-core40-ttt"

def resolve_model_id(variant: str) -> str:
    env_override = os.environ.get("RV_MODEL_ID", "").strip()
    if env_override and variant == DEFAULT_VARIANT:
        return env_override
    cfg = MODEL_VARIANTS[variant]
    return str(cfg["local_dir"]) if (cfg["local_dir"] / "config.json").exists() else cfg["hf_repo"]
EXTERNAL_PORT = int(os.environ.get("RV_PORT", "8000"))
REQUIRED_API_KEY = os.environ.get("RV_API_KEY", "").strip()

def _has_mod(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False

def ensure_deps():
    pkgs = [
        ("safetensors", "safetensors"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes"),
        ("peft", "peft"),
        ("huggingface_hub", "huggingface_hub"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
    ]
    missing = [pkg for mod, pkg in pkgs if not _has_mod(mod)]
    if missing:
        print(f"[ENV] Instaluję brakujące pakiety (--no-cache-dir): {', '.join(missing)}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "-U", *missing])

ensure_deps()

# Czyszczenie uszkodzonego cache kernels
hub_dir = Path(os.environ["HF_HUB_CACHE"])
if hub_dir.exists():
    for kd in hub_dir.glob("kernels--*"):
        shutil.rmtree(kd, ignore_errors=True)

import torch
import torch.nn.functional as F
import safetensors
import safetensors.torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    TextIteratorStreamer,
)
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

# =====================================================================
# 2. PEŁNY KONTRAKT NoMmapSafeOpen (odporny na SIGBUS na geesefs)
# =====================================================================
_ST_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8,
    "U8": torch.uint8, "BOOL": torch.bool,
}

class _NoMmapSlice:
    def __init__(self, parent: "NoMmapSafeOpen", name: str, info: Dict[str, Any]):
        self._parent = parent
        self._name = name
        self._shape = list(info["shape"])
        self._dtype = str(info["dtype"])
    def get_shape(self): return self._shape
    def get_dtype(self): return self._dtype
    def __getitem__(self, idx): return self._parent.get_tensor(self._name)[idx]

class NoMmapSafeOpen:
    def __init__(self, filename, framework="pt", device="cpu", **kwargs):
        self.filename = str(filename)
        self.device = device
        self._lock = threading.Lock()
        self._f = open(self.filename, "rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        header = json.loads(self._f.read(header_len).decode("utf-8"))
        self._metadata = header.pop("__metadata__", {})
        self._header = header
        self._data_start = 8 + header_len

    def __enter__(self): return self
    def __exit__(self, *a): self.close(); return False
    def close(self):
        if getattr(self, "_f", None) is not None:
            try: self._f.close()
            except Exception: pass
            self._f = None
    def __del__(self): self.close()
    def keys(self): return list(self._header.keys())
    def metadata(self): return self._metadata

    def get_tensor(self, name: str):
        info = self._header[name]
        start, end = info["data_offsets"]
        nbytes = end - start
        dtype = _ST_DTYPES[info["dtype"]]
        shape = info["shape"]
        if nbytes == 0:
            t = torch.empty(shape, dtype=dtype)
        else:
            raw = torch.empty(nbytes, dtype=torch.uint8)
            mv = memoryview(raw.numpy())
            with self._lock:
                self._f.seek(self._data_start + start)
                read_total = 0
                while read_total < nbytes:
                    n = self._f.readinto(mv[read_total:])
                    if not n: break
                    read_total += n
            t = raw.view(dtype).reshape(shape).clone()
        if str(self.device) != "cpu":
            t = t.to(self.device)
        return t

    def get_slice(self, name: str): return _NoMmapSlice(self, name, self._header[name])

safetensors.safe_open = NoMmapSafeOpen
safetensors.torch.safe_open = NoMmapSafeOpen
for _mname, _mod in list(sys.modules.items()):
    if _mname.startswith("transformers") and hasattr(_mod, "safe_open"):
        setattr(_mod, "safe_open", NoMmapSafeOpen)


# =====================================================================
# 3. SAMPLER PYTORCH (3x DYNATEMP + STAŁA 0.80 + WŁASNA STAŁA)
# =====================================================================
SAMPLER_PRESETS: Dict[str, Dict[str, Any]] = {
    "4_llama_exp100": {
        "key": "1",
        "label": "4_llama_exp100 (Dynatemp #1: 0.75-1.50 po top_k/top_p, exp=1.00)",
        "mode": "llama_dynatemp",
        "t_min": 0.75, "t_max": 1.50, "exp": 1.00, "top_k": 200, "top_p": 0.92,
    },
    "3_lin_h185": {
        "key": "2",
        "label": "3_lin_h185 (Dynatemp #2: 0.75-1.50 przed filtrami, H=0.40-1.85)",
        "mode": "linear_dynatemp",
        "t_min": 0.75, "t_max": 1.50, "h_low": 0.40, "h_high": 1.85, "top_k": 200, "top_p": 0.92,
    },
    "lin_legacy_h250": {
        "key": "3",
        "label": "lin_legacy_h250 (Stary PyTorch Dynatemp: 0.75-1.50, H=0.50-2.50)",
        "mode": "linear_dynatemp",
        "t_min": 0.75, "t_max": 1.50, "h_low": 0.50, "h_high": 2.50, "top_k": 200, "top_p": 0.92,
    },
    "B1_fixed_080": {
        "key": "4",
        "label": "B1_fixed_080 (Stała T=0.80, k=200, p=0.92)",
        "mode": "fixed",
        "temp": 0.80, "top_k": 200, "top_p": 0.92,
    },
    "custom_fixed": {
        "key": "f",
        "label": "Własna stała temperatura (k=200, p=0.92)",
        "mode": "fixed",
        "temp": 0.90, "top_k": 200, "top_p": 0.92,
    },
}

KEY_TO_PRESET = {
    "1": "4_llama_exp100",
    "2": "3_lin_h185",
    "3": "lin_legacy_h250",
    "4": "B1_fixed_080",
}

def _apply_top_k_1d(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    if 0 < top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return logits

def _apply_top_p_1d(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = torch.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)
    remove = cum_probs > top_p
    remove[1:] = remove[:-1].clone()
    remove[0] = False
    logits = logits.clone()
    logits[sorted_indices[remove]] = float("-inf")
    return logits


class _CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event):
        self.cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.cancel_event.is_set()


class RVServerSamplerProcessor(LogitsProcessor):
    """Jednolity LogitsProcessor (4_llama_exp100, 3_lin_h185, lin_legacy_h250, B1_fixed_080, custom_fixed)."""

    def __init__(self, preset_name: str = "B1_fixed_080", custom_temp: Optional[float] = None):
        if preset_name not in SAMPLER_PRESETS:
            raise ValueError(f"Nieznany preset: {preset_name}")
        self.preset_name = preset_name
        self.cfg = dict(SAMPLER_PRESETS[preset_name])
        if preset_name == "custom_fixed" and custom_temp is not None:
            self.cfg["temp"] = float(custom_temp)
        self.temps_log: List[float] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        out = scores.float().clone()
        cfg = self.cfg
        mode = cfg["mode"]

        for b in range(out.shape[0]):
            logits = out[b]
            if mode == "llama_dynatemp":
                logits = _apply_top_k_1d(logits, cfg["top_k"])
                logits = _apply_top_p_1d(logits, cfg["top_p"])
                valid = torch.isfinite(logits)
                n_valid = int(valid.sum().item())
                if n_valid <= 1:
                    temp = cfg["t_min"]
                else:
                    p = torch.softmax(logits[valid], dim=-1)
                    h = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
                    norm_h = min(max(h / math.log(n_valid), 0.0), 1.0)
                    temp = cfg["t_min"] + (norm_h ** cfg["exp"]) * (cfg["t_max"] - cfg["t_min"])
                logits = logits / max(temp, 1e-4)

            elif mode == "linear_dynatemp":
                p = torch.softmax(logits, dim=-1)
                h = float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
                frac = min(max((h - cfg["h_low"]) / max(1e-6, cfg["h_high"] - cfg["h_low"]), 0.0), 1.0)
                temp = cfg["t_min"] + frac * (cfg["t_max"] - cfg["t_min"])
                logits = logits / max(temp, 1e-4)
                logits = _apply_top_k_1d(logits, cfg["top_k"])
                logits = _apply_top_p_1d(logits, cfg["top_p"])

            elif mode == "fixed":
                temp = float(cfg["temp"])
                logits = _apply_top_k_1d(logits, cfg["top_k"])
                logits = logits / max(temp, 1e-4)
                logits = _apply_top_p_1d(logits, cfg["top_p"])

            out[b] = logits
            self.temps_log.append(temp)

        return out


# =====================================================================
# 4. SILNIK HYBRYDOWEJ PAMIĘCI TTT (10L MLP r=16 + CD + SEN + KL)
# =====================================================================
HYBRID_LAYERS = [18, 21, 24, 27, 30, 33, 36, 39, 41, 43]
HYBRID_RANK = 16
HYBRID_ALPHA = 32
CD_CE_ALPHA = 0.25
ONLINE_LR = 1.5e-4
SLEEP_LR = 2e-4
KL_LIMIT = 1.20
P99_KL_LIMIT = 2.50
ANCHOR_BATCH_SIZE = 6

ANCHOR_TRAIN_TEXTS = [
    "**Raport techniczny:** Wielowarstwowy układ chłodzenia pracował stabilnie przez dwanaście godzin bez przekraczania dopuszczalnego progu temperatury.",
    "**1. Obserwacja wstępna:** Na horyzoncie widać wyraźne, ciemno-szare pasmo chmur przesuwające się powoli z północnego zachodu nad dolinę rzeki.",
    "W języku polskim prawidłowa odmiana rzeczowników i przymiotników w zdaniach podrzędnie złożonych wymaga zachowania spójności rodzaju, liczby oraz przypadka.",
    "**Wniosek końcowy:** Zamiast mnożyć zbędne założenia, lepiej porównać dwa niezależne pomiary i zapisać różnicę w czytelnej, dwukolumnowej tabeli.",
    "Careful calibration requires separating direct sensory observations from premature analytical guesses, while keeping formatting clean and unambiguous.",
    "**Notatka robocza:** Rano na stacji kolejowej panował spokojny, jednostajny gwar; z głośników wybrzmiewały kolejne komunikaty o przyjazdach pociągów podmiejskich.",
]

CONTROL_SENTENCES = [
    "The morning mist settled quietly over the pine forest before sunrise.",
    "Water boils at one hundred degrees Celsius under standard atmospheric pressure.",
    "Woda wrze w temperaturze stu stopni Celsjusza przy normalnym ciśnieniu atmosferycznym.",
    "She opened the wooden window and listened to distant footsteps on the gravel road.",
    "A reliable scientific experiment changes only one variable at a time.",
    "Rzetelny eksperyment naukowy zmienia tylko jedną zmienną naraz i zapisuje wyniki.",
    "Three small boats rested beside the stone pier while the tide slowly receded.",
    "Gravity holds planets in elliptical orbits around their parent stars.",
    "Pociąg przyjechał na peron drugi punktualnie o siódmej piętnaście rano.",
    "Clear communication requires listening carefully before offering a conclusion.",
    "**1. Obserwacja:** Czuć wyraźne, statyczne napięcie oraz półprzepuszczalną strukturę techniczno-naturalną.",
    "Prosty rysunek ASCII:\n```text\n+-----+\n| OK  |\n+-----+\n```\nBlok został poprawnie zamknięty.",
    "Wynik JSON: {\"status\": \"ok\", \"values\": [1, 2, 3]} bez zbędnego przecinka.",
    "Podczas zaawansowanej kalibracji wielowarstwowych układów łatwo o zniekształcenie polskich końcówek fleksyjnych.",
]

STOPWORDS = {
    "what", "when", "where", "which", "that", "this", "with", "from", "into", "about", "there", "their",
    "they", "them", "have", "been", "were", "will", "would", "should", "could", "does", "must", "only",
    "than", "then", "also", "just", "very", "more", "most", "some", "such", "each", "after", "before",
    "during", "between", "through", "without", "assistant", "user", "model", "session", "protocol", "note",
}

THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>\s*", re.DOTALL)


def safe_copy_save_bytes(dst: Path, write_fn):
    tmp = Path(f"/tmp/{dst.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write_fn(tmp)
        shutil.copyfile(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


class GatewayState:
    def __init__(self):
        self.model_variant: str = DEFAULT_VARIANT  # "itHead" | "head10"
        self.switching: bool = False
        self.mode: str = "AUTO"                    # "AUTO" | "RV" | "BASELINE"
        self.rv_scale: float = 1.00                # domyślnie pełna siła 1.00
        self.sampler_preset: str = "4_llama_exp100"
        self.custom_fixed_temp: float = 0.90       # pod przycisk [f]
        self.enable_thinking: bool = False         # domyślnie wyłączone!
        self.last_kl: float = 0.0
        self.last_p99_kl: float = 0.0
        self.sleeping: bool = False
        self.turn_counter: int = 0
        self.auto_sleep_enabled: bool = False      # domyślnie WYŁĄCZONY ([a])
        self.auto_sleep_min_new: int = 10          # próg nowych wpisów
        self.auto_sleep_idle_sec: int = 300        # 5 min ciszy po sesji
        self.run_busy_timeout_sec: int = 900       # 15 min awaryjnego zdjęcia stanu BUSY
        self.run_busy: bool = False                # stan TTT-2 z Harnessa (busy/idle)
        self.new_entries_since_sleep: int = 0
        self.last_request_ts: float = time.time()

    def sampler_desc(self) -> str:
        if self.sampler_preset == "custom_fixed":
            return f"custom_fixed (Stała T={self.custom_fixed_temp:.2f}, k=200, p=0.92)"
        return SAMPLER_PRESETS[self.sampler_preset]["label"]


class RVTTTEngine:
    def __init__(self, state: GatewayState):
        self.state = state
        self.gpu_lock = threading.Lock()
        self.live_waiting: int = 0
        self.learn_queue: "queue.Queue[Tuple[str, str, str]]" = queue.Queue()
        self.ledger_path = STATE_DIR / "ledger.json"
        self.journal_path = STATE_DIR / "journal.md"
        self.memory_md_path = STATE_DIR / "lora_memory_now.md"
        self.ledger: List[Dict[str, Any]] = []
        self._base_scalings: List[Tuple[Any, float]] = []
        self._zero_state: Dict[str, torch.Tensor] = {}
        self._anchor_pack = None

        # Jednorazowa, bezpieczna migracja starych plików -> wariant itHead
        for old_name, new_name in [
            ("ttt_hybrid.pt", MODEL_VARIANTS["itHead"]["adapter_file"]),
            ("ledger.json", "ledger_itHead.json"),
            ("journal.md", "journal_itHead.md"),
        ]:
            src_f, dst_f = STATE_DIR / old_name, STATE_DIR / new_name
            if src_f.exists() and not dst_f.exists():
                shutil.copyfile(src_f, dst_f)
                print(f"[MIGRACJA] Skopiowano {src_f.name} -> {dst_f.name}", flush=True)

        self._bind_variant_paths(self.state.model_variant)
        self._load_model_and_adapter()
        self._cache_control_baseline()
        self._load_persisted_state()
        self.write_memory_snapshot_unlocked()

        self.is_learning: bool = False
        self.worker = threading.Thread(target=self._background_learn_loop, daemon=True)
        self.worker.start()
        self.auto_sleep_worker = threading.Thread(target=self._auto_sleep_loop, daemon=True)
        self.auto_sleep_worker.start()

    def _bind_variant_paths(self, variant: str):
        self.state.model_variant = variant
        self.model_id = resolve_model_id(variant)
        self.adapter_path = STATE_DIR / MODEL_VARIANTS[variant]["adapter_file"]
        self.ledger_path = STATE_DIR / f"ledger_{variant}.json"
        self.journal_path = STATE_DIR / f"journal_{variant}.md"
        self.memory_md_path = STATE_DIR / f"lora_memory_now_{variant}.md"

    def switch_model_variant(self, target_variant: str):
        if target_variant not in MODEL_VARIANTS:
            print(f"[BŁĄD] Nieznany wariant: {target_variant}", flush=True)
            return
        if target_variant == self.state.model_variant:
            print(f"[INFO] Model {target_variant} jest już załadowany.", flush=True)
            return
        print(f"\n[PRZEŁĄCZANIE] {self.state.model_variant} -> {target_variant} (zapis wag + pełne przeładowanie)...", flush=True)
        self.state.switching = True
        try:
            with self.gpu_lock:
                try:
                    self.save_state_unlocked()
                except Exception as e:
                    print(f"[PRZEŁĄCZANIE] Ostrzeżenie przy zapisie przed zmianą: {e}", flush=True)
                # Zwolnienie obecnego modelu z VRAM
                for attr in ("model", "tokenizer", "control_inputs", "control_base_logprobs", "_anchor_pack", "_zero_state", "_base_scalings"):
                    if hasattr(self, attr):
                        setattr(self, attr, None)
                gc.collect()
                torch.cuda.empty_cache()

                self._bind_variant_paths(target_variant)
                self.ledger = []
                self._base_scalings = []
                self._zero_state = {}
                self._anchor_pack = None
                self.state.last_kl = 0.0
                self.state.last_p99_kl = 0.0
                self.state.new_entries_since_sleep = 0
                self.state.run_busy = False

                self._load_model_and_adapter()
                self._cache_control_baseline()
                self._load_persisted_state()
                self.write_memory_snapshot_unlocked()
                print(
                    f"[PRZEŁĄCZANIE OK] Aktywny: {target_variant} ({MODEL_VARIANTS[target_variant]['label']}) | "
                    f"Wagi: {self.adapter_path.name} | Stała nazwa API: {FIXED_API_MODEL_NAME}",
                    flush=True,
                )
        finally:
            self.state.switching = False

    def _get_hf_token(self) -> Optional[str]:
        tok = os.environ.get("HF_TOKEN", "").strip()
        if not tok and HF_TOKEN_FILE.exists():
            tok = HF_TOKEN_FILE.read_text(encoding="utf-8").strip()
        if not tok:
            inp = input("Wklej HF_TOKEN (lub Enter jeśli repo publiczne): ").strip()
            if inp:
                HF_TOKEN_FILE.write_text(inp, encoding="utf-8")
                os.environ["HF_TOKEN"] = inp
                tok = inp
        return tok or None

    def _verify_and_repair_cache(self, repo_id: str, token: Optional[str]) -> Path:
        local_candidate = Path(repo_id)
        if local_candidate.exists() and (local_candidate / 'config.json').exists():
            shards = sorted(local_candidate.glob('*.safetensors'))
            print(f'[LOCAL MODEL] Ładuję 100% lokalnie bez Hugging Face: {local_candidate} ({len(shards)} shardów)', flush=True)
            return local_candidate
        cache_dir = os.environ["HF_HUB_CACHE"]
        snap = Path(snapshot_download(repo_id=repo_id, cache_dir=cache_dir, token=token, max_workers=2))
        rev = snap.name
        for f in sorted(list(snap.glob("*.json")) + list(snap.glob("*.jinja"))):
            bad = (not f.exists()) or (f.stat().st_size == 0)
            if not bad and f.suffix == ".json":
                try:
                    json.loads(f.read_text(encoding="utf-8"))
                except Exception:
                    bad = True
            if bad:
                print(f"[CACHE NAPRAWA] {f.name} (0 B / uszkodzony) -> pobieram ponownie...", flush=True)
                if f.is_symlink():
                    tgt = f.resolve()
                    if tgt.exists() and "blobs" in str(tgt):
                        tgt.unlink(missing_ok=True)
                f.unlink(missing_ok=True)
                hf_hub_download(repo_id=repo_id, filename=f.name, revision=rev, cache_dir=cache_dir, force_download=True, token=token)

        idx_file = snap / "model.safetensors.index.json"
        if idx_file.exists():
            shards = sorted(set(json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {}).values()))
        else:
            shards = sorted(p.name for p in snap.glob("*.safetensors"))
        for sh_name in shards:
            sp = snap / sh_name
            bad_sh = (not sp.exists()) or (sp.stat().st_size < 100 * 1024 * 1024)
            if not bad_sh:
                try:
                    with open(sp, "rb") as _fh:
                        hlen = struct.unpack("<Q", _fh.read(8))[0]
                        if hlen < 2 or hlen > 100 * 1024 * 1024:
                            bad_sh = True
                except Exception:
                    bad_sh = True
            if bad_sh:
                print(f"[CACHE NAPRAWA SHARDU] {sh_name} (uszkodzony/0 B) -> pobieram ponownie...", flush=True)
                if sp.is_symlink():
                    tgt = sp.resolve()
                    if tgt.exists() and "blobs" in str(tgt):
                        tgt.unlink(missing_ok=True)
                sp.unlink(missing_ok=True)
                out = Path(hf_hub_download(repo_id=repo_id, filename=sh_name, revision=rev, cache_dir=cache_dir, force_download=True, token=token))
                print(f"  [SHARD OK] {sh_name}: {out.stat().st_size / (1024**3):.2f} GB", flush=True)
            else:
                print(f"[SHARD OK] {sh_name}: {sp.stat().st_size / (1024**3):.2f} GB", flush=True)
        return snap

    def _load_model_and_adapter(self):
        token = self._get_hf_token()
        print(f"[1/4] Weryfikacja modelu [{self.state.model_variant}] {self.model_id}...", flush=True)
        local_dir = self._verify_and_repair_cache(self.model_id, token)

        print("[2/4] Ładowanie tokenizera i pre-flight chat_template...", flush=True)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
        except Exception:
            proc = AutoProcessor.from_pretrained(local_dir, local_files_only=True)
            self.tokenizer = getattr(proc, "tokenizer", proc)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        probe = self.render_prompt([{"role": "user", "content": "ping"}], enable_thinking=False)
        if not probe or len(probe.strip()) < 4:
            raise RuntimeError("Pre-flight FAILED: pusty chat_template!")

        print("[3/4] Ładowanie NF4 bez mmap (use_kernels=False, dtype=bfloat16)...", flush=True)
        load_kw = dict(device_map={"": 0}, dtype=torch.bfloat16, low_cpu_mem_usage=True, use_kernels=False, local_files_only=True)
        try:
            base = AutoModelForImageTextToText.from_pretrained(local_dir, **load_kw)
        except TypeError:
            load_kw.pop("use_kernels", None)
            try:
                base = AutoModelForImageTextToText.from_pretrained(local_dir, **load_kw)
            except Exception:
                base = AutoModelForCausalLM.from_pretrained(local_dir, **load_kw)
        except Exception:
            base = AutoModelForCausalLM.from_pretrained(local_dir, **load_kw)

        base.config.use_cache = True
        for p in base.parameters():
            p.requires_grad = False

        lrx = "|".join(str(l) for l in HYBRID_LAYERS)
        mlp_rx = rf".*language_model\.layers\.({lrx})\.mlp\.(gate_proj|up_proj|down_proj)$"
        cfg = LoraConfig(
            r=HYBRID_RANK, lora_alpha=HYBRID_ALPHA, lora_dropout=0.0,
            bias="none", target_modules=mlp_rx, task_type="CAUSAL_LM",
        )
        self.model = get_peft_model(base, cfg, adapter_name="ttt_hybrid")
        self.model.set_adapter("ttt_hybrid")
        sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model, adapter_name="ttt_hybrid").items()}
        self._zero_state = sd
        n_params = sum(v.numel() for v in sd.values())
        print(f"[ADAPTER] ttt_hybrid (10L MLP r={HYBRID_RANK}): {n_params:,} parametrów (~{n_params * 2 / 1024**2:.2f} MB bf16)", flush=True)

        self._base_scalings = []
        for m in self.model.modules():
            if hasattr(m, "scaling") and isinstance(m.scaling, dict) and "ttt_hybrid" in m.scaling:
                self._base_scalings.append((m, float(m.scaling["ttt_hybrid"])))

    def _set_scale(self, factor: float):
        for m, base_val in self._base_scalings:
            m.scaling["ttt_hybrid"] = base_val * factor

    def render_prompt(self, messages: List[Dict[str, Any]], enable_thinking: bool) -> str:
        clean_msgs = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                content = "\n".join(parts)
            clean_msgs.append({"role": role, "content": str(content)})
        try:
            return self.tokenizer.apply_chat_template(
                clean_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                clean_msgs, tokenize=False, add_generation_prompt=True
            )

    @torch.no_grad()
    def _cache_control_baseline(self):
        print(f"[4/4] Kalibracja Bramki Dryfu KL ({len(CONTROL_SENTENCES)} zdań kontrolnych PL/EN + format)...", flush=True)
        self.control_inputs = []
        self.control_base_logprobs = []
        self.model.eval()
        with self.model.disable_adapter():
            for s_txt in CONTROL_SENTENCES:
                enc = self.tokenizer(s_txt, return_tensors="pt").to("cuda")
                out = self.model(**enc, use_cache=False)
                lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1).cpu()
                self.control_inputs.append(enc)
                self.control_base_logprobs.append(lp)

    @torch.no_grad()
    def measure_kl_stats_unlocked(self) -> Tuple[float, float, float]:
        self.model.eval()
        self._set_scale(1.0)
        all_kls = []
        for enc, base_lp in zip(self.control_inputs, self.control_base_logprobs):
            out = self.model(**enc, use_cache=False)
            cur_lp = F.log_softmax(out.logits[0, :-1, :].float(), dim=-1).cpu()
            kl_tok = torch.sum(base_lp.exp() * (base_lp - cur_lp), dim=-1).clamp_min(0.0)
            all_kls.append(kl_tok)
        cat = torch.cat(all_kls)
        mean_kl = float(cat.mean().item())
        p99_kl = float(torch.quantile(cat, 0.99).item())
        max_kl = float(cat.max().item())
        self.state.last_kl = round(mean_kl, 4)
        self.state.last_p99_kl = round(p99_kl, 4)
        return mean_kl, p99_kl, max_kl

    @torch.no_grad()
    def measure_kl_unlocked(self) -> float:
        mean_kl, _, _ = self.measure_kl_stats_unlocked()
        return mean_kl

    # -----------------------------------------------------------------
    # TRWAŁOŚĆ NA DYSKU (BEZPIECZNA DLA GEESEFS)
    # -----------------------------------------------------------------
    def _load_persisted_state(self):
        self.ledger = []
        if self.ledger_path.exists():
            try:
                self.ledger = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                print(f"[STATE] Wczytano rejestr pamięci: {len(self.ledger)} wpisów z {self.ledger_path}", flush=True)
            except Exception as e:
                print(f"[STATE] Ostrzeżenie przy wczytywaniu rejestru: {e}", flush=True)
        if self.adapter_path.exists():
            try:
                sd = torch.load(self.adapter_path, map_location="cpu", weights_only=True)
                set_peft_model_state_dict(self.model, sd, adapter_name="ttt_hybrid")
                kl = self.measure_kl_unlocked()
                print(f"[STATE] Wczytano wagi adaptera ttt_hybrid ({self.adapter_path.name}, KL={kl:.4f})", flush=True)
            except Exception as e:
                print(f"[STATE] Ostrzeżenie przy wczytywaniu adaptera: {e}", flush=True)
        else:
            active_n = sum(1 for e in self.ledger if e.get("status") == "ACTIVE")
            self.state.last_kl = 0.0
            self.state.last_p99_kl = 0.0
            if active_n > 0:
                print(
                    f"[STATE] Brak jeszcze pliku wag {self.adapter_path.name} dla [{self.state.model_variant}] "
                    f"({self.ledger_path.name} ma {active_n} aktywnych wpisów -> kliknij [s], aby wypalić je pod ten model).",
                    flush=True,
                )

    def append_journal(self, title: str, body: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"## [{ts}] {title}\n{body.strip()}\n\n---\n\n"
        existing = self.journal_path.read_text(encoding="utf-8") if self.journal_path.exists() else "# Dziennik Pamięci TTT (RV Gateway)\n\n"
        safe_copy_save_bytes(self.journal_path, lambda fp: fp.write_text(existing + entry, encoding="utf-8"))

    def write_memory_snapshot_unlocked(self):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        active = sorted([e for e in self.ledger if e["status"] == "ACTIVE"], key=lambda x: (-float(x.get("weight", 1.0)), x["id"]))
        archived = [e for e in self.ledger if e["status"] != "ACTIVE"]
        lines = [
            "# Aktualny stan pamięci w wagach LoRA (`ttt_hybrid`)",
            f"- **Ostatnia aktualizacja:** {ts}",
            f"- **Aktywne wpisy w LoRA:** {len(active)} | **Zarchiwizowane / usunięte w Śnie:** {len(archived)} | **Ostatni dryf KL:** `{self.state.last_kl:.4f}`",
            "",
            "## Aktywne wspomnienia (posortowane od najsilniejszych)",
            "",
        ]
        if not active:
            lines.append("_Pamięć jest obecnie pusta._")
        for e in active:
            lines.append(f"### `{e['id']}` — **{e['kind']}** | waga: `{e['weight']}` | powtórzeń: `{e.get('repeats', 1)}` | tura: `{e.get('turn', '-')}`")
            lines.append(f"- **Pytanie (cue):** {e['q']}")
            lines.append(f"- **Wiedza w wagach (A):** {e['a']}")
            if e.get("alt_q") and e.get("alt_a"):
                lines.append(f"- **Drugie ujęcie (parafraza Q):** {e['alt_q']}")
                lines.append(f"- **Drugie ujęcie (wzorzec A):** {e['alt_a']}")
            lines.append("")
        if archived:
            lines += ["## Historia usuniętych / odwołanych w Cyklu Snu", ""]
            for e in archived[-30:]:
                lines.append(f"- `{e['id']}` **[{e['status']}]** ({e['kind']}): {e['q']} → {e['a']}")
            lines.append("")
        safe_copy_save_bytes(self.memory_md_path, lambda fp: fp.write_text("\n".join(lines), encoding="utf-8"))

    def save_state_unlocked(self):
        safe_copy_save_bytes(
            self.ledger_path,
            lambda fp: fp.write_text(json.dumps(self.ledger, ensure_ascii=False, indent=2), encoding="utf-8"),
        )
        sd = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model, adapter_name="ttt_hybrid").items()}
        safe_copy_save_bytes(self.adapter_path, lambda fp: torch.save(sd, fp))
        self.write_memory_snapshot_unlocked()

    def reset_memory(self):
        with self.gpu_lock:
            self.ledger.clear()
            set_peft_model_state_dict(self.model, self._zero_state, adapter_name="ttt_hybrid")
            self.state.last_kl = 0.0
            self.save_state_unlocked()
            self.append_journal("RESET PAMIĘCI", "Ręczne wyzerowanie rejestru i wag adaptera `ttt_hybrid`.")
        print("[RESET] Pamięć TTT (rejestr + wagi ttt_hybrid) została wyzerowana.", flush=True)

    # -----------------------------------------------------------------
    # GENERACJA LIVE (NON-STREAM + STREAM SSE) Z SAMPLEREM I SKALĄ
    # -----------------------------------------------------------------
    def _build_gen_kwargs(self, max_tokens: int) -> Tuple[Dict[str, Any], RVServerSamplerProcessor]:
        proc = RVServerSamplerProcessor(self.state.sampler_preset, custom_temp=self.state.custom_fixed_temp)
        gen_kw = dict(
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            logits_processor=LogitsProcessorList([proc]),
            pad_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
        )
        return gen_kw, proc

    def _clean_output(self, text: str) -> str:
        if not self.state.enable_thinking:
            text = THOUGHT_RE.sub("", text)
        return text.replace("<|turn|>", "").strip()

    def _extract_last_user_msg(self, messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages):
            if m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, list):
                    c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
                return str(c).strip()
        return ""

    def _chunked_prefill_unlocked(
        self,
        input_ids: torch.Tensor,
        chunk_size: int = 2048,
        min_chunk_trigger: int = 8192,
        disable_adapter: bool = False,
        cancel_event: Optional[threading.Event] = None,
    ):
        """Dzieli wielkie prompty (>8192 tok) z pełną attention_mask/position_ids i przerywaniem po rozłączeniu klienta."""
        seq_len = int(input_ids.shape[1])
        if seq_len <= min_chunk_trigger:
            return None
        pkv = None
        end_pos = seq_len - 1
        bsz = input_ids.shape[0]
        dev = input_ids.device
        print(f"\n[CHUNKED PREFILL] Kontekst {seq_len} tok (> {min_chunk_trigger}) — paczki po {chunk_size} tok...", flush=True)
        for start in range(0, end_pos, chunk_size):
            if cancel_event is not None and cancel_event.is_set():
                pkv = None
                gc.collect()
                torch.cuda.empty_cache()
                return "CANCELLED"
            stop = min(start + chunk_size, end_pos)
            chunk = input_ids[:, start:stop]
            cache_pos = torch.arange(start, stop, device=dev, dtype=torch.long)
            pos_ids = cache_pos.unsqueeze(0).expand(bsz, -1)
            attn_mask = torch.ones((bsz, stop), device=dev, dtype=torch.long)
            kw = dict(
                input_ids=chunk,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                cache_position=cache_pos,
                past_key_values=pkv,
                use_cache=True,
                logits_to_keep=1,
            )
            if disable_adapter:
                with torch.inference_mode(), self.model.disable_adapter():
                    try:
                        out = self.model(**kw)
                    except TypeError:
                        kw.pop("logits_to_keep", None)
                        out = self.model(**kw)
            else:
                with torch.inference_mode():
                    try:
                        out = self.model(**kw)
                    except TypeError:
                        kw.pop("logits_to_keep", None)
                        out = self.model(**kw)
            pkv = out.past_key_values
            del out, chunk, cache_pos, pos_ids, attn_mask
            torch.cuda.empty_cache()
        return pkv

    def _check_input_limit_cpu(self, prompt: str) -> Tuple[Optional[Dict[str, torch.Tensor]], int, Optional[str]]:
        """Liczy tokeny na CPU (0 MB VRAM) przed dotknięciem GPU."""
        enc_cpu = self.tokenizer(prompt, return_tensors="pt")
        in_len = int(enc_cpu["input_ids"].shape[1])
        if in_len > MAX_INPUT_TOKENS:
            del enc_cpu
            msg = (
                f"[LIMIT KONTEKSTU] Wysłany dokument lub historia rozmowy ma {in_len} tokenów, "
                f"a bezpieczny limit pamięci karty (VRAM) to {MAX_INPUT_TOKENS} tokenów. "
                f"Podziel proszę dokument na mniejsze części lub skróć historię czatu i wyślij ponownie — serwer działa dalej normalnie."
            )
            print(f"\n[LIMIT KONTEKSTU] Odrzucono na CPU: {in_len} tok > limit {MAX_INPUT_TOKENS} tok (VRAM nietknięty).", flush=True)
            return None, in_len, msg
        return enc_cpu, in_len, None

    @staticmethod
    def _is_oom_error(exc: Exception) -> bool:
        return isinstance(exc, torch.cuda.OutOfMemoryError) or ("out of memory" in str(exc).lower())

    def generate_chat_sync(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        allow_learn: Optional[bool] = None,
        activity_tag: str = "",
    ) -> Dict[str, Any]:
        prompt = self.render_prompt(messages, enable_thinking=self.state.enable_thinking)
        enc_cpu, in_len, limit_msg = self._check_input_limit_cpu(prompt)
        if limit_msg is not None:
            return {"text": limit_msg, "prompt_tokens": in_len, "completion_tokens": 0}

        print(
            f"\n[REQ START SYNC] in={in_len} tok | Mode={self.state.mode} | run={'busy' if self.state.run_busy else 'idle'} | gpu_busy={self.gpu_lock.locked()}",
            flush=True,
        )

        gen_kw, proc = self._build_gen_kwargs(max_tokens)
        mode = self.state.mode
        enc = None
        pkv = None
        out = None
        used_scale = 0.0
        vram_gb = 0.0
        oom_msg: Optional[str] = None
        reply = ""
        n_out = 0
        dt = 1e-4

        self.live_waiting += 1
        try:
            with self.gpu_lock:
                try:
                    enc = {k: v.to("cuda") for k, v in enc_cpu.items()}
                    enc_cpu = None
                    self.model.eval()
                    t0 = time.perf_counter()
                    if mode == "BASELINE":
                        used_scale = 0.0
                        with torch.inference_mode(), self.model.disable_adapter():
                            pkv = self._chunked_prefill_unlocked(enc["input_ids"], chunk_size=2048, disable_adapter=True)
                            if pkv is not None:
                                gen_kw["past_key_values"] = pkv
                            out = self.model.generate(**enc, **gen_kw)
                    else:
                        used_scale = self.state.rv_scale
                        self._set_scale(used_scale)
                        with torch.inference_mode():
                            pkv = self._chunked_prefill_unlocked(enc["input_ids"], chunk_size=2048, disable_adapter=False)
                            if pkv is not None:
                                gen_kw["past_key_values"] = pkv
                            out = self.model.generate(**enc, **gen_kw)
                    dt = max(1e-4, time.perf_counter() - t0)
                    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
                    new_ids = out[0][in_len:].detach().cpu()
                    n_out = int(new_ids.shape[0])
                    reply = self._clean_output(self.tokenizer.decode(new_ids, skip_special_tokens=True))
                except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                    if not self._is_oom_error(e):
                        raise
                    oom_msg = (
                        f"[BŁĄD VRAM / OOM] Zabrakło pamięci karty graficznej podczas przetwarzania zapytania ({in_len} tokenów). "
                        f"Pamięć GPU została automatycznie oczyszczona i serwer działa dalej — wyślij dokument w mniejszej części lub wyczyść historię czatu."
                    )
                    print(f"\n[OOM BEZPIECZNIK] Brak pamięci VRAM przy {in_len} tok — czyszczenie GPU, serwer działa dalej.", flush=True)
                finally:
                    gen_kw.pop("past_key_values", None)
                    enc_cpu = None
                    enc = None
                    pkv = None
                    out = None
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            self.live_waiting = max(0, self.live_waiting - 1)

        if oom_msg is not None:
            return {"text": oom_msg, "prompt_tokens": in_len, "completion_tokens": 0}

        avg_t = sum(proc.temps_log) / max(1, len(proc.temps_log))
        tps = n_out / dt
        print(
            f"\n[PORT 8000] Mode={mode} (scale={used_scale:.2f}) | Thinking={'ON' if self.state.enable_thinking else 'OFF'} | "
            f"Sampler={self.state.sampler_preset} (avg_T={avg_t:.2f}) | in={in_len} tok | out={n_out} tok ({tps:.1f} tok/s) | VRAM={vram_gb:.1f}GB",
            flush=True,
        )

        self.last_reply_ts = time.time()
        should_learn = (mode == "AUTO") if allow_learn is None else bool(allow_learn)
        if should_learn and mode != "BASELINE":
            u_txt = self._extract_last_user_msg(messages)
            if u_txt and reply:
                self.learn_queue.put((u_txt, reply, activity_tag))

        return {"text": reply, "prompt_tokens": in_len, "completion_tokens": n_out}

    def generate_chat_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        model_name: str = "gemma-4-31B-rv-core40",
        allow_learn: Optional[bool] = None,
        activity_tag: str = "",
    ):
        prompt = self.render_prompt(messages, enable_thinking=self.state.enable_thinking)
        cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        enc_cpu, in_len, limit_msg = self._check_input_limit_cpu(prompt)
        if limit_msg is not None:
            for delta, fin in [({"role": "assistant", "content": ""}, None), ({"content": limit_msg}, None), ({}, "stop")]:
                payload = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": fin}],
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            return

        print(
            f"\n[REQ START STREAM] in={in_len} tok | Mode={self.state.mode} | run={'busy' if self.state.run_busy else 'idle'} | gpu_busy={self.gpu_lock.locked()}",
            flush=True,
        )

        cancel_event = threading.Event()
        gen_kw, proc = self._build_gen_kwargs(max_tokens)
        gen_kw["stopping_criteria"] = StoppingCriteriaList([_CancelStoppingCriteria(cancel_event)])
        mode = self.state.mode
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=5.0)
        gen_kw["streamer"] = streamer
        err_box: List[Optional[str]] = [None]
        oom_box: List[Optional[str]] = [None]
        stats: Dict[str, Any] = {"dt": 0.0, "scale": 0.0, "in_len": in_len, "vram_gb": 0.0}
        enc_holder: List[Optional[Dict[str, torch.Tensor]]] = [enc_cpu]

        def _run_gen():
            enc = None
            pkv = None
            self.live_waiting += 1
            try:
                if cancel_event.is_set():
                    streamer.end()
                    return
                with self.gpu_lock:
                    try:
                        if cancel_event.is_set():
                            print("[STREAM ANULOWANY] Klient rozłączył się w kolejce do GPU — pominięto.", flush=True)
                            streamer.end()
                            return
                        enc = {k: v.to("cuda") for k, v in enc_holder[0].items()}
                        enc_holder[0] = None
                        self.model.eval()
                        t0 = time.perf_counter()
                        if mode == "BASELINE":
                            stats["scale"] = 0.0
                            with torch.inference_mode(), self.model.disable_adapter():
                                pkv = self._chunked_prefill_unlocked(
                                    enc["input_ids"], chunk_size=2048, disable_adapter=True, cancel_event=cancel_event
                                )
                                if pkv == "CANCELLED" or cancel_event.is_set():
                                    print("[STREAM ANULOWANY] Przerwano prefill po rozłączeniu klienta — GPU zwolnione.", flush=True)
                                    streamer.end()
                                    return
                                if pkv is not None:
                                    gen_kw["past_key_values"] = pkv
                                self.model.generate(**enc, **gen_kw)
                        else:
                            sc = self.state.rv_scale
                            stats["scale"] = sc
                            self._set_scale(sc)
                            with torch.inference_mode():
                                pkv = self._chunked_prefill_unlocked(
                                    enc["input_ids"], chunk_size=2048, disable_adapter=False, cancel_event=cancel_event
                                )
                                if pkv == "CANCELLED" or cancel_event.is_set():
                                    print("[STREAM ANULOWANY] Przerwano prefill po rozłączeniu klienta — GPU zwolnione.", flush=True)
                                    streamer.end()
                                    return
                                if pkv is not None:
                                    gen_kw["past_key_values"] = pkv
                                self.model.generate(**enc, **gen_kw)
                        stats["dt"] = max(1e-4, time.perf_counter() - t0)
                        stats["vram_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
                        if cancel_event.is_set():
                            print("[STREAM ANULOWANY] Przerwano generację po rozłączeniu klienta — GPU zwolnione.", flush=True)
                    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                        if not self._is_oom_error(e):
                            raise
                        oom_box[0] = (
                            f"[BŁĄD VRAM / OOM] Zabrakło pamięci karty graficznej podczas przetwarzania zapytania ({in_len} tokenów). "
                            f"Pamięć GPU została automatycznie oczyszczona i serwer działa dalej — wyślij dokument w mniejszej części lub wyczyść historię czatu."
                        )
                        print(f"\n[OOM BEZPIECZNIK STREAM] Brak pamięci VRAM przy {in_len} tok — czyszczenie GPU, serwer działa dalej.", flush=True)
                        streamer.end()
                    finally:
                        gen_kw.pop("past_key_values", None)
                        enc_holder[0] = None
                        enc = None
                        pkv = None
                        gc.collect()
                        torch.cuda.empty_cache()
            except Exception as e:
                err_box[0] = f"{type(e).__name__}: {e}"
                streamer.end()
            finally:
                self.live_waiting = max(0, self.live_waiting - 1)

        t = threading.Thread(target=_run_gen, daemon=True)
        t.start()

        finished_ok = False
        chunks_acc = []
        try:
            init_payload = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(init_payload, ensure_ascii=False)}\n\n"

            while True:
                try:
                    piece = next(streamer)
                except queue.Empty:
                    if not t.is_alive():
                        break
                    ka_payload = {
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(ka_payload, ensure_ascii=False)}\n\n"
                    continue
                except StopIteration:
                    break
                piece = piece.replace("<|turn|>", "")
                if not piece:
                    continue
                chunks_acc.append(piece)
                payload = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            t.join()
            if oom_box[0] is not None:
                prefix = "\n\n" if chunks_acc else ""
                oom_payload = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {"content": prefix + oom_box[0]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(oom_payload, ensure_ascii=False)}\n\n"
            elif err_box[0] is not None:
                print(f"[BŁĄD STREAM] {err_box[0]}", flush=True)

            end_payload = {
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(end_payload)}\n\n"
            yield "data: [DONE]\n\n"
            finished_ok = True
        finally:
            if not finished_ok:
                cancel_event.set()

        if oom_box[0] is not None or err_box[0] is not None or cancel_event.is_set():
            return

        full_reply = self._clean_output("".join(chunks_acc))
        n_out = len(proc.temps_log)
        avg_t = sum(proc.temps_log) / max(1, n_out)
        tps = n_out / max(1e-4, stats["dt"])
        print(
            f"\n[PORT 8000 STREAM] Mode={mode} (scale={stats['scale']:.2f}) | Thinking={'ON' if self.state.enable_thinking else 'OFF'} | "
            f"Sampler={self.state.sampler_preset} (avg_T={avg_t:.2f}) | in={stats['in_len']} tok | out={n_out} tok ({tps:.1f} tok/s) | VRAM={stats['vram_gb']:.1f}GB",
            flush=True,
        )

        self.last_reply_ts = time.time()
        should_learn = (mode == "AUTO") if allow_learn is None else bool(allow_learn)
        if should_learn and mode != "BASELINE":
            u_txt = self._extract_last_user_msg(messages)
            if u_txt and full_reply:
                self.learn_queue.put((u_txt, full_reply, activity_tag))

    # -----------------------------------------------------------------
    # SZYBKI DESTYLATOR (1 PRZEBIEG NA PARĘ USER+AI, ~5-7s) + CD BURN
    # -----------------------------------------------------------------
    @torch.no_grad()
    def _gen_base_greedy_unlocked(self, prompt_text: str, max_new_tokens: int = 240) -> str:
        prompt = self.render_prompt([{"role": "user", "content": prompt_text}], enable_thinking=False)
        enc = self.tokenizer(prompt, return_tensors="pt").to("cuda")
        in_len = int(enc["input_ids"].shape[1])
        self.model.eval()
        with self.model.disable_adapter():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id, use_cache=True,
            )
        txt = self.tokenizer.decode(out[0][in_len:].detach().cpu(), skip_special_tokens=True)
        del enc, out
        torch.cuda.empty_cache()
        return THOUGHT_RE.sub("", txt).strip()

    def _content_tokens(self, text: str) -> set:
        toks = re.findall(r"[a-z0-9][a-z0-9_\-\.=]{2,}", text.lower())
        return {t for t in toks if t not in STOPWORDS}

    def _distill_exchange_unlocked(self, user_txt: str, asst_txt: str) -> List[Dict[str, Any]]:
        prompt = (
            "Analyze this conversation exchange (USER + ASSISTANT) for lasting memory value.\n"
            "Classify strictly as:\n"
            "- 'SMIEC': small talk, chitchat, filler, acknowledgments, raw blind Remote Viewing touches/sensory guesses (TOUCH 1-3, Echo-Dot, AOL impressions), one-off descriptions of a single past RV target after reveal (e.g. 'target 1234 was a bridge'), or repeated boilerplate session-start templates.\n"
            "- 'WAZNE': lasting factual/technical knowledge, concepts, calibration insights (general lessons about perception/biases that apply to FUTURE sessions), or user preferences.\n"
            "- 'ZASADA': explicit operational/behavioral rules, protocol updates, or revocations of previous rules.\n"
            "STRICT RULES:\n"
            "1. If 'SMIEC' or uncertain, return {\"importance\": \"SMIEC\", \"kind\": \"NONE\", \"pairs\": []}. Prefer rejecting noise over saving junk.\n"
            "2. PAYLOAD-IN-ANSWER: Put ALL concrete specifics (names, numbers, parameters, rules, lessons) explicitly inside 'a'. Keep 'q' as a general topic cue.\n"
            "3. Extract 1 to 2 concise Question -> Answer pairs. For 'BEHAVIOR', make 'a' a complete natural demonstration with ZERO bracketed placeholders like '[Proposal 1]'.\n"
            "Return ONLY valid JSON: {\"importance\": \"SMIEC|WAZNE|ZASADA\", \"kind\": \"NONE|FACT|BEHAVIOR\", \"pairs\": [{\"q\": \"...\", \"a\": \"...\"}]}\n\n"
            f"USER:\n{user_txt[:1000]}\n\nASSISTANT:\n{asst_txt[:1000]}"
        )
        raw = self._gen_base_greedy_unlocked(prompt, max_new_tokens=260)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except Exception:
            return []
        imp = str(data.get("importance", "SMIEC")).upper().strip()
        if imp == "SMIEC":
            return []
        kind = str(data.get("kind", "FACT")).upper().strip()
        src = f"USER: {user_txt[:700]}\nASSISTANT: {asst_txt[:700]}"
        res = []
        for p in (data.get("pairs") or [])[:2]:
            q = str(p.get("q", "")).strip()
            a = str(p.get("a", "")).strip()
            if len(q) >= 8 and len(a) >= 8:
                res.append({
                    "q": q, "a": a, "source_text": src,
                    "weight": 1.0, "repeats": 1, "importance": imp, "kind": kind,
                })
        return res

    def _add_with_repetition_boost(self, new_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        self.state.turn_counter += 1
        tag = f"T{self.state.turn_counter:04d}"
        added = []
        for it in new_items:
            new_toks = self._content_tokens(it["q"] + " " + it["a"])
            matched_old = False
            for old in self.ledger:
                if old["status"] != "ACTIVE" or old.get("turn") == tag:
                    continue
                old_toks = self._content_tokens(old["q"] + " " + old["a"])
                if old_toks and new_toks:
                    overlap = len(new_toks & old_toks) / max(1, min(len(new_toks), len(old_toks)))
                    if overlap >= 0.35:
                        old["repeats"] = old.get("repeats", 1) + 1
                        old["weight"] = round(min(3.0, old["weight"] + 0.75), 2)
                        matched_old = True
            if matched_old:
                it["repeats"] = 2
                it["weight"] = 1.75
            entry = {"id": f"m{len(self.ledger)+1:03d}", "turn": tag, "status": "ACTIVE", **it}
            self.ledger.append(entry)
            added.append(entry)
        return added

    def _encode_qa_assistant_only(self, q: str, a: str) -> Optional[Tuple[torch.Tensor, torch.Tensor, int]]:
        pref = self.render_prompt([{"role": "user", "content": q}], enable_thinking=False)
        full = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            tokenize=False, add_generation_prompt=False,
        )
        pref_ids = self.tokenizer(pref, add_special_tokens=False)["input_ids"]
        full_ids = self.tokenizer(full, add_special_tokens=False)["input_ids"]
        if len(full_ids) <= len(pref_ids) + 2 or len(pref_ids) < 1:
            return None
        full_ids = full_ids[:512]
        mask_len = min(len(pref_ids), len(full_ids) - 2)
        if mask_len < 1:
            return None
        labels = [-100] * mask_len + full_ids[mask_len:]
        return (
            torch.tensor([full_ids], dtype=torch.long, device="cuda"),
            torch.tensor([labels], dtype=torch.long, device="cuda"),
            mask_len,
        )

    @torch.no_grad()
    def _build_teacher_targets_unlocked(self, items: List[Dict[str, Any]], top_k_vocab: int = 64) -> List[Dict[str, Any]]:
        self.model.eval()
        pack = []
        with self.model.disable_adapter():
            for it in items:
                base_w = float(it.get("weight", 1.0))
                ctx_txt = it.get("source_text") or f"{it['q']} -> {it['a']}"
                alt_q = str(it.get("alt_q") or "").strip()
                alt_a = str(it.get("alt_a") or "").strip()
                has_alt = (len(alt_q) >= 8 and len(alt_a) >= 8 and alt_a.lower() != str(it["a"]).strip().lower())
                variants = [(it["q"], it["a"], base_w * 0.6 if has_alt else base_w)]
                if has_alt:
                    variants.append((alt_q, alt_a, base_w * 0.4))

                for vq, va, vw in variants:
                    s_enc = self._encode_qa_assistant_only(vq, va)
                    if s_enc is None:
                        continue
                    s_inp, s_lbl, s_mask = s_enc
                    s_ans_len = int(s_inp.shape[1]) - s_mask
                    t_user = f"Use the following exact reference information:\n---\n{ctx_txt}\n---\n\n{vq}"
                    t_pref = self.render_prompt([{"role": "user", "content": t_user}], enable_thinking=False)
                    t_full = self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": t_user}, {"role": "assistant", "content": va}],
                        tokenize=False, add_generation_prompt=False,
                    )
                    t_pref_ids = self.tokenizer(t_pref, add_special_tokens=False)["input_ids"]
                    t_full_ids = self.tokenizer(t_full, add_special_tokens=False)["input_ids"]
                    t_mask = len(t_pref_ids)
                    t_ans_len = len(t_full_ids) - t_mask
                    if t_mask < 1 or t_ans_len < 2 or len(t_full_ids) > 1536:
                        continue
                    L_ans = min(s_ans_len, t_ans_len)
                    t_inp = torch.tensor([t_full_ids], dtype=torch.long, device="cuda")
                    t_out = self.model(input_ids=t_inp, use_cache=False)
                    t_ans_logits = t_out.logits[0, t_mask - 1 : t_mask - 1 + L_ans, :].float()
                    t_lse = torch.logsumexp(t_ans_logits, dim=-1, keepdim=True)
                    top_vals, top_idx = torch.topk(t_ans_logits, k=top_k_vocab, dim=-1)
                    t_log_p_exact = (top_vals - t_lse).cpu()
                    pack.append({
                        "s_inp": s_inp, "s_lbl": s_lbl, "s_mask": s_mask, "L_ans": L_ans,
                        "top_idx": top_idx.cpu(), "t_log_p": t_log_p_exact,
                        "weight": vw,
                    })
        torch.cuda.empty_cache()
        return pack

    def _load_anchor_texts(self) -> List[str]:
        anchors_file = GATEWAY_DIR / "kl_anchors.json"
        if anchors_file.exists():
            try:
                data = json.loads(anchors_file.read_text(encoding="utf-8"))
                arr = data.get("anchors") if isinstance(data, dict) else data
                cleaned = [str(x).strip() for x in (arr or []) if len(str(x).strip()) >= 12]
                if len(cleaned) >= 4:
                    return cleaned
            except Exception as e:
                print(f"[ANCHORS] Ostrzeżenie przy wczytywaniu {anchors_file.name}: {e} (używam fallbacku)", flush=True)
        return list(ANCHOR_TRAIN_TEXTS)

    @torch.no_grad()
    def _ensure_anchor_pack_unlocked(self):
        if getattr(self, "_anchor_pack", None) is not None:
            return self._anchor_pack
        texts = self._load_anchor_texts()
        pack = []
        self.model.eval()
        with self.model.disable_adapter():
            for txt in texts:
                enc = self.tokenizer(txt, return_tensors="pt").to("cuda")
                out = self.model(**enc, use_cache=False)
                logits = out.logits[0, :-1, :].float()
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                top_v, top_i = torch.topk(logits, k=64, dim=-1)
                pack.append({
                    "enc": enc,
                    "top_idx": top_i.cpu(),
                    "b_log_p": (top_v - lse).cpu(),
                })
        self._anchor_pack = pack
        print(f"[ANCHORS] Skalibrowano pulę {len(pack)} kotwic KL (losowanie {ANCHOR_BATCH_SIZE}/krok).", flush=True)
        torch.cuda.empty_cache()
        return pack

    def _run_cd_attempt_unlocked(
        self,
        pack: List[Dict[str, Any]],
        anchor_pack: List[Dict[str, Any]],
        max_steps: int,
        lr: float,
        eff_anchor_w: float,
        target_avg_ce: float,
    ) -> Tuple[float, float, int]:
        total_w = sum(ex["weight"] for ex in pack)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        self.model.train()

        loss_first, loss_last, steps_done = 0.0, 0.0, 0
        for st in range(1, max_steps + 1):
            opt.zero_grad(set_to_none=True)
            acc_loss, acc_ce = 0.0, 0.0
            for ex in pack:
                out = self.model(input_ids=ex["s_inp"], labels=ex["s_lbl"], use_cache=False)
                ce = out.loss
                ce_val = float(ce.item())
                s_mask, L_ans = ex["s_mask"], ex["L_ans"]
                s_ans_logits = out.logits[0, s_mask - 1 : s_mask - 1 + L_ans, :].float()
                s_log_p_top = F.log_softmax(s_ans_logits, dim=-1).gather(-1, ex["top_idx"].to("cuda"))
                t_log_p = ex["t_log_p"].to("cuda")
                p_k = t_log_p.exp()
                q_k = s_log_p_top.exp()
                p_other = (1.0 - p_k.sum(dim=-1)).clamp(min=0.0, max=1.0)
                q_other = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-7, max=1.0)
                kl_top = (p_k * (t_log_p - s_log_p_top)).sum(dim=-1)
                kl_other = torch.where(
                    p_other > 1e-7,
                    p_other * (p_other.clamp(min=1e-7).log() - q_other.log()),
                    torch.zeros_like(p_other),
                )
                kl_distill = (kl_top + kl_other).mean()
                comb = kl_distill + CD_CE_ALPHA * ce
                w_norm = ex["weight"] / total_w
                (comb * w_norm).backward()
                acc_loss += float(comb.item()) * w_norm
                acc_ce += ce_val * w_norm

            if eff_anchor_w > 0.0 and anchor_pack:
                k_samp = min(ANCHOR_BATCH_SIZE, len(anchor_pack))
                batch_anchors = random.sample(anchor_pack, k_samp) if len(anchor_pack) > k_samp else anchor_pack
                aw_each = eff_anchor_w / len(batch_anchors)
                for ax in batch_anchors:
                    a_out = self.model(**ax["enc"], use_cache=False)
                    a_logits = a_out.logits[0, :-1, :].float()
                    q_lp = F.log_softmax(a_logits, dim=-1).gather(-1, ax["top_idx"].to("cuda"))
                    b_lp = ax["b_log_p"].to("cuda")
                    pk = b_lp.exp()
                    qk = q_lp.exp()
                    po = (1.0 - pk.sum(dim=-1)).clamp(min=0.0, max=1.0)
                    qo = (1.0 - qk.sum(dim=-1)).clamp(min=1e-7, max=1.0)
                    k_top = (pk * (b_lp - q_lp)).sum(dim=-1)
                    k_oth = torch.where(
                        po > 1e-7,
                        po * (po.clamp(min=1e-7).log() - qo.log()),
                        torch.zeros_like(po),
                    )
                    ((k_top + k_oth).mean() * aw_each).backward()

            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step()
            if st == 1:
                loss_first = acc_loss
            loss_last = acc_loss
            steps_done = st
            if acc_ce < target_avg_ce:
                break

        del opt
        self.model.eval()
        torch.cuda.empty_cache()
        return loss_first, loss_last, steps_done

    def _burn_cd_unlocked(self, items: List[Dict[str, Any]], max_steps: int, lr: float,
                          reset_before: bool, target_avg_ce: float = 0.42, target_max_ce: float = 0.65,
                          anchor_weight: Optional[float] = None) -> Dict[str, Any]:
        if not items:
            return {
                "burned": 0, "steps": 0, "loss": "0->0",
                "kl": self.state.last_kl, "p99_kl": self.state.last_p99_kl,
                "retried": False, "rolled_back": False, "sec": 0.0,
            }
        t0 = time.time()
        eff_anchor_w = (0.35 if reset_before else 0.30) if anchor_weight is None else float(anchor_weight)
        anchor_pack = self._ensure_anchor_pack_unlocked() if eff_anchor_w > 0.0 else []

        self.model.set_adapter("ttt_hybrid")
        self._set_scale(1.0)
        for n, p in self.model.named_parameters():
            p.requires_grad = (".ttt_hybrid." in n)

        backup = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model, adapter_name="ttt_hybrid").items()}
        start_state = self._zero_state if reset_before else backup
        set_peft_model_state_dict(self.model, start_state, adapter_name="ttt_hybrid")

        pack = self._build_teacher_targets_unlocked(items, top_k_vocab=64)
        if not pack:
            return {
                "burned": 0, "steps": 0, "loss": "0->0",
                "kl": self.state.last_kl, "p99_kl": self.state.last_p99_kl,
                "retried": False, "rolled_back": False, "sec": 0.0,
            }

        # Próba 1 (standardowa)
        loss_first, loss_last, steps_done = self._run_cd_attempt_unlocked(
            pack, anchor_pack, max_steps=max_steps, lr=lr,
            eff_anchor_w=eff_anchor_w, target_avg_ce=target_avg_ce,
        )
        kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()
        failed_gate = (kl > KL_LIMIT) or (p99_kl > P99_KL_LIMIT)

        # Próba 2 (automatyczna samonaprawa z niższym LR i mocniejszą kotwicą)
        retried = False
        if failed_gate:
            retried = True
            retry_lr = lr * 0.60
            retry_aw = min(0.50, max(0.20, eff_anchor_w * 1.40))
            retry_ce = target_avg_ce + 0.08
            print(
                f"[BRAMKA KL] Przekroczono próg (MeanKL={kl:.4f}/{KL_LIMIT}, P99={p99_kl:.3f}/{P99_KL_LIMIT}) "
                f"-> automatyczna próba naprawcza (lr={retry_lr:.1e}, anchor_w={retry_aw:.2f})...",
                flush=True,
            )
            set_peft_model_state_dict(self.model, start_state, adapter_name="ttt_hybrid")
            loss_first, loss_last, steps_done = self._run_cd_attempt_unlocked(
                pack, anchor_pack, max_steps=max_steps, lr=retry_lr,
                eff_anchor_w=retry_aw, target_avg_ce=retry_ce,
            )
            kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()
            failed_gate = (kl > KL_LIMIT) or (p99_kl > P99_KL_LIMIT)

        # Ostateczny rollback tylko jeśli próba naprawcza również nie przeszła bramki
        rb = failed_gate
        if rb:
            print(
                f"[BRAMKA KL] Próba naprawcza nadal ponad progiem (MeanKL={kl:.4f}, P99={p99_kl:.3f}) -> rollback do bezpiecznej kopii.",
                flush=True,
            )
            set_peft_model_state_dict(self.model, backup, adapter_name="ttt_hybrid")
            kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()

        self.save_state_unlocked()

        return {
            "burned": len(pack), "steps": steps_done,
            "loss": f"{loss_first:.2f}->{loss_last:.2f}",
            "kl": round(kl, 4), "p99_kl": round(p99_kl, 4), "max_kl": round(max_kl, 2),
            "retried": retried, "rolled_back": rb, "sec": round(time.time() - t0, 2),
        }

    def _is_run_busy_effective(self) -> bool:
        if not self.state.run_busy:
            return False
        now = time.time()
        last_io = max(self.state.last_request_ts, getattr(self, "last_reply_ts", 0.0))
        if (now - last_io) >= self.state.run_busy_timeout_sec:
            self.state.run_busy = False
            print(
                f"\n[TTT-2] {self.state.run_busy_timeout_sec // 60} min ciszy — zdjęto awaryjnie stan BUSY (timeout).",
                flush=True,
            )
            return False
        return True

    def note_live_activity(self, run_busy: bool = False):
        self.state.last_request_ts = time.time()
        if run_busy and not self.state.run_busy:
            self.state.run_busy = True
            print("\n[TTT-2] Stan BUSY (automat Harnessa) — kolejka TTT czeka na sygnał IDLE.", flush=True)
        elif (not run_busy) and self.state.run_busy:
            self.state.run_busy = False
            print("\n[TTT-2] Stan IDLE (zapytanie ręczne) — kolejka TTT odblokowana.", flush=True)

    def set_run_idle(self, reason: str = "POST /v1/rv/idle"):
        was_busy = self.state.run_busy
        self.state.run_busy = False
        if was_busy:
            print(f"\n[TTT-2] Otrzymano sygnał IDLE ({reason}) — kolejka TTT ({self.learn_queue.qsize()}) odblokowana.", flush=True)

    def _wait_for_quiet_gpu(self):
        while True:
            now = time.time()
            busy_live = getattr(self, "live_waiting", 0) > 0
            recent_io = (now - max(self.state.last_request_ts, getattr(self, "last_reply_ts", 0.0))) < 6.0
            in_auto_run = self._is_run_busy_effective()
            if not busy_live and not recent_io and not in_auto_run:
                return
            time.sleep(0.5)

    def _background_learn_loop(self):
        while True:
            first = self.learn_queue.get()
            if first is None:
                break
            batch_items = [first]
            try:
                self._wait_for_quiet_gpu()
                # Zbierz wszystkie tury czekające po zakończeniu automatu w jedną paczkę
                while True:
                    try:
                        nxt = self.learn_queue.get_nowait()
                        if nxt is None:
                            return
                        batch_items.append(nxt)
                    except queue.Empty:
                        break

                if self.state.mode == "BASELINE" or self.state.sleeping:
                    continue

                self.is_learning = True
                all_added = []
                total_dt_d = 0.0
                last_tag_prefix = ""

                for item in batch_items:
                    if len(item) == 3:
                        u_txt, a_txt, act_tag = item
                    else:
                        u_txt, a_txt, act_tag = item[0], item[1], ""
                    tag_prefix = f"[{act_tag}] " if act_tag else ""
                    last_tag_prefix = tag_prefix or last_tag_prefix
                    self._wait_for_quiet_gpu()
                    t0 = time.time()
                    with self.gpu_lock:
                        pairs = self._distill_exchange_unlocked(u_txt, a_txt)
                    dt_d = round(time.time() - t0, 2)
                    total_dt_d += dt_d
                    if not pairs:
                        print(f"[TTT TŁO] Destylator ({dt_d}s): SMIEC — pominięto.", flush=True)
                        u_snip = u_txt.replace("\n", " ")[:120]
                        self.append_journal(f"{tag_prefix}ODRZUCONO (SMIEC)", f"- **Czas Destylatora:** `{dt_d}s`\n- **Fragment użytkownika:** `{u_snip}`")
                        continue
                    added = self._add_with_repetition_boost(pairs)
                    all_added.extend(added)

                if not all_added:
                    continue

                self.state.new_entries_since_sleep += len(all_added)
                self._wait_for_quiet_gpu()
                with self.gpu_lock:
                    res = self._burn_cd_unlocked(all_added, max_steps=4, lr=ONLINE_LR, reset_before=False)
                print(
                    f"[TTT TŁO] Destylator={round(total_dt_d, 2)}s | Zapisano {len(all_added)} wpis(ów) w {res['sec']}s "
                    f"(loss {res['loss']}, KL={res['kl']}, P99={res.get('p99_kl', 0)}, retry={res.get('retried', False)}, rollback={res['rolled_back']})",
                    flush=True,
                )
                j_lines = [
                    f"- **Destylator:** `{round(total_dt_d, 2)}s` | **Zapis CD:** `{res['sec']}s` | **Loss:** `{res['loss']}` | **KL:** `{res['kl']}` | **Rollback:** `{res['rolled_back']}`",
                ]
                for e in all_added:
                    j_lines.append(f"- **`{e['id']}` [{e['kind']}, w={e['weight']}, rep={e['repeats']}]**")
                    j_lines.append(f"  - **Q:** {e['q']}")
                    j_lines.append(f"  - **A:** {e['a']}")
                self.append_journal(f"{last_tag_prefix}ZAPISANO W PAMIĘCI ({len(all_added)} wpis/y)", "\n".join(j_lines))
            except Exception as e:
                print(f"[TTT TŁO BŁĄD] {e}", flush=True)
            finally:
                self.is_learning = False

    def _should_abort_autosleep(self, is_auto: bool) -> bool:
        if not is_auto:
            return False
        if self.live_waiting > 0 or self.state.switching or self.state.mode in ("RV", "BASELINE") or self._is_run_busy_effective():
            return True
        if not self.state.auto_sleep_enabled:
            return True
        return False

    def _auto_sleep_loop(self):
        while True:
            time.sleep(15)
            try:
                if not self.state.auto_sleep_enabled:
                    continue
                if self.state.sleeping or self.state.switching or self.is_learning or self.live_waiting > 0:
                    continue
                if self.state.mode in ("RV", "BASELINE"):
                    continue
                if not self.learn_queue.empty():
                    continue
                if self._is_run_busy_effective():
                    continue
                idle = time.time() - max(self.state.last_request_ts, getattr(self, "last_reply_ts", 0.0))
                if self.state.new_entries_since_sleep < self.state.auto_sleep_min_new:
                    continue
                if idle < self.state.auto_sleep_idle_sec:
                    continue
                print(
                    f"\n[AUTO-SEN] Warunki spełnione (nowych={self.state.new_entries_since_sleep}, cisza={int(idle)}s) — start w tle...",
                    flush=True,
                )
                self.run_sleep_cycle(is_auto=True)
            except Exception as e:
                print(f"[AUTO-SEN BŁĄD] {e}", flush=True)

    # -----------------------------------------------------------------
    # BEZPIECZNIK JSON Z PRECYZYJNĄ NAPRAWĄ + 4-ETAPOWA KONSOLIDACJA
    # -----------------------------------------------------------------
    _SLEEP_ARCHIVE_WARN = 70
    _SLEEP_ARCHIVE_HIGH = 85
    _SLEEP_TARGET_CAP = 100
    _ENTRY_SOFT_TOK = 280
    _ENTRY_RETRY_TOK = 320
    _ENTRY_HARD_TOK = 480

    def _count_qa_tokens(self, q: str, a: str) -> int:
        full = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": str(q).strip()}, {"role": "assistant", "content": str(a).strip()}],
            tokenize=False,
            add_generation_prompt=False,
        )
        return len(self.tokenizer(full, add_special_tokens=False)["input_ids"])

    def _check_entry_length(self, q: str, a: str, attempt_no: int, label: str) -> Tuple[bool, str, str]:
        n_tok = self._count_qa_tokens(q, a)
        n_words = len((str(q) + " " + str(a)).split())
        if n_tok <= self._ENTRY_SOFT_TOK:
            return True, "", ""
        if attempt_no >= 2 and n_tok <= self._ENTRY_RETRY_TOK:
            print(f"  [LIMIT DŁUGOŚCI - {label}] Zaakceptowano po skróceniu: {n_tok} tok (miękki limit {self._ENTRY_RETRY_TOK}).", flush=True)
            return True, "", ""
        if attempt_no >= 3 and n_tok <= self._ENTRY_HARD_TOK:
            print(f"  [LIMIT DŁUGOŚCI OSTRZEŻENIE - {label}] {n_tok} tok (>{self._ENTRY_RETRY_TOK}, ale <{self._ENTRY_HARD_TOK}) — zaakceptowano w ostatniej próbie.", flush=True)
            return True, "", ""
        over_tok = n_tok - self._ENTRY_SOFT_TOK
        over_pct = max(5, int(round(over_tok * 100.0 / max(1, n_tok))))
        err_msg = (
            f"Wpis (pytanie + odpowiedź) jest za długi: ma obecnie {n_tok} tokenów (~{n_words} słów), "
            f"a docelowy limit to {self._ENTRY_SOFT_TOK} tokenów (~185 słów) — przekroczenie o {over_tok} tokenów (~{over_pct}%)."
        )
        fix_hint = (
            f"Skróć tekst o ok. {over_pct}% (celuj w max ~185 słów / {self._ENTRY_SOFT_TOK} tokenów, "
            f"absolutny max {self._ENTRY_RETRY_TOK} tokenów). Usuń powtórzenia i ozdobniki, ale zachowaj wszystkie konkretne fakty i nazwy własne."
        )
        return False, err_msg, fix_hint

    def _format_ledger_compact(self, entries: List[Dict[str, Any]], max_a_len: int = 200) -> str:
        lines = []
        for e in entries:
            a_snip = str(e.get("a", "")).replace("\n", " ")[:max_a_len]
            q_snip = str(e.get("q", "")).replace("\n", " ")[:140]
            lines.append(
                f"- {e['id']} [{e.get('turn', '-')}, {e.get('kind', 'FACT')}, w={e.get('weight', 1.0)}, rep={e.get('repeats', 1)}]: "
                f"Q: {q_snip} | A: {a_snip}"
            )
        return "\n".join(lines)

    def _call_json_with_repair(
        self,
        base_prompt: str,
        validator_fn,
        max_new_tokens: int = 512,
        max_retries: int = 2,
        label: str = "JSON",
        is_auto: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        prompt = base_prompt
        last_err = ""
        for attempt in range(1, max_retries + 2):
            if self._should_abort_autosleep(is_auto):
                return None, "PREEMPTED", True
            with self.gpu_lock:
                if self._should_abort_autosleep(is_auto):
                    return None, "PREEMPTED", True
                raw = self._gen_base_greedy_unlocked(prompt, max_new_tokens=max_new_tokens)

            m = re.search(r"\{.*\}", raw, flags=re.S)
            if not m:
                if "{" in raw and "}" not in raw:
                    err_msg = f"Odpowiedź JSON została ucięta przy limicie {max_new_tokens} tokenów przed domknięciem klamry '}}' (za długi tekst)."
                    fix_hint = "Napisz znacznie zwięźlej (celuj w ~180 słów dla całej treści), aby cały obiekt JSON zmieścił się w limicie i domknął klamrą '}'."
                else:
                    err_msg = "W odpowiedzi brakuje poprawnego obiektu JSON otoczonego klamrami { ... }."
                    fix_hint = "Zwróć WYŁĄCZNIE sam obiekt JSON zaczynający się od '{' i kończący na '}', bez komentarzy i markdownu."
            else:
                chunk = m.group(0)
                try:
                    data = json.loads(chunk)
                    if not isinstance(data, dict):
                        err_msg = f"Oczekiwano obiektu JSON (dict), a otrzymano {type(data).__name__}."
                        fix_hint = "Zwróć pojedynczy obiekt JSON w klamrach { ... }."
                    else:
                        ok, v_err, v_fix = validator_fn(data)
                        if ok:
                            if attempt > 1:
                                print(f"  [NAPRAWA OK - {label}] Poprawiono w próbie {attempt}.", flush=True)
                            return data, None, False
                        err_msg, fix_hint = v_err, v_fix
                except json.JSONDecodeError as e:
                    lines = chunk.splitlines()
                    bad_line = lines[e.lineno - 1] if 1 <= e.lineno <= len(lines) else ""
                    err_msg = f"Błąd składni JSON: {e.msg} w linii {e.lineno}, kolumnie {e.colno} (fragment: {bad_line!r})."
                    fix_hint = (
                        "Sprawdź brakujące przecinki między polami, domknięcie cudzysłowów \"...\" "
                        "oraz czy wewnątrz tekstu nie ma nieuciekniętych cudzysłowów (użyj ' lub \\\" w środku). "
                        "Zwróć cały, poprawiony obiekt JSON od nowa."
                    )

            last_err = err_msg
            print(f"  [BEZPIECZNIK - {label}] Próba {attempt} nieudana: {err_msg}", flush=True)
            try:
                err_log = STATE_DIR / "sleep_json_errors.log"
                with err_log.open("a", encoding="utf-8") as f:
                    f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} | {label} | próba {attempt} ===\n")
                    f.write(f"BŁĄD: {err_msg}\nSUROWA ODPOWIEDŹ ({len(raw)} zn.):\n{raw}\n")
            except Exception:
                pass
            if attempt <= max_retries:
                prompt = (
                    f"{base_prompt}\n\n"
                    f"=== POPRZEDNIA ODPOWIEDŹ ZAWIERAŁA BŁĄD ===\n"
                    f"{raw[:1800]}\n\n"
                    f"DOKŁADNY BŁĄD: {err_msg}\n"
                    f"JAK NAPRAWIĆ: {fix_hint}\n"
                    f"Wygeneruj teraz WYŁĄCZNIE poprawiony, poprawny JSON:"
                )
        return None, last_err, False

    def _sleep_merge_groups(self, work_ledger: List[Dict[str, Any]], groups: List[List[str]], is_auto: bool) -> Tuple[List[str], List[str], bool]:
        active_map = {e["id"]: e for e in work_ledger if e["status"] == "ACTIVE"}
        merged_ids, created_ids = [], []
        for gi, m_ids in enumerate(groups, 1):
            items = [active_map[i] for i in m_ids if i in active_map and active_map[i]["status"] == "ACTIVE"]
            if len(items) < 2:
                continue
            block = "\n\n".join(
                f"WPIS {it['id']} ({it.get('kind', 'FACT')}, tura {it.get('turn', '-')}):\nQ: {it['q']}\nA: {it['a']}"
                for it in items
            )
            prompt = (
                f"ETAP 2B SNU — SCALENIE GRUPY {gi}/{len(groups)}.\n"
                "Połącz poniższe powtarzające się wpisy w JEDEN kompletny, czysty wpis (zachowaj wszystkie ważne szczegóły z nowszych doprecyzowań).\n"
                "ZASADY:\n"
                "1. 'q' i 'a': główne pytanie i pełna, konkretna odpowiedź (wszystkie detale i nazwy własne w 'a').\n"
                "2. Zachowaj oryginalny język wpisów (polski lub angielski).\n"
                "Zwróć WYŁĄCZNIE poprawny JSON: {\"kind\": \"FACT|BEHAVIOR\", \"q\": \"...\", \"a\": \"...\"}\n\n"
                + block
            )

            tries_2b = [0]

            def _val(d):
                tries_2b[0] += 1
                for k in ("q", "a"):
                    if len(str(d.get(k) or "").strip()) < 8:
                        return False, f"Pole '{k}' jest puste lub za krótkie (<8 znaków).", f"Wypełnij '{k}' pełnym zdaniem."
                return self._check_entry_length(d["q"], d["a"], tries_2b[0], f"Etap 2B: {m_ids}")

            data, err, aborted = self._call_json_with_repair(
                prompt, _val, max_new_tokens=560, label=f"Etap 2B: {m_ids}", is_auto=is_auto
            )
            if aborted:
                return merged_ids, created_ids, True
            if not data:
                print(f"  [ETAP 2B BŁĄD] Grupa {m_ids} pominięta: {err}", flush=True)
                continue

            kind = str(data.get("kind") or items[0].get("kind") or "FACT").upper().strip()
            if kind not in ("FACT", "BEHAVIOR"):
                kind = "FACT"
            max_w = max(float(it.get("weight", 1.0)) for it in items)
            tot_rep = sum(int(it.get("repeats", 1)) for it in items)
            new_w = round(min(2.0, max(1.25, max_w * 0.75 + 0.25)), 2)
            src_joined = "\n---\n".join(
                (it.get("source_text") or f"{it['q']} -> {it['a']}")[:500] for it in items
            )[:1200]
            for it in items:
                it["status"] = "MERGED"
                merged_ids.append(it["id"])
            new_id = f"m{len(work_ledger)+1:03d}"
            work_ledger.append({
                "id": new_id,
                "turn": f"S{self.state.turn_counter:04d}",
                "status": "ACTIVE",
                "q": str(data["q"]).strip(),
                "a": str(data["a"]).strip(),
                "alt_q": "",
                "alt_a": "",
                "source_text": src_joined,
                "weight": new_w,
                "repeats": tot_rep,
                "importance": "WAZNE",
                "kind": kind,
                "merged_from": [it["id"] for it in items],
            })
            created_ids.append(new_id)
            print(f"  [ETAP 2B OK] Scalono {[it['id'] for it in items]} -> {new_id} (w={new_w})", flush=True)
        return merged_ids, created_ids, False

    # -----------------------------------------------------------------
    # ETAP 5: WYPALANIE MINI-BATCH W PROFILU W4_MB08_Fast
    # -----------------------------------------------------------------
    def _run_minibatch_attempt_unlocked(
        self,
        pack: List[Dict[str, Any]],
        anchor_pack: List[Dict[str, Any]],
        batch_size: int,
        max_epochs: int,
        lr_start: float,
        lr_end: float,
        ce_alpha: float,
        eff_anchor_w: float,
        target_avg_ce: float,
        target_max_ce: float,
    ) -> Tuple[float, float, int, int, float, float]:
        n_chunks = max(1, math.ceil(len(pack) / batch_size))
        total_planned_steps = max(1, max_epochs * n_chunks)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr_start, weight_decay=0.01)
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_planned_steps, eta_min=lr_end)
            if lr_end < lr_start else None
        )
        self.model.train()

        loss_first, loss_last = 0.0, 0.0
        steps_done, epochs_done = 0, 0
        ep_avg_ce, ep_max_ce = 0.0, 0.0

        for ep in range(1, max_epochs + 1):
            epochs_done = ep
            order = list(pack)
            random.shuffle(order)
            chunks = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]

            ep_loss_sum, ep_ce_sum, ep_w_sum, ep_max_ce = 0.0, 0.0, 0.0, 0.0
            for ch in chunks:
                opt.zero_grad(set_to_none=True)
                ch_w_sum = sum(ex["weight"] for ex in ch)
                for ex in ch:
                    out = self.model(input_ids=ex["s_inp"], labels=ex["s_lbl"], use_cache=False)
                    ce = out.loss
                    ce_val = float(ce.item())
                    ep_max_ce = max(ep_max_ce, ce_val)
                    s_mask, L_ans = ex["s_mask"], ex["L_ans"]
                    s_ans_logits = out.logits[0, s_mask - 1 : s_mask - 1 + L_ans, :].float()
                    s_log_p_top = F.log_softmax(s_ans_logits, dim=-1).gather(-1, ex["top_idx"].to("cuda"))
                    t_log_p = ex["t_log_p"].to("cuda")
                    p_k = t_log_p.exp()
                    q_k = s_log_p_top.exp()
                    p_other = (1.0 - p_k.sum(dim=-1)).clamp(min=0.0, max=1.0)
                    q_other = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-7, max=1.0)
                    kl_top = (p_k * (t_log_p - s_log_p_top)).sum(dim=-1)
                    kl_other = torch.where(
                        p_other > 1e-7,
                        p_other * (p_other.clamp(min=1e-7).log() - q_other.log()),
                        torch.zeros_like(p_other),
                    )
                    comb = (kl_top + kl_other).mean() + ce_alpha * ce
                    (comb * (ex["weight"] / ch_w_sum)).backward()
                    ep_loss_sum += float(comb.item()) * ex["weight"]
                    ep_ce_sum += ce_val * ex["weight"]
                    ep_w_sum += ex["weight"]

                if eff_anchor_w > 0.0 and anchor_pack:
                    k_samp = min(ANCHOR_BATCH_SIZE, len(anchor_pack))
                    batch_anchors = random.sample(anchor_pack, k_samp) if len(anchor_pack) > k_samp else anchor_pack
                    aw_each = eff_anchor_w / len(batch_anchors)
                    for ax in batch_anchors:
                        a_out = self.model(**ax["enc"], use_cache=False)
                        a_logits = a_out.logits[0, :-1, :].float()
                        q_lp = F.log_softmax(a_logits, dim=-1).gather(-1, ax["top_idx"].to("cuda"))
                        b_lp = ax["b_log_p"].to("cuda")
                        pk = b_lp.exp()
                        qk = q_lp.exp()
                        po = (1.0 - pk.sum(dim=-1)).clamp(min=0.0, max=1.0)
                        qo = (1.0 - qk.sum(dim=-1)).clamp(min=1e-7, max=1.0)
                        k_top = (pk * (b_lp - q_lp)).sum(dim=-1)
                        k_oth = torch.where(
                            po > 1e-7,
                            po * (po.clamp(min=1e-7).log() - qo.log()),
                            torch.zeros_like(po),
                        )
                        ((k_top + k_oth).mean() * aw_each).backward()

                torch.nn.utils.clip_grad_norm_(params, 0.5)
                opt.step()
                if sched is not None:
                    sched.step()
                steps_done += 1

            ep_loss = ep_loss_sum / max(1e-9, ep_w_sum)
            ep_avg_ce = ep_ce_sum / max(1e-9, ep_w_sum)
            if ep == 1:
                loss_first = ep_loss
            loss_last = ep_loss
            if ep == 1 or ep % 4 == 0 or (ep_avg_ce < target_avg_ce and ep_max_ce < target_max_ce):
                print(
                    f"  [SEN MB Ep {ep:02d}/{max_epochs} | kroki={steps_done}] avg_ce={ep_avg_ce:.3f} | max_ce={ep_max_ce:.3f}",
                    flush=True,
                )
            if ep_avg_ce < target_avg_ce and ep_max_ce < target_max_ce:
                break

        del opt, sched
        self.model.eval()
        torch.cuda.empty_cache()
        return loss_first, loss_last, epochs_done, steps_done, ep_avg_ce, ep_max_ce

    def _burn_sleep_minibatch_unlocked(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {
                "burned": 0, "epochs": 0, "steps": 0, "loss": "0->0",
                "kl": self.state.last_kl, "p99_kl": self.state.last_p99_kl,
                "retried": False, "rolled_back": False, "sec": 0.0,
            }
        t0 = time.time()
        anchor_pack = self._ensure_anchor_pack_unlocked()
        self.model.set_adapter("ttt_hybrid")
        self._set_scale(1.0)
        for n, p in self.model.named_parameters():
            p.requires_grad = (".ttt_hybrid." in n)

        backup = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(self.model, adapter_name="ttt_hybrid").items()}
        set_peft_model_state_dict(self.model, self._zero_state, adapter_name="ttt_hybrid")

        pack = self._build_teacher_targets_unlocked(items, top_k_vocab=64)
        if not pack:
            return {
                "burned": 0, "epochs": 0, "steps": 0, "loss": "0->0",
                "kl": self.state.last_kl, "p99_kl": self.state.last_p99_kl,
                "retried": False, "rolled_back": False, "sec": 0.0,
            }

        n_ex = len(pack)
        if n_ex <= 28:
            bs, max_ep = 5, 17
        elif n_ex <= 50:
            bs, max_ep = 8, 14
        elif n_ex <= 85:
            bs, max_ep = 12, 12
        else:
            bs, max_ep = 12, 10

        print(
            f"[ETAP 5] Wypalanie W4_MB08_Fast: {len(items)} wpisów ({n_ex} przykładów), batch={bs}, max_ep={max_ep}, "
            f"lr=2.5e-4->0.8e-4, CE=0.40, kotwice={len(anchor_pack)} (w=0.40)...",
            flush=True,
        )

        lf, ll, eps, steps, avg_ce, max_ce = self._run_minibatch_attempt_unlocked(
            pack, anchor_pack, batch_size=bs, max_epochs=max_ep,
            lr_start=2.5e-4, lr_end=0.8e-4, ce_alpha=0.40, eff_anchor_w=0.40,
            target_avg_ce=0.28, target_max_ce=0.50,
        )
        kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()
        failed_gate = (kl > KL_LIMIT) or (p99_kl > P99_KL_LIMIT)

        retried = False
        if failed_gate:
            retried = True
            print(
                f"[BRAMKA KL] Przekroczono próg (MeanKL={kl:.4f}/{KL_LIMIT}, P99={p99_kl:.3f}/{P99_KL_LIMIT}) "
                f"-> automatyczna próba naprawcza (lr=1.9e-4->0.6e-4, anchor_w=0.45)...",
                flush=True,
            )
            set_peft_model_state_dict(self.model, self._zero_state, adapter_name="ttt_hybrid")
            lf, ll, eps, steps, avg_ce, max_ce = self._run_minibatch_attempt_unlocked(
                pack, anchor_pack, batch_size=bs, max_epochs=max_ep,
                lr_start=1.9e-4, lr_end=0.6e-4, ce_alpha=0.40, eff_anchor_w=0.45,
                target_avg_ce=0.34, target_max_ce=0.56,
            )
            kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()
            failed_gate = (kl > KL_LIMIT) or (p99_kl > P99_KL_LIMIT)

        rb = failed_gate
        if rb:
            print(
                f"[BRAMKA KL] Próba naprawcza nadal ponad progiem (MeanKL={kl:.4f}, P99={p99_kl:.3f}) -> rollback.",
                flush=True,
            )
            set_peft_model_state_dict(self.model, backup, adapter_name="ttt_hybrid")
            kl, p99_kl, max_kl = self.measure_kl_stats_unlocked()

        self.save_state_unlocked()
        return {
            "burned": len(pack), "epochs": eps, "steps": steps,
            "loss": f"{lf:.2f}->{ll:.2f}", "avg_ce": round(avg_ce, 3), "max_ce": round(max_ce, 3),
            "kl": round(kl, 4), "p99_kl": round(p99_kl, 4), "max_kl": round(max_kl, 2),
            "retried": retried, "rolled_back": rb, "sec": round(time.time() - t0, 2),
        }

    def run_sleep_cycle(self, is_auto: bool = False):
        active_start = [e for e in self.ledger if e["status"] == "ACTIVE"]
        if len(active_start) < 1:
            print("[SEN] Brak aktywnych wpisów do konsolidacji.", flush=True)
            return

        if not is_auto:
            self.state.sleeping = True

        tag = "AUTO-SEN" if is_auto else "SEN"
        print(f"\n[{tag}] Start 4-etapowej konsolidacji ({len(active_start)} aktywnych wpisów)...", flush=True)
        t0 = time.time()
        work_ledger = copy.deepcopy(self.ledger)
        sup_s, ev_s, arch_s, merged_ids, created_merges = set(), set(), set(), [], []
        para_ok = 0

        try:
            # --- ETAP 1: Higiena, sprzeczności i miękka archiwizacja (70/85/100) ---
            active1 = [e for e in work_ledger if e["status"] == "ACTIVE"]
            valid1 = {e["id"] for e in active1}
            n_act1 = len(active1)
            use_archive = n_act1 >= self._SLEEP_ARCHIVE_WARN
            if n_act1 >= self._SLEEP_ARCHIVE_HIGH:
                cap_note1 = (
                    f"\nPOJEMNOŚĆ PAMIĘCI: masz obecnie {n_act1}/{self._SLEEP_TARGET_CAP} aktywnych wpisów "
                    f"({int(n_act1 * 100 / self._SLEEP_TARGET_CAP)}%). Aby utrzymać ostrość pamięci LoRA, przejrzyj najstarsze "
                    f"i najsłabsze wpisy (w=1.0, rep=1) i przenieś nieaktualne lub mało istotne do 'archive' "
                    f"(zostaną zachowane w pliku jako archiwum tekstowe, nie przepadną).\n"
                )
            elif use_archive:
                cap_note1 = (
                    f"\nPOJEMNOŚĆ PAMIĘCI: masz obecnie {n_act1}/{self._SLEEP_TARGET_CAP} aktywnych wpisów. "
                    f"Możesz opcjonalnie przenieść do 'archive' najstarsze, nieaktualne wpisy (np. w=1.0, rep=1), "
                    f"które nie muszą już obciążać aktywnych wag (zostaną w pliku jako archiwum).\n"
                )
            else:
                cap_note1 = ""

            arch_rule = (
                "3. 'archive': ID starszych, nieaktualnych lub jednorazowych wpisów do przeniesienia do archiwum tekstowego (poza wagami LoRA).\n"
                if use_archive else ""
            )
            arch_schema = ', "archive": []' if use_archive else ""
            p1 = (
                "ETAP 1 SNU — HIGIENA I SPRZECZNOŚCI.\n"
                "Przejrzyj chronologiczną listę wpisów pamięci i wskaż WYŁĄCZNIE:\n"
                "1. 'superseded': ID starszych wpisów odwołanych, zastąpionych lub niepełnych względem NOWSZEJ wersji.\n"
                "2. 'evict': ID wpisów będących czystym śmieciem (pogawędki, jednorazowe zgadywanki bez wniosku).\n"
                f"{arch_rule}"
                "NIE usuwaj tutaj duplikatów do scalenia (tym zajmie się Etap 2).\n"
                f"{cap_note1}"
                f"Zwróć WYŁĄCZNIE krótki JSON: {{\"superseded\": [], \"evict\": []{arch_schema}}}\n\n"
                + self._format_ledger_compact(active1)
            )

            def _v1(d):
                if "superseded" not in d or "evict" not in d:
                    return False, "Brak kluczy 'superseded' lub 'evict'.", "Dodaj oba klucze jako listy stringów."
                all_ids = (d.get("superseded") or []) + (d.get("evict") or []) + (d.get("archive") or [])
                bad = [str(x) for x in all_ids if str(x) not in valid1]
                if bad:
                    return False, f"Nieistniejące ID: {bad}.", "Używaj wyłącznie dokładnych ID z listy."
                return True, "", ""

            d1, err1, aborted = self._call_json_with_repair(p1, _v1, max_new_tokens=320, label="Etap 1", is_auto=is_auto)
            if aborted:
                print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                return
            if d1:
                sup_s = {str(x) for x in (d1.get("superseded") or [])}
                ev_s = {str(x) for x in (d1.get("evict") or [])}
                arch_s = {str(x) for x in (d1.get("archive") or [])} - sup_s - ev_s
                for e in active1:
                    if e["id"] in sup_s:
                        e["status"] = "SUPERSEDED"
                    elif e["id"] in ev_s:
                        e["status"] = "EVICTED"
                    elif e["id"] in arch_s:
                        e["status"] = "ARCHIVED"
                arch_msg = f" | ARCHIVED={sorted(arch_s)}" if use_archive or arch_s else ""
                print(f"[{tag} ETAP 1 OK] SUPERSEDED={sorted(sup_s)} | EVICTED={sorted(ev_s)}{arch_msg}", flush=True)
            else:
                print(f"[{tag} ETAP 1 OSTRZEŻENIE] {err1}", flush=True)

            # --- ETAP 2A + 2B: Wykrycie i scalanie duplikatów ---
            active2 = [e for e in work_ledger if e["status"] == "ACTIVE"]
            valid2 = {e["id"] for e in active2}
            n_act2 = len(active2)
            if n_act2 >= self._SLEEP_ARCHIVE_HIGH:
                cap_note2 = (
                    f"POJEMNOŚĆ PAMIĘCI ({n_act2}/{self._SLEEP_TARGET_CAP}): baza jest mocno zapełniona — "
                    f"śmielej łącz drobne, pokrewne lekcje z tego samego obszaru w ogólniejsze, syntetyczne zasady.\n"
                )
            elif n_act2 >= self._SLEEP_ARCHIVE_WARN:
                cap_note2 = (
                    f"POJEMNOŚĆ PAMIĘCI ({n_act2}/{self._SLEEP_TARGET_CAP}): jeśli widzisz pokrewne drobne wpisy "
                    f"z tego samego obszaru, możesz je połączyć w jedną spójniejszą zasadę.\n"
                )
            else:
                cap_note2 = ""
            p2a = (
                "ETAP 2A SNU — WYKRYCIE DUPLIKATÓW DO SCALENIA.\n"
                "Pogrupuj ID wpisów opisujących TĘ SAMĄ zasadę, procedurę lub fakt (nawet jeśli używają innych słów).\n"
                "Każda grupa musi mieć min. 2 ID; każde ID najwyżej w jednej grupie; nie łącz różnych tematów.\n"
                f"{cap_note2}"
                "Zwróć WYŁĄCZNIE JSON: {\"groups\": [[\"m001\", \"m002\"], ...]}\n\n"
                + self._format_ledger_compact(active2)
            )

            def _v2a(d):
                if "groups" not in d or not isinstance(d["groups"], list):
                    return False, "Brak listy 'groups'.", "Zwróć {\"groups\": []} lub listę grup po min. 2 ID."
                seen = set()
                for gi, g in enumerate(d["groups"]):
                    if not isinstance(g, list) or len(g) < 2:
                        return False, f"Grupa nr {gi+1} ma <2 ID.", "Każda grupa musi mieć min. 2 ID."
                    for x in g:
                        sx = str(x)
                        if sx not in valid2:
                            return False, f"Nieistniejące ID '{sx}'.", "Używaj wyłącznie ID z listy."
                        if sx in seen:
                            return False, f"Powtórzone ID '{sx}'.", "Każde ID może wystąpić tylko w jednej grupie."
                        seen.add(sx)
                return True, "", ""

            d2a, err2a, aborted = self._call_json_with_repair(p2a, _v2a, max_new_tokens=360, label="Etap 2A", is_auto=is_auto)
            if aborted:
                print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                return
            groups = [[str(x) for x in g] for g in d2a["groups"]] if d2a else []
            print(f"[{tag} ETAP 2A OK] Wykryto {len(groups)} grup do scalenia.", flush=True)
            if groups:
                m_ids, c_ids, aborted = self._sleep_merge_groups(work_ledger, groups, is_auto=is_auto)
                if aborted:
                    print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                    return
                merged_ids.extend(m_ids)
                created_merges.extend(c_ids)

            # --- ETAP 3: Model sam wybiera do ~33% najważniejszych wpisów pod parafrazy ---
            active3 = [e for e in work_ledger if e["status"] == "ACTIVE"]
            valid3 = {e["id"] for e in active3}
            max_para = max(1, math.ceil(len(active3) * 0.33))
            p3_sel = (
                f"ETAP 3A SNU — PRIORYTETYZACJA PAMIĘCI (max {max_para} wpisów).\n"
                f"Wybierz samodzielnie do {max_para} (~33%) NAJWAŻNIEJSZYCH wpisów z poniższej listy "
                "(niezależnie od tego, czy to FACT czy BEHAVIOR), które chcesz utrwalić najmocniej z dwóch ujęć.\n"
                "Zwróć WYŁĄCZNIE krótki JSON: {\"ids\": [\"m001\", ...]}\n\n"
                + self._format_ledger_compact(active3)
            )

            def _v3_sel(d):
                if "ids" not in d or not isinstance(d["ids"], list):
                    return False, "Brak listy 'ids'.", "Zwróć {\"ids\": [...]}."
                bad = [str(x) for x in d["ids"] if str(x) not in valid3]
                if bad:
                    return False, f"Nieistniejące ID: {bad}.", "Używaj wyłącznie ID z listy."
                return True, "", ""

            d3_sel, _, aborted = self._call_json_with_repair(p3_sel, _v3_sel, max_new_tokens=200, label="Etap 3A", is_auto=is_auto)
            if aborted:
                print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                return
            chosen_ids = [str(x) for x in (d3_sel.get("ids") or [])][:max_para] if d3_sel else []
            need_para = [
                e for e in active3
                if e["id"] in chosen_ids and (len(str(e.get("alt_q") or "").strip()) < 8 or len(str(e.get("alt_a") or "").strip()) < 8)
            ]
            print(f"[{tag} ETAP 3] Model wybrał {len(chosen_ids)}/{len(active3)} kluczowych wpisów (nowych parafraz: {len(need_para)}).", flush=True)

            for e in need_para:
                p3 = (
                    "ETAP 3B SNU — DRUGIE UJĘCIE (PARAFRAZA).\n"
                    "Napisz drugie pytanie ('alt_q') i drugą odpowiedź ('alt_a') wyrażające DOKŁADNIE tę samą wiedzę innymi słowami, "
                    "z praktycznej perspektywy. Zachowaj wszystkie nazwy własne, liczby i konkretne terminy w 'alt_a'.\n"
                    "Zwróć WYŁĄCZNIE JSON: {\"alt_q\": \"...\", \"alt_a\": \"...\"}\n\n"
                    f"ORYGINAŁ ({e['kind']}):\nQ: {e['q']}\nA: {e['a']}"
                )

                tries_3b = [0]

                def _v3(d):
                    tries_3b[0] += 1
                    aq, aa = str(d.get("alt_q") or "").strip(), str(d.get("alt_a") or "").strip()
                    if len(aq) < 8 or len(aa) < 8:
                        return False, "Pola 'alt_q' lub 'alt_a' są za krótkie (<8 znaków).", "Podaj pełne zdania."
                    if aa.lower() == str(e["a"]).strip().lower():
                        return False, "'alt_a' jest kopią oryginalnego 'a'.", "Przeformułuj 'alt_a' innymi słowami."
                    return self._check_entry_length(aq, aa, tries_3b[0], f"Etap 3B: {e['id']}")

                d3, _, aborted = self._call_json_with_repair(p3, _v3, max_new_tokens=560, label=f"Etap 3B: {e['id']}", is_auto=is_auto)
                if aborted:
                    print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                    return
                if d3:
                    e["alt_q"] = str(d3["alt_q"]).strip()
                    e["alt_a"] = str(d3["alt_a"]).strip()
                    para_ok += 1

            # --- ETAP 4: Audyt końcowy (TAK/NIE bez zbędnego pola reason) ---
            active4 = [e for e in work_ledger if e["status"] == "ACTIVE"]
            valid4 = {e["id"] for e in active4}
            p4 = (
                "ETAP 4 SNU — KONTROLA KOŃCOWA PAMIĘCI.\n"
                "Sprawdź gotową listę przed wypaleniem w wagach LoRA: czy zostały oczywiste duplikaty, sprzeczności lub śmieci?\n"
                "- Jeśli jest czysta: {\"ok\": true, \"extra_evict\": [], \"extra_merge\": []}\n"
                "- Jeśli wymaga poprawki: {\"ok\": false, \"extra_evict\": [...], \"extra_merge\": [[...]]}\n"
                "Zwróć WYŁĄCZNIE krótki JSON.\n\n"
                + self._format_ledger_compact(active4)
            )

            def _v4(d):
                if "ok" not in d or not isinstance(d["ok"], bool):
                    return False, "Brak logicznego pola 'ok' (true/false).", "Dodaj \"ok\": true lub false."
                ev = [str(x) for x in (d.get("extra_evict") or [])]
                mg = d.get("extra_merge") or []
                bad = [x for x in ev if x not in valid4]
                for g in mg:
                    if not isinstance(g, list) or len(g) < 2:
                        return False, f"Niepoprawna grupa w extra_merge: {g}.", "Każda grupa musi mieć min. 2 ID."
                    bad.extend([str(x) for x in g if str(x) not in valid4])
                if bad:
                    return False, f"Nieistniejące ID: {bad}.", "Używaj wyłącznie ID z listy."
                return True, "", ""

            d4, _, aborted = self._call_json_with_repair(p4, _v4, max_new_tokens=260, label="Etap 4: Audyt", is_auto=is_auto)
            if aborted:
                print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                return
            if d4 and not d4["ok"]:
                print(f"[{tag} ETAP 4] Audyt wykrył poprawki — uruchamiam 1 rundę naprawczą...", flush=True)
                ex_ev = {str(x) for x in (d4.get("extra_evict") or [])}
                for e in active4:
                    if e["id"] in ex_ev:
                        e["status"] = "EVICTED"
                        ev_s.add(e["id"])
                ex_mg = [[str(x) for x in g] for g in (d4.get("extra_merge") or [])]
                if ex_mg:
                    m2, c2, aborted = self._sleep_merge_groups(work_ledger, ex_mg, is_auto=is_auto)
                    if aborted:
                        print("[AUTO-SEN] Przerwano przed wypalaniem (nowe zapytanie z Harnessa) — odłożono na później.", flush=True)
                        return
                    merged_ids.extend(m2)
                    created_merges.extend(c2)
            elif d4:
                print(f"[{tag} ETAP 4 OK] Audyt zatwierdzony.", flush=True)

            # --- ETAP 5: Wypalanie wag LoRA (blokada portu na ~5-6 min) ---
            if self._should_abort_autosleep(is_auto):
                print("[AUTO-SEN] Przerwano tuż przed Etapem 5 — odłożono na później.", flush=True)
                return

            self.state.sleeping = True
            with self.gpu_lock:
                self.ledger = work_ledger
                survivors = [e for e in self.ledger if e["status"] == "ACTIVE"]
                res = self._burn_sleep_minibatch_unlocked(survivors)
                self.state.new_entries_since_sleep = 0

            dt_tot = round(time.time() - t0, 1)
            print(
                f"[{tag} ZAKOŃCZONY] Wpisy: {len(active_start)}->{len(survivors)} (parafrazy +{para_ok}) | "
                f"Czas={dt_tot}s | ep={res.get('epochs', 0)} kroki={res.get('steps', 0)} | "
                f"CE={res.get('avg_ce', 0)}/{res.get('max_ce', 0)} | KL={res['kl']} | P99={res.get('p99_kl', 0)} | "
                f"retry={res.get('retried', False)} | rollback={res['rolled_back']}",
                flush=True,
            )
            self.append_journal(
                f"{tag} (4-ETAPOWY + MINI-BATCH W4)",
                f"- **Wpisy:** `{len(active_start)} -> {len(survivors)}` | **Czas:** `{dt_tot}s` | **Nowe parafrazy (~33%):** `{para_ok}`\n"
                f"- **Odwołane (`SUPERSEDED`):** `{sorted(sup_s)}` | **Śmieci (`EVICTED`):** `{sorted(ev_s)}` | **Archiwum (`ARCHIVED`):** `{sorted(arch_s)}`\n"
                f"- **Scalone (`MERGED`):** `{merged_ids}` → `{created_merges}`\n"
                f"- **Wypalanie:** epoki=`{res.get('epochs', 0)}`, kroki=`{res.get('steps', 0)}`, `avg/max CE={res.get('avg_ce', 0)}/{res.get('max_ce', 0)}`\n"
                f"- **Dryf:** `KL={res['kl']}` | `P99={res.get('p99_kl', 0)}` | `retry={res.get('retried', False)}` | `rollback={res['rolled_back']}`",
            )
        finally:
            self.state.sleeping = False


# =====================================================================
# 5. BRAMKA OPENAI API (PORT 8000) + KONTRAKT TTT-2 & SLEEPING
# =====================================================================
state = GatewayState()
engine: Optional[RVTTTEngine] = None
app = FastAPI(title="RV TTT Hybrid Gateway (Port 8000)")

def check_auth(request: Request):
    if not REQUIRED_API_KEY:
        return
    if request.headers.get("authorization", "") != f"Bearer {REQUIRED_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API Key")

@app.get("/health")
async def health():
    active_n = sum(1 for e in (engine.ledger if engine else []) if e["status"] == "ACTIVE")
    return {
        "status": "switching" if state.switching else ("sleeping" if state.sleeping else "ok"),
        "model_variant": state.model_variant,
        "api_model_name": FIXED_API_MODEL_NAME,
        "mode": state.mode,
        "rv_scale": state.rv_scale,
        "sampler_preset": state.sampler_preset,
        "custom_fixed_temp": state.custom_fixed_temp,
        "enable_thinking": state.enable_thinking,
        "active_memories": active_n,
        "last_kl": state.last_kl,
        "last_p99_kl": state.last_p99_kl,
        "auto_sleep_enabled": state.auto_sleep_enabled,
        "run_state": "busy" if state.run_busy else "idle",
        "run_busy": state.run_busy,
        "queue_size": engine.learn_queue.qsize() if engine else 0,
        "new_entries_since_sleep": state.new_entries_since_sleep,
    }

@app.get("/v1/ttt/status")
async def ttt_status(request: Request):
    check_auth(request)
    st = "sleeping" if state.sleeping else "ready"
    return JSONResponse(
        status_code=200,
        content={
            "status": st,
            "run_state": "busy" if state.run_busy else "idle",
            "mode": state.mode,
            "queue_size": engine.learn_queue.qsize() if engine else 0,
        },
    )

@app.post("/v1/rv/idle")
async def rv_idle(request: Request):
    check_auth(request)
    if engine is not None:
        engine.set_run_idle(reason="POST /v1/rv/idle")
    return JSONResponse(status_code=200, content={"status": "ok", "run_state": "idle"})

@app.get("/v1/models")
async def list_models(request: Request):
    check_auth(request)
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": "gemma-4-31B-rv-core40-ttt", "object": "model", "created": now, "owned_by": "Presence-Beyond-Form"},
            {"id": "gemma-4-31B-rv-core40", "object": "model", "created": now, "owned_by": "Presence-Beyond-Form"},
        ],
    }

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    check_auth(request)
    if engine is None:
        raise HTTPException(status_code=503, detail="Silnik jeszcze się ładuje.")
    if state.switching:
        raise HTTPException(status_code=503, detail="Trwa przełączanie modelu PyTorch, spróbuj za chwilę.")
    if state.sleeping:
        return JSONResponse(
            status_code=503,
            headers={"Retry-After": "30"},
            content={
                "error": {
                    "code": "SLEEPING",
                    "message": "Server is sleeping. Please retry later.",
                }
            },
        )

    body = await request.json()
    messages = body.get("messages") or []
    run_state_hdr = request.headers.get("x-rv-run-state", "").strip().lower()
    act_hdr = request.headers.get("x-rv-activity", "").strip().lower()
    phase_hdr = request.headers.get("x-rv-phase", "").strip().lower()
    activity_tag = f"{act_hdr}/{phase_hdr}" if (act_hdr and phase_hdr) else act_hdr
    engine.note_live_activity(run_busy=(run_state_hdr == "busy"))

    default_max = 1536 if state.enable_thinking else 1024
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or default_max)
    max_tokens = max(16, min(max_tokens, 4096))
    is_stream = bool(body.get("stream", False))
    model_name = FIXED_API_MODEL_NAME

    if is_stream:
        return StreamingResponse(
            engine.generate_chat_stream(
                messages, max_tokens=max_tokens, model_name=model_name, activity_tag=activity_tag
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    res = engine.generate_chat_sync(messages, max_tokens=max_tokens, activity_tag=activity_tag)
    return JSONResponse({
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
        },
    })


# =====================================================================
# 6. INTERAKTYWNE MENU TERMINALOWE NA PODZIE
# =====================================================================
def print_menu():
    active_n = sum(1 for e in engine.ledger if e["status"] == "ACTIVE")
    q_n = engine.learn_queue.qsize()
    mode_desc = {
        "AUTO": f"AUTO (scale={state.rv_scale:.2f}, Destylator sam filtruje wiedzę vs ślepe RV)",
        "RV": f"ŚLEPA SESJA RV (scale={state.rv_scale:.2f}, zapis ZAMROŻONY)",
        "BASELINE": "CZYSTY BASELINE (adapter WYŁĄCZONY, scale=0.00)",
    }[state.mode]
    other_var = "head10" if state.model_variant == "itHead" else "itHead"

    print("\n" + "=" * 78)
    print(f"   RV TTT GATEWAY (PyTorch NF4) — PORT {EXTERNAL_PORT} | API: {FIXED_API_MODEL_NAME}")
    print("=" * 78)
    print(f"   MODEL AKTYWNY: [{state.model_variant}] {MODEL_VARIANTS[state.model_variant]['label']}")
    print(f"   PLIKI PAMIĘCI: {engine.adapter_path.name} | {engine.ledger_path.name}")
    print(f"   TRYB PAMIĘCI : {mode_desc}")
    print(f"   SAMPLER LIVE : {state.sampler_desc()}")
    print(f"   MYŚLENIE     : {'WŁĄCZONE (enable_thinking=True)' if state.enable_thinking else 'WYŁĄCZONE (enable_thinking=False)'}")
    print(f"   PAMIĘĆ TTT   : {active_n} aktywnych wpisów | KL={state.last_kl:.4f} | P99={state.last_p99_kl:.4f} | Kolejka={q_n}")
    as_str = "WŁĄCZONY" if state.auto_sleep_enabled else "WYŁĄCZONY"
    run_str = "BUSY (automat)" if state.run_busy else "idle"
    print(f"   AUTO-SEN     : {as_str} (nowych={state.new_entries_since_sleep}/{state.auto_sleep_min_new}, stan={run_str})")
    print("-" * 78)
    print("   SAMPLER (przełączanie w locie):")
    for k in ("1", "2", "3", "4"):
        pid = KEY_TO_PRESET[k]
        mark = ">>>" if state.sampler_preset == pid else "   "
        print(f"   {mark} [{k}] {SAMPLER_PRESETS[pid]['label']}")
    mark_f = ">>>" if state.sampler_preset == "custom_fixed" else "   "
    print(f"   {mark_f} [f] Własna stała temperatura (obecnie T={state.custom_fixed_temp:.2f}, np. 0.90 / 1.00 / 1.35)")
    print("-" * 78)
    print("   STEROWANIE MODELEM I PAMIĘCIĄ:")
    print(f"       [m] PRZEŁĄCZ MODEL -> {other_var} (pełne przeładowanie, stała nazwa API)")
    print("       [t] Przełącz myślenie (enable_thinking: OFF <-> ON)")
    print("       [r] Przełącz tryb pamięci (AUTO -> RV -> BASELINE)")
    print("       [k] Zmień siłę LoRA (scale: np. 0.65 / 0.85 / 1.00)")
    print("       [s] Uruchom Cykl Snu teraz (4 etapy + Mini-batch W4)")
    print("       [a] Przełącz Auto-Sen (OFF <-> ON; domyślnie OFF, z blokadą sesji RV)")
    print("       [l] Podgląd ostatnich wpisów w rejestrze pamięci")
    print("       [x] Wyzeruj pamięć TTT (czysty start)")
    print("       [q] Zapisz stan i zamknij serwer")
    print("=" * 78)


def main():
    global engine
    engine = RVTTTEngine(state)

    config = uvicorn.Config(app, host="0.0.0.0", port=EXTERNAL_PORT, log_level="warning")
    server = uvicorn.Server(config)
    t_srv = threading.Thread(target=server.run, daemon=True)
    t_srv.start()
    print(f"\n[PORT {EXTERNAL_PORT}] Bramka gotowa pod http://0.0.0.0:{EXTERNAL_PORT}/v1", flush=True)

    def _cleanup(*_):
        print("\n[EXIT] Zapisywanie stanu i zamykanie...", flush=True)
        try:
            with engine.gpu_lock:
                engine.save_state_unlocked()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    while True:
        print_menu()
        ch = input("Wybór [1-4 / f / m / t / r / k / s / a / l / x / q]: ").strip().lower()
        if ch in KEY_TO_PRESET:
            state.sampler_preset = KEY_TO_PRESET[ch]
            print(f"[OK] Aktywny sampler: {state.sampler_desc()}")
        elif ch == "f":
            val = input(f"Podaj nową stałą temperaturę (obecnie {state.custom_fixed_temp:.2f}, np. 0.90 lub 1.00): ").strip()
            try:
                t_val = float(val.replace(",", "."))
                if 0.05 <= t_val <= 3.0:
                    state.custom_fixed_temp = t_val
                    state.sampler_preset = "custom_fixed"
                    print(f"[OK] Aktywny sampler: {state.sampler_desc()}")
                else:
                    print("[BŁĄD] Zakres temperatury: 0.05 – 3.00")
            except ValueError:
                print("[BŁĄD] Podaj poprawną liczbę (np. 0.90).")
        elif ch == "t":
            state.enable_thinking = not state.enable_thinking
            print(f"[OK] Myślenie (enable_thinking): {'WŁĄCZONE' if state.enable_thinking else 'WYŁĄCZONE'}")
        elif ch == "m":
            other = "head10" if state.model_variant == "itHead" else "itHead"
            engine.switch_model_variant(other)
        elif ch == "r":
            order = ["AUTO", "RV", "BASELINE"]
            state.mode = order[(order.index(state.mode) + 1) % len(order)]
            print(f"[OK] Tryb pamięci przełączony na: {state.mode}")
        elif ch == "k":
            val = input(f"Nowy rv_scale w trybie RV (obecnie {state.rv_scale:.2f}, np. 0.50 / 0.65 / 0.80 / 1.00): ").strip()
            try:
                sc = float(val.replace(",", "."))
                if 0.0 <= sc <= 1.5:
                    state.rv_scale = sc
                    print(f"[OK] rv_scale = {state.rv_scale:.2f}")
                else:
                    print("[BŁĄD] Zakres skali: 0.00 – 1.50")
            except ValueError:
                print("[BŁĄD] Podaj poprawną liczbę.")
        elif ch == "s":
            engine.run_sleep_cycle(is_auto=False)
        elif ch == "a":
            state.auto_sleep_enabled = not state.auto_sleep_enabled
            print(f"[OK] Auto-Sen: {'WŁĄCZONY (próg 10 wpisów + 5 min ciszy, blokada podczas sesji RV)' if state.auto_sleep_enabled else 'WYŁĄCZONY'}")
        elif ch == "l":
            active = sorted([e for e in engine.ledger if e["status"] == "ACTIVE"], key=lambda x: (-float(x.get("weight", 1.0)), x["id"]))
            print(f"\n=== AKTYWNE WPISY W LoRA ({len(active)} / wszystkich {len(engine.ledger)}) ===")
            for e in active:
                print(f"\n[{e['id']}] {e['kind']} | w={e['weight']} | rep={e.get('repeats', 1)} | {e.get('turn', '-')}")
                print(f"  Q: {e['q']}")
                print(f"  A: {e['a']}")
            print(f"\n[PLIKI] Pełny stan: {engine.memory_md_path}")
            print(f"[PLIKI] Dziennik  : {engine.journal_path}")
        elif ch == "x":
            confirm = input("Na pewno wyzerować całą pamięć TTT? Wpisz 'tak': ").strip().lower()
            if confirm == "tak":
                engine.reset_memory()
        elif ch == "q":
            with engine.gpu_lock:
                engine.save_state_unlocked()
            print("[OK] Stan zapisany. Zamknięto RV TTT Gateway.")
            break


if __name__ == "__main__":
    main()
