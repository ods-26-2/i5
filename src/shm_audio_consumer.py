"""
Módulo consumidor de Shared Memory (POSIX /dev/shm) para o Componente I5.

Consome o stream contínuo de áudio emitido pelo P5 fora do broker Kafka
(Arquitetura Sprint 4 — Camada 1 -> Camada 2 na Jetson).

Suporta automaticamente DOIS layouts de Shared Memory:
1. Ring Buffer (P5 real, commit 1b0d524 — `jetson_audio_ring_shm`):
   - Cabeçalho global: 8 bytes (`<Q`: último `frame_id` escrito, iniciando em 1)
   - `NUM_SLOTS = 8` slots de `SLOT_SIZE = 8192` bytes (total: 65.544 bytes)
   - Cada slot em `offset = 8 + (frame_id % 8) * 8192`:
     [0:8] `<II` (tam_json, tam_audio) + JSON UTF-8 + áudio PCM bruto
2. Posição única / Single-Slot (`jetson_audio_stream_raw`, P5 simulado pelo P3):
   - [0:8] `<II` (tam_json, tam_audio) + JSON UTF-8 + áudio PCM bruto

Suporta múltiplos formatos de metadados JSON:
- Schema canônico `ods.p5.audio_chunk` (6c / SIS-2)
- Formato P5 ring (`frame_id`, `timestamp_sistema_ns`, `horario_iso`, `rate`, `channels`)
- Formato P5 raw (`frame_id`, `timestamp_ns`, `iso`, `rate`, `channels`)

Inclui reconexão automática caso o segmento em `/dev/shm` seja recriado pelo P5.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import struct
import sys
import time
from collections import deque
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_pipeline_config

logger = logging.getLogger("I5.ShmConsumer")

DEFAULT_RING_SHM_NAME = "jetson_audio_ring_shm"
DEFAULT_SINGLE_SHM_NAME = "jetson_audio_stream_raw"
DEFAULT_SHM_NAME = DEFAULT_RING_SHM_NAME
DEFAULT_SHM_SIZE = 16384

RING_HEADER_FORMAT = "<Q"
RING_HEADER_SIZE = struct.calcsize(RING_HEADER_FORMAT)
RING_NUM_SLOTS = 8
RING_SLOT_SIZE = 8192
RING_TOTAL_SIZE = RING_HEADER_SIZE + (RING_NUM_SLOTS * RING_SLOT_SIZE)

HEADER_FORMAT = "<II"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def pack_shm_packet(meta_dict: Dict[str, Any], audio_bytes: bytes) -> bytes:
    """
    Empacota metadados JSON + bytes PCM no formato binário do P5:
    8 bytes de cabeçalho ('<II': tam_json, tam_audio) + JSON UTF-8 + áudio PCM bruto.
    """
    json_bytes = json.dumps(meta_dict, ensure_ascii=False).encode("utf-8")
    header = struct.pack(HEADER_FORMAT, len(json_bytes), len(audio_bytes))
    return header + json_bytes + audio_bytes


def write_ring_slot(
    buf: memoryview,
    frame_id: int,
    meta_dict: Dict[str, Any],
    audio_bytes: bytes,
    num_slots: int = RING_NUM_SLOTS,
    slot_size: int = RING_SLOT_SIZE,
) -> None:
    """
    Escreve um frame no buffer circular do P5 (`jetson_audio_ring_shm`) seguindo
    exatamente o protocolo de `produtor_shm_ring.py` (commit 1b0d524).
    """
    packet = pack_shm_packet(meta_dict, audio_bytes)
    if len(packet) > slot_size:
        raise ValueError(f"Pacote ({len(packet)} bytes) excede tamanho do slot ({slot_size} bytes)")
    slot_idx = frame_id % num_slots
    offset = RING_HEADER_SIZE + (slot_idx * slot_size)
    buf[offset : offset + len(packet)] = packet
    buf[:RING_HEADER_SIZE] = struct.pack(RING_HEADER_FORMAT, frame_id)


class _StatefulStreamingResampler:
    """
    Reamostrador contínuo com estado (ex.: 44.100 Hz -> 16.000 Hz em blocos de 23 ms):
    - Filtro anti-aliasing passa-baixa Butterworth IIR (`sosfilt`) com estado `zi` persistente;
    - Acumulador racional exato de fase (`src_sr / dst_sr`) garantindo 0,00% de deriva temporal;
    - Interpolação cúbica Catmull-Rom de 4 pontos contínua entre fronteiras de blocos (sem ruído nas emendas).
    """

    def __init__(self, src_sr: int, dst_sr: int):
        self.src_sr = int(src_sr)
        self.dst_sr = int(dst_sr)
        divisor = math.gcd(self.src_sr, self.dst_sr)
        self._step_num = self.src_sr // divisor
        self._step_den = self.dst_sr // divisor

        # Filtro anti-aliasing somente no downsampling (ex.: 44.1 kHz -> 16 kHz)
        self._sos = None
        self._zi = None
        if self.src_sr > self.dst_sr:
            cutoff_norm = min(0.95, 0.90 * (self.dst_sr / self.src_sr))
            self._sos = scipy.signal.butter(8, cutoff_norm, btype="low", output="sos")
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        # Histórico de 3 amostras filtradas do bloco anterior para interpolação cúbica contínua
        self._history = np.zeros(3, dtype=np.float64)
        self._initialized = False
        # Posição fracionária relativa ao início do array estendido [hist(3), chunk(N)]
        # Começa no índice 1.0 (primeira amostra do chunk entra no índice 3; 1 amostra de lookahead)
        self._pos_num = 3 * self._step_den

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.size == 0:
            return np.empty(0, dtype=np.float32)

        x = np.asarray(chunk, dtype=np.float64)
        if self._sos is not None:
            if not self._initialized:
                self._zi = scipy.signal.sosfilt_zi(self._sos) * float(x[0])
            x_filt, self._zi = scipy.signal.sosfilt(self._sos, x, zi=self._zi)
        else:
            x_filt = x

        if not self._initialized:
            self._history = np.full(3, float(x_filt[0]), dtype=np.float64)
            self._initialized = True

        ext = np.concatenate([self._history, x_filt])
        n_ext = len(ext)
        # Precisamos de idx + 2 < n_ext => idx <= n_ext - 3
        max_pos_num = (n_ext - 2) * self._step_den

        if self._pos_num < max_pos_num:
            count = ((max_pos_num - 1 - self._pos_num) // self._step_num) + 1
            pos_nums = self._pos_num + np.arange(count, dtype=np.int64) * self._step_num
            idx = (pos_nums // self._step_den).astype(np.int64)
            t = (pos_nums % self._step_den).astype(np.float64) / float(self._step_den)

            y0 = ext[idx - 1]
            y1 = ext[idx]
            y2 = ext[idx + 1]
            y3 = ext[idx + 2]

            # Interpolação cúbica Catmull-Rom (C1 contínua, ótima resposta em frequência)
            t2 = t * t
            t3 = t2 * t
            out = 0.5 * (
                (2.0 * y1)
                + (-y0 + y2) * t
                + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
                + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
            )
            self._pos_num = int(pos_nums[-1]) + self._step_num
        else:
            out = np.empty(0, dtype=np.float64)

        # Desloca a referência de índice pelo tamanho do bloco consumido (N = len(x_filt))
        self._pos_num -= len(x_filt) * self._step_den
        self._history = ext[-3:].copy()
        return out.astype(np.float32)


class ShmAudioConsumer:
    """
    Consumidor de Shared Memory dedicado à ingestão de áudio do P5 para o componente I5,
    com suporte a buffer circular (ring) e posição única (single), além de reconexão automática.
    """

    def __init__(
        self,
        shm_name: Optional[str] = None,
        shm_size: Optional[int] = None,
        shm_mode: Optional[str] = None,
        poll_interval_ms: float = 5.0,
        retry_interval_s: float = 1.0,
        target_sample_rate: int = 16000,
        ring_num_slots: int = RING_NUM_SLOTS,
        ring_slot_size: int = RING_SLOT_SIZE,
    ):
        env_name = os.getenv("P5_SHM_NAME", "").strip()
        self._explicit_name = bool(shm_name or env_name)
        self.shm_name = (shm_name or env_name or DEFAULT_SHM_NAME).strip()
        self.shm_size = int(
            shm_size if shm_size is not None else os.getenv("P5_SHM_SIZE", DEFAULT_SHM_SIZE)
        )
        self.shm_mode = (
            shm_mode or os.getenv("P5_SHM_MODE", "auto")
        ).strip().lower()
        self.poll_interval_s = max(0.001, float(poll_interval_ms) / 1000.0)
        self.retry_interval_s = max(0.05, float(retry_interval_s))
        self.target_sample_rate = int(target_sample_rate)
        self.ring_num_slots = int(ring_num_slots)
        self.ring_slot_size = int(ring_slot_size)

        self._shm: Optional[shared_memory.SharedMemory] = None
        self._active_shm_name: Optional[str] = None
        self._active_mode: str = "single"
        self._shm_inode: Optional[int] = None
        self._last_inode_check: float = 0.0
        self._last_seq: Any = None
        self._ring_last_read: int = 0
        self._pending_ring_frames: Deque[Tuple[np.ndarray, int, Dict[str, Any]]] = deque()
        self._resampler: Optional[_StatefulStreamingResampler] = None
        self.running = False

    @classmethod
    def from_config(
        cls,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
    ) -> "ShmAudioConsumer":
        """
        Instancia o consumidor a partir da configuração central YAML e variáveis de ambiente.
        """
        if config is None:
            config = load_pipeline_config(config_path)

        shm_cfg = config.get("shm", {})
        audio_cfg = config.get("audio", {})

        shm_name = os.getenv("P5_SHM_NAME", "").strip() or shm_cfg.get("name", DEFAULT_SHM_NAME)
        shm_size_env = os.getenv("P5_SHM_SIZE", "").strip()
        shm_size = int(shm_size_env) if shm_size_env else int(shm_cfg.get("size_bytes", DEFAULT_SHM_SIZE))
        shm_mode = os.getenv("P5_SHM_MODE", "").strip() or shm_cfg.get("mode", "auto")

        return cls(
            shm_name=shm_name,
            shm_size=shm_size,
            shm_mode=shm_mode,
            poll_interval_ms=float(shm_cfg.get("poll_interval_ms", 5.0)),
            retry_interval_s=float(shm_cfg.get("retry_interval_s", 1.0)),
            target_sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            ring_num_slots=int(shm_cfg.get("ring_num_slots", RING_NUM_SLOTS)),
            ring_slot_size=int(shm_cfg.get("ring_slot_size", RING_SLOT_SIZE)),
        )

    def _candidate_names(self) -> List[str]:
        """Lista os nomes de segmento SHM a tentar (primário + fallback se em modo auto)."""
        candidates = [self.shm_name]
        if self.shm_mode == "auto":
            for fallback in (DEFAULT_RING_SHM_NAME, DEFAULT_SINGLE_SHM_NAME):
                if fallback not in candidates:
                    candidates.append(fallback)
        return candidates

    def _detect_mode(self, shm_name: str, shm_size: int) -> str:
        if self.shm_mode in ("ring", "single"):
            return self.shm_mode
        ring_min_size = RING_HEADER_SIZE + (self.ring_num_slots * self.ring_slot_size)
        if shm_size >= ring_min_size or "ring" in shm_name.lower():
            return "ring"
        return "single"

    @staticmethod
    def _get_shm_inode(shm_name: str) -> Optional[int]:
        try:
            return os.stat(f"/dev/shm/{shm_name}").st_ino
        except OSError:
            return None

    def _detach_current(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None
        self._active_shm_name = None
        self._shm_inode = None
        self._last_seq = None
        self._ring_last_read = 0
        self._pending_ring_frames.clear()
        self._resampler = None

    def _check_recreated(self) -> bool:
        """
        Verifica se o segmento em `/dev/shm/<name>` foi removido ou recriado (novo inode).
        Retorna True se houve mudança e o consumidor precisa reconectar.
        """
        if self._shm is None or self._active_shm_name is None:
            return True

        now = time.monotonic()
        if (now - self._last_inode_check) < 0.05:
            return False
        self._last_inode_check = now

        current_inode = self._get_shm_inode(self._active_shm_name)
        if self._shm_inode is not None and current_inode != self._shm_inode:
            logger.warning(
                "[I5 - SHM] Segmento '/dev/shm/%s' foi recriado ou removido (inode %s -> %s). Reconectando...",
                self._active_shm_name,
                self._shm_inode,
                current_inode,
            )
            print(
                f"[I5 - SHM] Segmento '/dev/shm/{self._active_shm_name}' recriado. Reconectando..."
            )
            self._detach_current()
            return True
        return False

    def connect(self, wait: bool = True) -> shared_memory.SharedMemory:
        """
        Conecta ao segmento POSIX Shared Memory criado pelo P5.
        Se `wait=True`, aguarda o P5 criar o segmento caso ainda não exista.
        """
        if self._shm is not None:
            return self._shm

        candidates = self._candidate_names()
        logged_wait = False
        while True:
            for name in candidates:
                try:
                    shm = shared_memory.SharedMemory(name=name, create=False)
                    # Evita que o resource_tracker do Python 3.10+ apague o segmento do P5 ao encerrar o I5
                    try:
                        resource_tracker.unregister(shm._name, "shared_memory")
                    except Exception:
                        pass
                    self._shm = shm
                    self._active_shm_name = name
                    self._active_mode = self._detect_mode(name, shm.size)
                    self._shm_inode = self._get_shm_inode(name)
                    self._last_inode_check = time.monotonic()
                    self._last_seq = None
                    self._pending_ring_frames.clear()

                    if self._active_mode == "ring" and shm.size >= RING_HEADER_SIZE:
                        # Sincroniza com o frame atual no momento em que o consumidor conecta
                        # (se o cabeçalho ainda estiver em 0, lê a partir do frame 1)
                        self._ring_last_read = struct.unpack_from(RING_HEADER_FORMAT, shm.buf, 0)[0]
                    else:
                        self._ring_last_read = 0

                    logger.info(
                        "[I5 - SHM] Conectado à Shared Memory '%s' (%d bytes, modo=%s).",
                        name,
                        shm.size,
                        self._active_mode,
                    )
                    return shm
                except FileNotFoundError:
                    continue

            if not wait:
                raise FileNotFoundError(
                    f"Nenhum segmento Shared Memory encontrado em /dev/shm ({', '.join(candidates)})"
                )
            if not logged_wait:
                print(
                    f"[I5 - SHM] Aguardando P5 criar a Shared Memory em /dev/shm "
                    f"({', '.join(candidates)})..."
                )
                logged_wait = True
            time.sleep(self.retry_interval_s)

    @staticmethod
    def parse_packet(raw_buffer: bytes | memoryview) -> Tuple[Dict[str, Any], bytes]:
        """
        Faz o parsing do pacote binário do P5:
        8 bytes ('<II': tam_json, tam_audio) + JSON UTF-8 + áudio PCM bruto.
        """
        buf_len = len(raw_buffer)
        if buf_len < HEADER_SIZE:
            raise ValueError(f"Buffer SHM menor que o cabeçalho ({buf_len} < {HEADER_SIZE} bytes)")

        tam_json, tam_audio = struct.unpack_from(HEADER_FORMAT, raw_buffer, 0)
        if tam_json == 0 or tam_audio == 0:
            raise ValueError("Pacote SHM vazio (tam_json ou tam_audio igual a zero)")

        total = HEADER_SIZE + tam_json + tam_audio
        if total > buf_len:
            raise ValueError(
                f"Pacote SHM truncado ou inválido: declarado={total} bytes, buffer={buf_len} bytes"
            )

        json_bytes = bytes(raw_buffer[HEADER_SIZE : HEADER_SIZE + tam_json])
        audio_bytes = bytes(raw_buffer[HEADER_SIZE + tam_json : total])

        meta = json.loads(json_bytes.decode("utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("Metadados JSON na Shared Memory não formam um objeto válido")

        return meta, audio_bytes

    @staticmethod
    def extrair_metadados(meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extrai de forma unificada os campos de todos os formatos do P5:
        - Schema canônico `ods.p5.audio_chunk` (payload.chunk_index, captured_at, sample_rate, sample_format)
        - Formato P5 ring 1b0d524 (frame_id, timestamp_sistema_ns, horario_iso, rate, channels)
        - Formato P5 raw (frame_id, timestamp_ns, iso, rate, channels)
        """
        payload = meta.get("payload") if isinstance(meta.get("payload"), dict) else {}

        # Sequência única do bloco para evitar releitura do mesmo frame
        seq_id: Any = None
        for candidate in (
            payload.get("chunk_index"),
            meta.get("chunk_index"),
            meta.get("frame_id"),
            meta.get("timestamp_sistema_ns"),
            meta.get("timestamp_ns"),
            meta.get("captured_at"),
            meta.get("horario_iso"),
            meta.get("iso"),
        ):
            if candidate is not None:
                seq_id = candidate
                break

        # Timestamp de captura (captured_at ISO 8601)
        captured_at = (
            meta.get("captured_at")
            or payload.get("captured_at")
            or meta.get("horario_iso")
            or meta.get("iso")
            or meta.get("occurred_at")
        )
        if captured_at is None:
            ts_ns = meta.get("timestamp_sistema_ns") or meta.get("timestamp_ns")
            if ts_ns is not None:
                ts_sec = float(ts_ns) / 1_000_000_000.0
                captured_at = datetime.datetime.fromtimestamp(
                    ts_sec, tz=datetime.timezone.utc
                ).isoformat()
        if captured_at is None:
            captured_at = datetime.datetime.now(datetime.timezone.utc).isoformat()

        sample_rate = int(
            payload.get("sample_rate")
            or meta.get("sample_rate")
            or meta.get("rate")
            or 16000
        )
        channels = int(
            payload.get("channels")
            or meta.get("channels")
            or 1
        )
        sample_format = str(
            payload.get("sample_format")
            or meta.get("sample_format")
            or payload.get("dtype")
            or meta.get("dtype")
            or "S16LE"
        ).upper()
        source_id = meta.get("source_id") or payload.get("source_id")

        return {
            "seq_id": seq_id,
            "captured_at": str(captured_at),
            "sample_rate": sample_rate,
            "channels": channels,
            "sample_format": sample_format,
            "source_id": source_id,
        }

    def decodificar_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int = 16000,
        channels: int = 1,
        sample_format: str = "S16LE",
    ) -> Tuple[np.ndarray, int]:
        """
        Decodifica PCM bruto (S16LE ou F32LE) para float32 mono na taxa alvo (16 kHz).
        """
        fmt = sample_format.upper()
        if fmt in ("F32LE", "FLOAT32", "FLOAT"):
            audio_arr = np.frombuffer(audio_bytes, dtype="<f4").astype(np.float32, copy=True)
        elif fmt in ("S16LE", "INT16", "PCM16", "PCM_S16LE"):
            int16_arr = np.frombuffer(audio_bytes, dtype="<i2")
            audio_arr = int16_arr.astype(np.float32) / 32768.0
        else:
            raise ValueError(
                f"Formato de amostra não suportado: '{sample_format}' (esperado S16LE ou F32LE)"
            )

        if channels > 1 and audio_arr.size >= channels:
            n_frames = audio_arr.size // channels
            audio_arr = audio_arr[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)

        if sample_rate != self.target_sample_rate and audio_arr.size > 0:
            if (
                self._resampler is None
                or self._resampler.src_sr != int(sample_rate)
                or self._resampler.dst_sr != int(self.target_sample_rate)
            ):
                self._resampler = _StatefulStreamingResampler(
                    src_sr=int(sample_rate),
                    dst_sr=int(self.target_sample_rate),
                )
            audio_arr = self._resampler.process(audio_arr)
            sample_rate = self.target_sample_rate

        return audio_arr.astype(np.float32), int(sample_rate)

    def _read_ring_slot(self, frame_id: int) -> Optional[Tuple[np.ndarray, int, Dict[str, Any]]]:
        assert self._shm is not None
        slot_idx = frame_id % self.ring_num_slots
        offset = RING_HEADER_SIZE + (slot_idx * self.ring_slot_size)
        end = offset + self.ring_slot_size
        if end > len(self._shm.buf):
            return None

        slot_view = self._shm.buf[offset:end]
        tam_json, tam_audio = struct.unpack_from(HEADER_FORMAT, slot_view, 0)
        if tam_json == 0 or tam_audio == 0:
            return None

        total = HEADER_SIZE + tam_json + tam_audio
        if total > self.ring_slot_size:
            return None

        snapshot = bytes(slot_view[:total])
        try:
            meta, audio_bytes = self.parse_packet(snapshot)
        except Exception:
            return None

        info = self.extrair_metadados(meta)
        audio_arr, sr = self.decodificar_audio(
            audio_bytes,
            sample_rate=info["sample_rate"],
            channels=info["channels"],
            sample_format=info["sample_format"],
        )
        return audio_arr, sr, info

    def _read_next_ring(self) -> Optional[Tuple[np.ndarray, int, Dict[str, Any]]]:
        if self._pending_ring_frames:
            return self._pending_ring_frames.popleft()

        assert self._shm is not None
        if len(self._shm.buf) < RING_HEADER_SIZE:
            return None

        ultimo_disponivel = struct.unpack_from(RING_HEADER_FORMAT, self._shm.buf, 0)[0]
        if ultimo_disponivel == 0:
            return None

        # Se o produtor reiniciou e resetou frame_id para um número menor, ressincroniza
        if ultimo_disponivel < self._ring_last_read:
            self._ring_last_read = max(0, ultimo_disponivel - 1)

        if ultimo_disponivel == self._ring_last_read:
            return None

        # Se o consumidor atrasou mais que NUM_SLOTS, avança para não ler slots sobrescritos
        if ultimo_disponivel - self._ring_last_read > self.ring_num_slots:
            self._ring_last_read = ultimo_disponivel - self.ring_num_slots

        while self._ring_last_read < ultimo_disponivel:
            self._ring_last_read += 1
            item = self._read_ring_slot(self._ring_last_read)
            if item is not None:
                self._pending_ring_frames.append(item)

        if self._pending_ring_frames:
            return self._pending_ring_frames.popleft()
        return None

    def _read_next_single(self) -> Optional[Tuple[np.ndarray, int, Dict[str, Any]]]:
        assert self._shm is not None
        buf = self._shm.buf
        if len(buf) < HEADER_SIZE:
            return None

        tam_json, tam_audio = struct.unpack_from(HEADER_FORMAT, buf, 0)
        if tam_json == 0 or tam_audio == 0:
            return None

        total = HEADER_SIZE + tam_json + tam_audio
        if total > len(buf):
            return None

        snapshot = bytes(buf[:total])
        try:
            meta, audio_bytes = self.parse_packet(snapshot)
        except Exception:
            return None

        info = self.extrair_metadados(meta)
        seq_id = info["seq_id"]
        if seq_id is not None and seq_id == self._last_seq:
            return None

        audio_arr, sr = self.decodificar_audio(
            audio_bytes,
            sample_rate=info["sample_rate"],
            channels=info["channels"],
            sample_format=info["sample_format"],
        )
        self._last_seq = seq_id
        return audio_arr, sr, info

    def read_next_chunk(self, wait_reconnect: bool = False) -> Optional[Tuple[np.ndarray, int, Dict[str, Any]]]:
        """
        Lê o próximo pacote disponível na Shared Memory (ring buffer ou single-slot).
        Detecta automaticamente se o segmento foi recriado em `/dev/shm` e reconecta.
        """
        if self._shm is None or self._check_recreated():
            try:
                self.connect(wait=wait_reconnect)
            except FileNotFoundError:
                return None

        if self._active_mode == "ring":
            return self._read_next_ring()
        return self._read_next_single()

    def listen_and_feed(self, pipeline, max_messages: Optional[int] = None) -> int:
        """
        Laço contínuo de leitura da Shared Memory do P5 alimentando o pipeline do I5.
        Reconecta automaticamente caso o segmento SHM seja recriado pelo P5.
        """
        self.running = True
        self.connect(wait=True)
        print(
            f"[I5 - SHM] Escutando Shared Memory '/dev/shm/{self._active_shm_name}' "
            f"(modo={self._active_mode}, poll={self.poll_interval_s * 1000:.1f}ms, "
            f"target_sr={self.target_sample_rate}Hz)..."
        )

        msg_count = 0
        try:
            while self.running:
                result = self.read_next_chunk(wait_reconnect=True)
                if result is None:
                    time.sleep(self.poll_interval_s)
                    continue

                audio_chunk, _sr, info = result
                pipeline.process_chunk(audio_chunk, captured_at=info["captured_at"])

                msg_count += 1
                if max_messages and msg_count >= max_messages:
                    logger.info("[I5 - SHM] Limite de %d blocos atingido.", max_messages)
                    break
        except KeyboardInterrupt:
            print("\n[I5 - SHM] Interrupção de teclado recebida. Encerrando consumidor SHM...")
        finally:
            self.close()

        return msg_count

    def close(self) -> None:
        """Fecha o descritor da Shared Memory (sem dar unlink, pois o P5 é o dono)."""
        self.running = False
        self._detach_current()
