"""
Módulo consumidor de Shared Memory (POSIX /dev/shm) para o Componente I5.

Consome o stream contínuo de áudio emitido pelo P5 fora do broker Kafka
(Arquitetura Sprint 4 — Camada 1 -> Camada 2 na Jetson).

Protocolo binário da Shared Memory (P5):
- Nome padrão: `jetson_audio_stream_raw` (configurável via `P5_SHM_NAME`)
- Layout em memória:
  [0 : 8]                  -> struct '<II' (tam_json: uint32, tam_audio: uint32)
  [8 : 8 + tam_json]       -> JSON UTF-8 de metadados
  [8 + tam_json : total]   -> Bytes PCM brutos (S16LE ou F32LE)

Suporta ambos os formatos de metadados JSON:
1. Schema canônico `ods.p5.audio_chunk` (especificação 6c / SIS-2):
   {"schema": "ods.p5.audio_chunk", "captured_at": "...", "source_id": "mic0",
    "payload": {"chunk_index": ..., "sample_rate": 16000, "channels": 1,
                "sample_format": "S16LE", "duration_ms": 20}}
2. Formato do produtor P5 raw:
   {"frame_id": ..., "timestamp_ns": ..., "iso": "...", "rate": 44100, "channels": 1}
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
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.signal

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_pipeline_config

logger = logging.getLogger("I5.ShmConsumer")

DEFAULT_SHM_NAME = "jetson_audio_stream_raw"
DEFAULT_SHM_SIZE = 16384
HEADER_FORMAT = "<II"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def pack_shm_packet(meta_dict: Dict[str, Any], audio_bytes: bytes) -> bytes:
    """
    Empacota metadados JSON + bytes PCM no formato binário oficial do P5:
    8 bytes de cabeçalho ('<II': tam_json, tam_audio) + JSON UTF-8 + áudio PCM bruto.
    """
    json_bytes = json.dumps(meta_dict, ensure_ascii=False).encode("utf-8")
    header = struct.pack(HEADER_FORMAT, len(json_bytes), len(audio_bytes))
    return header + json_bytes + audio_bytes


class ShmAudioConsumer:
    """
    Consumidor de Shared Memory dedicado à ingestão de áudio do P5 para o componente I5.
    """

    def __init__(
        self,
        shm_name: Optional[str] = None,
        shm_size: Optional[int] = None,
        poll_interval_ms: float = 5.0,
        retry_interval_s: float = 1.0,
        target_sample_rate: int = 16000,
    ):
        self.shm_name = (
            shm_name or os.getenv("P5_SHM_NAME", DEFAULT_SHM_NAME)
        ).strip()
        self.shm_size = int(
            shm_size if shm_size is not None else os.getenv("P5_SHM_SIZE", DEFAULT_SHM_SIZE)
        )
        self.poll_interval_s = max(0.001, float(poll_interval_ms) / 1000.0)
        self.retry_interval_s = max(0.05, float(retry_interval_s))
        self.target_sample_rate = int(target_sample_rate)

        self._shm: Optional[shared_memory.SharedMemory] = None
        self._last_seq: Any = None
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

        return cls(
            shm_name=shm_name,
            shm_size=shm_size,
            poll_interval_ms=float(shm_cfg.get("poll_interval_ms", 5.0)),
            retry_interval_s=float(shm_cfg.get("retry_interval_s", 1.0)),
            target_sample_rate=int(audio_cfg.get("sample_rate", 16000)),
        )

    def connect(self, wait: bool = True) -> shared_memory.SharedMemory:
        """
        Conecta ao segmento POSIX Shared Memory criado pelo P5.
        Se `wait=True`, aguarda o P5 criar o segmento caso ainda não exista.
        """
        if self._shm is not None:
            return self._shm

        logged_wait = False
        while True:
            try:
                self._shm = shared_memory.SharedMemory(name=self.shm_name, create=False)
                logger.info(
                    "[I5 - SHM] Conectado à Shared Memory '%s' (%d bytes).",
                    self.shm_name,
                    self._shm.size,
                )
                return self._shm
            except FileNotFoundError:
                if not wait:
                    raise
                if not logged_wait:
                    print(
                        f"[I5 - SHM] Aguardando P5 criar a Shared Memory '/dev/shm/{self.shm_name}'..."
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
        Extrai de forma unificada os campos de ambos os formatos do P5:
        - Schema canônico `ods.p5.audio_chunk` (payload.chunk_index, captured_at, sample_rate, sample_format)
        - Formato raw do script P5 (frame_id, timestamp_ns, iso, rate, channels)
        """
        payload = meta.get("payload") if isinstance(meta.get("payload"), dict) else {}

        # Sequência única do bloco para evitar releitura do mesmo frame
        seq_id: Any = None
        for candidate in (
            payload.get("chunk_index"),
            meta.get("chunk_index"),
            meta.get("frame_id"),
            meta.get("timestamp_ns"),
            meta.get("captured_at"),
            meta.get("iso"),
        ):
            if candidate is not None:
                seq_id = candidate
                break

        # Timestamp de captura (captured_at ISO 8601)
        captured_at = (
            meta.get("captured_at")
            or payload.get("captured_at")
            or meta.get("iso")
            or meta.get("occurred_at")
        )
        if captured_at is None and meta.get("timestamp_ns") is not None:
            ts_sec = float(meta["timestamp_ns"]) / 1_000_000_000.0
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
            raise ValueError(f"Formato de amostra não suportado: '{sample_format}' (esperado S16LE ou F32LE)")

        if channels > 1 and audio_arr.size >= channels:
            n_frames = audio_arr.size // channels
            audio_arr = audio_arr[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)

        if sample_rate != self.target_sample_rate and audio_arr.size > 0:
            divisor = math.gcd(int(sample_rate), int(self.target_sample_rate))
            up = int(self.target_sample_rate) // divisor
            down = int(sample_rate) // divisor
            audio_arr = scipy.signal.resample_poly(audio_arr, up, down)
            sample_rate = self.target_sample_rate

        return audio_arr.astype(np.float32), int(sample_rate)

    def read_next_chunk(self) -> Optional[Tuple[np.ndarray, int, Dict[str, Any]]]:
        """
        Lê o pacote atual na Shared Memory. Retorna `None` se:
        - o buffer ainda estiver vazio;
        - o frame atual já tiver sido consumido (`seq_id == self._last_seq`);
        - ocorrer leitura parcial concorrente durante a escrita do P5.
        """
        if self._shm is None:
            self.connect(wait=False)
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

        # Cópia rápida para minimizar janela de torn-read
        snapshot = bytes(buf[:total])
        try:
            meta, audio_bytes = self.parse_packet(snapshot)
        except Exception:
            # Pode acontecer se o P5 estava sobrescrevendo o buffer no instante exato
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

    def listen_and_feed(self, pipeline, max_messages: Optional[int] = None) -> int:
        """
        Laço contínuo de leitura da Shared Memory do P5 alimentando o pipeline do I5.
        """
        self.running = True
        self.connect(wait=True)
        print(
            f"[I5 - SHM] Escutando Shared Memory '/dev/shm/{self.shm_name}' "
            f"(poll={self.poll_interval_s * 1000:.1f}ms, target_sr={self.target_sample_rate}Hz)..."
        )

        msg_count = 0
        try:
            while self.running:
                result = self.read_next_chunk()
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
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception as exc:
                logger.warning("[I5 - SHM] Aviso ao fechar Shared Memory: %s", exc)
            finally:
                self._shm = None
