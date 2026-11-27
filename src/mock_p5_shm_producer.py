#!/usr/bin/env python3
"""
Produtor Mock do Serviço P5 via Shared Memory (POSIX /dev/shm) para testes locais e na Jetson.
Lê um arquivo de áudio (.ogg/.wav) e publica blocos na Shared Memory usando exatamente o
protocolo binário do P5:
    struct.pack('<II', tam_json, tam_audio) + json_bytes + audio_pcm_bytes
"""

from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
import uuid
from multiprocessing import shared_memory
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.signal
import soundfile as sf

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.shm_audio_consumer import DEFAULT_SHM_NAME, DEFAULT_SHM_SIZE, pack_shm_packet


def publish_mock_p5_shm(
    audio_path: str,
    shm_name: str = DEFAULT_SHM_NAME,
    shm_size: int = DEFAULT_SHM_SIZE,
    sample_rate: int = 16000,
    chunk_ms: int = 20,
    schema_mode: str = "canonical",
    source_id: str = "mic0",
    simulate_realtime: bool = True,
    max_chunks: Optional[int] = None,
) -> int:
    """
    Publica blocos de áudio de um arquivo na Shared Memory do P5.
    """
    file_p = Path(audio_path)
    if not file_p.exists():
        raise FileNotFoundError(f"Arquivo de áudio não encontrado: {audio_path}")

    data, orig_sr = sf.read(str(file_p), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if orig_sr != sample_rate:
        import math
        divisor = math.gcd(int(orig_sr), int(sample_rate))
        data = scipy.signal.resample_poly(
            data, int(sample_rate) // divisor, int(orig_sr) // divisor
        ).astype(np.float32)

    chunk_samples = int(sample_rate * (chunk_ms / 1000.0))
    session_id = str(uuid.uuid4())

    created = False
    try:
        shm = shared_memory.SharedMemory(name=shm_name, create=True, size=shm_size)
        created = True
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=shm_name, create=False, size=shm_size)

    print(
        f"[P5 SHM Mock] Publicando '{file_p.name}' em '/dev/shm/{shm_name}' "
        f"(sr={sample_rate}Hz, chunk={chunk_ms}ms, modo={schema_mode})..."
    )

    chunk_idx = 0
    start_dt = datetime.datetime.now(datetime.timezone.utc)
    try:
        for offset in range(0, len(data), chunk_samples):
            chunk = data[offset : offset + chunk_samples]
            if len(chunk) == 0:
                break

            int16_chunk = np.clip(chunk * 32767.0, -32768, 32767).astype("<i2")
            audio_bytes = int16_chunk.tobytes()

            captured_dt = start_dt + datetime.timedelta(seconds=offset / sample_rate)
            captured_iso = captured_dt.isoformat().replace("+00:00", "Z")

            if schema_mode == "raw":
                meta = {
                    "frame_id": chunk_idx,
                    "timestamp_ns": time.time_ns(),
                    "iso": captured_iso,
                    "rate": sample_rate,
                    "channels": 1,
                }
            else:
                meta = {
                    "schema": "ods.p5.audio_chunk",
                    "producer": "P5",
                    "captured_at": captured_iso,
                    "source_id": source_id,
                    "session_id": session_id,
                    "payload": {
                        "chunk_index": chunk_idx,
                        "sample_rate": sample_rate,
                        "channels": 1,
                        "sample_format": "S16LE",
                        "duration_ms": chunk_ms,
                    },
                }

            packet = pack_shm_packet(meta, audio_bytes)
            if len(packet) > shm.size:
                raise ValueError(
                    f"Pacote ({len(packet)} bytes) excede tamanho da Shared Memory ({shm.size} bytes)"
                )
            shm.buf[: len(packet)] = packet

            chunk_idx += 1
            if max_chunks and chunk_idx >= max_chunks:
                break

            if simulate_realtime:
                time.sleep(len(chunk) / sample_rate)

        print(f"[P5 SHM Mock] Concluído: {chunk_idx} blocos publicados em '/dev/shm/{shm_name}'.")
    except KeyboardInterrupt:
        print("\n[P5 SHM Mock] Interrompido pelo usuário.")
    finally:
        shm.close()
        if created:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    return chunk_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="Produtor Mock P5 via Shared Memory")
    parser.add_argument(
        "--file",
        default=str(PROJECT_ROOT / "data" / "audio6.ogg"),
        help="Arquivo de áudio (.ogg/.wav)",
    )
    parser.add_argument(
        "--shm-name",
        default=os.getenv("P5_SHM_NAME", DEFAULT_SHM_NAME),
        help=f"Nome da Shared Memory (default: {DEFAULT_SHM_NAME})",
    )
    parser.add_argument("--shm-size", type=int, default=DEFAULT_SHM_SIZE)
    parser.add_argument("--rate", type=int, default=16000)
    parser.add_argument("--chunk-ms", type=int, default=20)
    parser.add_argument(
        "--mode",
        choices=["canonical", "raw"],
        default="canonical",
        help="Formato do JSON de metadados ('canonical' = ods.p5.audio_chunk, 'raw' = frame_id/rate/iso)",
    )
    parser.add_argument("--no-realtime", action="store_true")
    args = parser.parse_args()

    publish_mock_p5_shm(
        audio_path=args.file,
        shm_name=args.shm_name,
        shm_size=args.shm_size,
        sample_rate=args.rate,
        chunk_ms=args.chunk_ms,
        schema_mode=args.mode,
        simulate_realtime=not args.no_realtime,
    )


if __name__ == "__main__":
    main()
