"""
Testes automatizados para o consumidor de Shared Memory do P5 (Componente I5).

Valida:
1. Parsing do protocolo binário '<II' (tam_json, tam_audio) + JSON + PCM bruto.
2. Suporte ao formato raw do P5 (frame_id, timestamp_ns, iso, rate, channels).
3. Suporte ao schema canônico `ods.p5.audio_chunk` (chunk_index, captured_at, sample_format S16LE/F32LE).
4. Reamostragem (44100 Hz -> 16000 Hz) e conversão estéreo -> mono.
5. Deduplicação de frames já consumidos e leitura ponta a ponta em POSIX Shared Memory real.
6. Sobrescrita de `P5_SHM_NAME` por variável de ambiente.
"""

import os
import struct
import sys
import unittest
import uuid
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_pipeline_config
from src.shm_audio_consumer import (
    RING_HEADER_FORMAT,
    RING_TOTAL_SIZE,
    ShmAudioConsumer,
    pack_shm_packet,
    write_ring_slot,
)
from src.whisper_demo import _has_repetition_loop


class TestShmAudioConsumer(unittest.TestCase):
    def test_1_parse_e_decodificacao_formato_raw_p5(self):
        """Valida o formato emitido pelo script P5 (frame_id, timestamp_ns, iso, rate=44100)."""
        audio_in = (np.sin(np.linspace(0, 10, 1024)) * 16000).astype("<i2")
        meta = {
            "frame_id": 42,
            "timestamp_ns": 1732716190123456789,
            "iso": "2026-11-27T11:03:10.123456",
            "rate": 44100,
            "channels": 1,
        }
        packet = pack_shm_packet(meta, audio_in.tobytes())

        consumer = ShmAudioConsumer(target_sample_rate=16000)
        parsed_meta, raw_audio = consumer.parse_packet(packet)
        info = consumer.extrair_metadados(parsed_meta)

        self.assertEqual(info["seq_id"], 42)
        self.assertEqual(info["captured_at"], "2026-11-27T11:03:10.123456")
        self.assertEqual(info["sample_rate"], 44100)
        self.assertEqual(info["channels"], 1)
        self.assertEqual(info["sample_format"], "S16LE")

        decoded, sr = consumer.decodificar_audio(
            raw_audio,
            sample_rate=info["sample_rate"],
            channels=info["channels"],
            sample_format=info["sample_format"],
        )
        self.assertEqual(sr, 16000)
        self.assertEqual(decoded.dtype, np.float32)
        # 1024 amostras a 44100 Hz -> ~372 amostras a 16000 Hz
        self.assertAlmostEqual(len(decoded), round(1024 * 16000 / 44100), delta=2)

    def test_2_parse_e_decodificacao_schema_canonico_ods_p5_audio_chunk(self):
        """Valida o schema canônico 6c/SIS-2 com S16LE e F32LE."""
        # S16LE 16 kHz, 20 ms = 320 amostras
        samples_s16 = (np.ones(320) * 16384).astype("<i2")
        meta_s16 = {
            "schema": "ods.p5.audio_chunk",
            "producer": "P5",
            "captured_at": "2026-09-23T14:29:59.880Z",
            "source_id": "mic0",
            "session_id": "9c2a1f3e-4d5b-4c6a-9e8f-0a1b2c3d4e5f",
            "payload": {
                "chunk_index": 144639,
                "sample_rate": 16000,
                "channels": 1,
                "sample_format": "S16LE",
                "duration_ms": 20,
            },
        }
        consumer = ShmAudioConsumer(target_sample_rate=16000)
        parsed_meta, raw_audio = consumer.parse_packet(pack_shm_packet(meta_s16, samples_s16.tobytes()))
        info = consumer.extrair_metadados(parsed_meta)

        self.assertEqual(info["seq_id"], 144639)
        self.assertEqual(info["captured_at"], "2026-09-23T14:29:59.880Z")
        self.assertEqual(info["source_id"], "mic0")
        self.assertEqual(info["sample_format"], "S16LE")

        decoded, sr = consumer.decodificar_audio(
            raw_audio,
            sample_rate=info["sample_rate"],
            channels=info["channels"],
            sample_format=info["sample_format"],
        )
        self.assertEqual(sr, 16000)
        self.assertEqual(len(decoded), 320)
        self.assertTrue(np.allclose(decoded, 0.5, atol=1e-3))

        # F32LE estéreo -> mono
        stereo_f32 = np.array([[0.2, 0.6]] * 320, dtype="<f4").reshape(-1)
        meta_f32 = {
            "schema": "ods.p5.audio_chunk",
            "producer": "P5",
            "captured_at": "2026-09-23T14:29:59.900Z",
            "source_id": "mic0",
            "payload": {
                "chunk_index": 144640,
                "sample_rate": 16000,
                "channels": 2,
                "sample_format": "F32LE",
                "duration_ms": 20,
            },
        }
        parsed_meta2, raw_audio2 = consumer.parse_packet(pack_shm_packet(meta_f32, stereo_f32.tobytes()))
        info2 = consumer.extrair_metadados(parsed_meta2)
        decoded2, sr2 = consumer.decodificar_audio(
            raw_audio2,
            sample_rate=info2["sample_rate"],
            channels=info2["channels"],
            sample_format=info2["sample_format"],
        )
        self.assertEqual(sr2, 16000)
        self.assertEqual(len(decoded2), 320)
        self.assertTrue(np.allclose(decoded2, 0.4, atol=1e-5))

    def test_3_leitura_real_shared_memory_e_deduplicacao(self):
        """Cria um segmento POSIX SharedMemory real, publica 2 frames e valida leitura + deduplicação."""
        shm_name = f"test_i5_p5_{uuid.uuid4().hex[:8]}"
        shm_writer = shared_memory.SharedMemory(name=shm_name, create=True, size=16384)
        consumer = ShmAudioConsumer(shm_name=shm_name, shm_size=16384, target_sample_rate=16000)
        try:
            # Inicialmente zerado -> retorna None
            shm_writer.buf[:8] = struct.pack("<II", 0, 0)
            self.assertIsNone(consumer.read_next_chunk())

            # Publica frame 0
            pcm0 = (np.ones(320) * 8192).astype("<i2").tobytes()
            meta0 = {
                "schema": "ods.p5.audio_chunk",
                "producer": "P5",
                "captured_at": "2026-11-27T11:00:00.000Z",
                "source_id": "mic0",
                "payload": {
                    "chunk_index": 0,
                    "sample_rate": 16000,
                    "channels": 1,
                    "sample_format": "S16LE",
                    "duration_ms": 20,
                },
            }
            pkt0 = pack_shm_packet(meta0, pcm0)
            shm_writer.buf[: len(pkt0)] = pkt0

            res0 = consumer.read_next_chunk()
            self.assertIsNotNone(res0)
            audio0, sr0, info0 = res0
            self.assertEqual(sr0, 16000)
            self.assertEqual(len(audio0), 320)
            self.assertEqual(info0["seq_id"], 0)
            self.assertEqual(info0["captured_at"], "2026-11-27T11:00:00.000Z")

            # Segunda leitura do mesmo frame -> deduplicado (None)
            self.assertIsNone(consumer.read_next_chunk())

            # Publica frame 1 -> lido normalmente
            meta1 = dict(meta0)
            meta1["captured_at"] = "2026-11-27T11:00:00.020Z"
            meta1["payload"] = dict(meta0["payload"], chunk_index=1)
            pkt1 = pack_shm_packet(meta1, pcm0)
            shm_writer.buf[: len(pkt1)] = pkt1

            res1 = consumer.read_next_chunk()
            self.assertIsNotNone(res1)
            _, _, info1 = res1
            self.assertEqual(info1["seq_id"], 1)
            self.assertEqual(info1["captured_at"], "2026-11-27T11:00:00.020Z")
        finally:
            consumer.close()
            shm_writer.close()
            try:
                shm_writer.unlink()
            except FileNotFoundError:
                pass

    def test_4_config_shm_por_variavel_de_ambiente(self):
        """Garante que P5_SHM_NAME e P5_SHM_SIZE sobrescrevem o pipeline_config.yaml."""
        prev_name = os.environ.get("P5_SHM_NAME")
        prev_size = os.environ.get("P5_SHM_SIZE")
        try:
            os.environ["P5_SHM_NAME"] = "meu_p5_custom"
            os.environ["P5_SHM_SIZE"] = "32768"
            cfg = load_pipeline_config()
            self.assertEqual(cfg["shm"]["name"], "meu_p5_custom")
            self.assertEqual(cfg["shm"]["size_bytes"], 32768)
            consumer = ShmAudioConsumer.from_config(cfg)
            self.assertEqual(consumer.shm_name, "meu_p5_custom")
            self.assertEqual(consumer.shm_size, 32768)
        finally:
            if prev_name is None:
                os.environ.pop("P5_SHM_NAME", None)
            else:
                os.environ["P5_SHM_NAME"] = prev_name
            if prev_size is None:
                os.environ.pop("P5_SHM_SIZE", None)
            else:
                os.environ["P5_SHM_SIZE"] = prev_size

    def test_5_ring_buffer_p5_1b0d524_e_ordem_cronologica(self):
        """Valida leitura do buffer circular do P5 (1b0d524): 8 slots x 8 KB + horario_iso."""
        shm_name = f"test_ring_{uuid.uuid4().hex[:8]}"
        shm_writer = shared_memory.SharedMemory(name=shm_name, create=True, size=RING_TOTAL_SIZE)
        shm_writer.buf[:8] = struct.pack(RING_HEADER_FORMAT, 0)
        consumer = ShmAudioConsumer(shm_name=shm_name, shm_mode="auto", target_sample_rate=16000)
        try:
            consumer.connect(wait=False)
            self.assertEqual(consumer._active_mode, "ring")

            pcm = (np.ones(1024) * 12000).astype("<i2").tobytes()
            for fid in (1, 2, 3):
                meta = {
                    "frame_id": fid,
                    "timestamp_sistema_ns": 1733145600000000000 + fid * 23_000_000,
                    "horario_iso": f"2026-12-02T10:20:00.0{fid}0000",
                    "rate": 44100,
                    "channels": 1,
                }
                write_ring_slot(shm_writer.buf, fid, meta, pcm)

            lidos = []
            for _ in range(3):
                item = consumer.read_next_chunk()
                self.assertIsNotNone(item)
                audio, sr, info = item
                self.assertEqual(sr, 16000)
                lidos.append((info["seq_id"], info["captured_at"]))

            self.assertEqual([x[0] for x in lidos], [1, 2, 3])
            self.assertEqual(lidos[0][1], "2026-12-02T10:20:00.010000")
            # Sem novos frames -> None
            self.assertIsNone(consumer.read_next_chunk())
        finally:
            consumer.close()
            shm_writer.close()
            try:
                shm_writer.unlink()
            except FileNotFoundError:
                pass

    def test_6_reconexao_automatica_quando_shm_e_recriada(self):
        """Valida que o consumidor detecta mudança de inode e reconecta sem reiniciar o processo."""
        shm_name = f"test_reconn_{uuid.uuid4().hex[:8]}"
        shm1 = shared_memory.SharedMemory(name=shm_name, create=True, size=16384)
        consumer = ShmAudioConsumer(shm_name=shm_name, shm_mode="single", target_sample_rate=16000)
        shm2 = None
        try:
            pcm = (np.ones(320) * 8192).astype("<i2").tobytes()
            pkt1 = pack_shm_packet(
                {"frame_id": 10, "iso": "2026-12-02T10:00:00Z", "rate": 16000, "channels": 1},
                pcm,
            )
            shm1.buf[: len(pkt1)] = pkt1
            res1 = consumer.read_next_chunk()
            self.assertIsNotNone(res1)
            self.assertEqual(res1[2]["seq_id"], 10)

            # Remove e recria a SHM (novo inode, frame_id volta para 1)
            shm1.close()
            shm1.unlink()
            shm2 = shared_memory.SharedMemory(name=shm_name, create=True, size=16384)
            pkt2 = pack_shm_packet(
                {"frame_id": 1, "iso": "2026-12-02T10:05:00Z", "rate": 16000, "channels": 1},
                pcm,
            )
            shm2.buf[: len(pkt2)] = pkt2

            # Força checagem imediata de inode
            consumer._last_inode_check = 0.0
            res2 = consumer.read_next_chunk()
            self.assertIsNotNone(res2)
            self.assertEqual(res2[2]["seq_id"], 1)
            self.assertEqual(res2[2]["captured_at"], "2026-12-02T10:05:00Z")
        finally:
            consumer.close()
            try:
                shm1.close()
            except Exception:
                pass
            if shm2 is not None:
                shm2.close()
                try:
                    shm2.unlink()
                except FileNotFoundError:
                    pass

    def test_7_detector_loop_repeticao_whisper_fp16(self):
        """Valida corte de repetição infinita (palavras e frases longas) no decoder Whisper."""
        from src.TranscriptionWhisper import TranscritorWhisper

        self.assertEqual(_has_repetition_loop([10, 20, 30, 40]), 0)
        # Padrão de 2 tokens repetido 4 vezes no final -> remove 3 repetições (6 tokens)
        self.assertEqual(_has_repetition_loop([1, 2, 5, 6, 5, 6, 5, 6, 5, 6]), 6)
        # Token único repetido 4 vezes -> remove 3 tokens
        self.assertEqual(_has_repetition_loop([1, 2, 9, 9, 9, 9]), 3)
        # Frase de 11 tokens repetida 2 vezes seguidas (ex: "Léx. Eu quero uma Coca-cola." x2) -> corta a 2ª
        frase_11 = list(range(100, 111))
        self.assertEqual(_has_repetition_loop(frase_11 + frase_11), 11)
        # Camada textual de deduplicação
        repetido = " ".join(["Léx. Eu quero uma Coca-cola."] * 7)
        self.assertEqual(
            TranscritorWhisper._remover_repeticoes_texto(repetido),
            "Léx. Eu quero uma Coca-cola.",
        )

    def test_8_resource_tracker_nao_apaga_segmento_p5_ao_sair(self):
        """
        Garante que ao encerrar o processo consumidor I5, o resource_tracker do Python
        NÃO apaga o segmento `/dev/shm/<name>` pertencente ao P5.
        """
        import subprocess

        shm_name = f"test_p5_rt_{uuid.uuid4().hex[:8]}"
        shm = shared_memory.SharedMemory(name=shm_name, create=True, size=RING_TOTAL_SIZE)
        try:
            code = (
                "from src.shm_audio_consumer import ShmAudioConsumer; "
                f"c = ShmAudioConsumer(shm_name='{shm_name}', shm_mode='ring'); "
                "c.connect(wait=False); "
                "c.close()"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            # O segmento do P5 DEVE continuar existindo após o término do processo filho!
            self.assertTrue(
                os.path.exists(f"/dev/shm/{shm_name}"),
                f"Segmento /dev/shm/{shm_name} foi apagado indevidamente pelo resource_tracker!",
            )
        finally:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def test_9_reamostragem_44100_para_16000_com_estado_sem_deriva_e_alta_snr(self):
        """
        Valida que a reamostragem contínua bloco a bloco (1024 amostras @ 44,1 kHz -> 16 kHz)
        elimina a deriva temporal (< 0,01%) e mantém SNR > 45 dB sem cliques nas emendas.
        """
        src_sr = 44100
        dst_sr = 16000
        n_blocks = 100
        block_size = 1024
        total_in = n_blocks * block_size

        t = np.arange(total_in, dtype=np.float64) / src_sr
        sine_in = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
        pcm_in = (sine_in * 32767.0).astype("<i2")

        consumer = ShmAudioConsumer(target_sample_rate=dst_sr)
        out_chunks = []
        for i in range(n_blocks):
            blk = pcm_in[i * block_size : (i + 1) * block_size]
            dec, sr = consumer.decodificar_audio(
                blk.tobytes(),
                sample_rate=src_sr,
                channels=1,
                sample_format="S16LE",
            )
            self.assertEqual(sr, dst_sr)
            out_chunks.append(dec)

        out = np.concatenate(out_chunks)
        expected_len = total_in * dst_sr / src_sr
        drift_pct = abs(len(out) - expected_len) / expected_len * 100.0
        self.assertLess(drift_pct, 0.01, f"Deriva temporal excessiva: {drift_pct:.4f}%")

        # Mede SNR da senoide pura de 1 kHz reconstruída (descartando transiente inicial de 200 amostras)
        seg = out[200:-200].astype(np.float64)
        t_out = np.arange(len(seg), dtype=np.float64) / dst_sr
        basis = np.column_stack([np.sin(2.0 * np.pi * 1000.0 * t_out), np.cos(2.0 * np.pi * 1000.0 * t_out)])
        coeffs, _, _, _ = np.linalg.lstsq(basis, seg, rcond=None)
        fitted = basis @ coeffs
        err = seg - fitted
        snr_db = 10.0 * np.log10(np.mean(fitted**2) / (np.mean(err**2) + 1e-12))
        self.assertGreater(snr_db, 45.0, f"SNR nas emendas abaixo do esperado: {snr_db:.2f} dB")


if __name__ == "__main__":
    unittest.main()
