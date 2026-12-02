"""
Módulo de segmentação de áudio e Voice Activity Detection (VAD) para o componente I5.
Integra o Silero VAD operando 100% offline em CPU via ONNX Runtime para proteger a GPU
e fatiar fluxos contínuos de áudio em batches de fala com timestamps preservados.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
import importlib.util
import os
from pathlib import Path
from typing import Deque, Generator, List, Optional, Union
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import torch
except ImportError:
    torch = None

try:
    from silero_vad import load_silero_vad
except ImportError:
    load_silero_vad = None


class _PureOnnxSileroVAD:
    """
    Wrapper leve do Silero VAD v5 executando 100% via `onnxruntime` + `numpy`,
    sem nenhuma dependência de PyTorch (`torch`) ou do pacote `silero-vad`.
    Ideal para a imagem enxuta da Jetson (TensorRT runtime sem PyTorch).
    """

    def __init__(self, onnx_path: Union[str, Path]):
        if ort is None:
            raise ImportError("onnxruntime não está instalado.")
        self.onnx_path = str(onnx_path)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            self.onnx_path,
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._last_sr = 0

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
        self._context = np.zeros((batch_size, 0), dtype=np.float32)
        self._last_sr = 0

    def __call__(self, chunk: np.ndarray, sr: int = 16000) -> float:
        x = np.asarray(chunk, dtype=np.float32)
        if x.ndim == 1:
            x = x[np.newaxis, :]
        batch_size = x.shape[0]
        context_size = 64 if sr == 16000 else 32

        if self._last_sr and self._last_sr != sr:
            self.reset_states(batch_size)
        if self._state.shape[1] != batch_size:
            self.reset_states(batch_size)
        if self._context.shape[1] != context_size:
            self._context = np.zeros((batch_size, context_size), dtype=np.float32)

        x_with_ctx = np.concatenate([self._context, x], axis=1)
        ort_inputs = {
            "input": x_with_ctx.astype(np.float32, copy=False),
            "state": self._state,
            "sr": np.array(sr, dtype=np.int64),
        }
        out, state_n = self.session.run(None, ort_inputs)
        self._state = state_n
        self._context = x_with_ctx[:, -context_size:]
        self._last_sr = sr
        return float(out[0][0])


def _find_silero_onnx_path() -> Optional[Path]:
    """Localiza `silero_vad.onnx` em caminhos padrão do container, projeto ou pacote."""
    candidates: List[Path] = []
    env_path = os.getenv("SILERO_VAD_ONNX_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))

    project_root = Path(__file__).resolve().parent.parent
    candidates.extend([
        Path("/app/models/silero_vad.onnx"),
        project_root / "models" / "silero_vad.onnx",
        project_root / "src" / "models" / "silero_vad.onnx",
    ])

    # Localiza dentro do pacote silero_vad sem precisar importar torch
    try:
        spec = importlib.util.find_spec("silero_vad")
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                candidates.append(Path(loc) / "data" / "silero_vad.onnx")
    except Exception:
        pass

    for path in candidates:
        if path.is_file():
            return path
    return None


class VADState(Enum):
    SILENCE = "SILENCE"
    SPEAKING = "SPEAKING"


@dataclass
class AudioBatch:
    """
    Representa um lote isolado de fala pronto para inferência no ASR (Whisper).
    """
    batch_index: int
    audio: np.ndarray  # Array 1D float32 a 16kHz
    start_time: float  # Timestamp relativo de início em segundos
    end_time: float    # Timestamp relativo de término em segundos
    duration: float    # Duração total em segundos
    sample_rate: int = 16000
    start_at: Optional[str] = None  # Timestamp absoluto ISO 8601 (derivado de captured_at de P5)
    end_at: Optional[str] = None    # Timestamp absoluto ISO 8601
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        base = (
            f"AudioBatch(index={self.batch_index}, "
            f"start={self.start_time:.3f}s, end={self.end_time:.3f}s, "
            f"duration={self.duration:.3f}s, samples={len(self.audio)}"
        )
        if self.start_at:
            base += f", start_at='{self.start_at}'"
        base += ")"
        return base


class VADSegmenter:
    """
    Segmentador de fluxo contínuo de áudio baseado em Silero VAD e máquina de estados.
    """

    CHUNK_SIZE = 512  # Amostras por frame exigido pelo Silero VAD a 16kHz (32ms)

    def __init__(
        self,
        sample_rate: int = 16000,
        speech_threshold: float = 0.45,
        silence_threshold_ms: int = 650,
        pre_speech_pad_ms: int = 350,
        post_speech_pad_ms: int = 250,
        min_speech_duration_ms: int = 250,
        use_onnx: bool = True,
        background_drop_ratio: float = 0.35,
        max_speech_duration_s: float = 10.0,
        min_trigger_snr: float = 1.6,
    ):
        """
        Inicializa o segmentador VAD com separação entre voz em primeiro plano e vozes de fundo.

        Args:
            sample_rate: Taxa de amostragem (padrão 16000 Hz).
            speech_threshold: Limiar de probabilidade do Silero VAD para detectar fala.
            silence_threshold_ms: Tempo de silêncio consecutivo (ms) para fechar o batch.
            pre_speech_pad_ms: Duração de áudio pré-fala (ms) mantida no buffer de pre-roll.
            post_speech_pad_ms: Duração de áudio pós-fala (ms) para evitar cortes abruptos.
            min_speech_duration_ms: Duração mínima de fala para aceitar o batch e descartar ruídos curtos.
            use_onnx: Se verdadeiro, usa ONNX Runtime (recomendado para máxima performance em CPU).
            background_drop_ratio: Razão de energia abaixo do pico do locutor principal (ex: 0.25 = -12 dB)
                                   abaixo da qual vozes distantes de fundo não impedem o fechamento do lote.
            max_speech_duration_s: Duração máxima contínua (s) para forçar emissão em ambientes ruidosos.
            min_trigger_snr: Razão mínima sobre o ruído ambiente para iniciar captura em salas barulhentas.
        """
        if sample_rate != 16000:
            raise ValueError(f"Silero VAD requer sample_rate=16000 Hz, recebido: {sample_rate}")

        self.sample_rate = sample_rate
        self.speech_threshold = speech_threshold
        self.negative_threshold = max(0.15, speech_threshold - 0.15)  # Histerese
        self.silence_threshold_samples = int(sample_rate * silence_threshold_ms / 1000)
        self.pre_pad_samples = int(sample_rate * pre_speech_pad_ms / 1000)
        self.post_pad_samples = int(sample_rate * post_speech_pad_ms / 1000)
        self.min_speech_samples = int(sample_rate * min_speech_duration_ms / 1000)
        self.background_drop_ratio = float(background_drop_ratio)
        self.max_speech_samples = int(sample_rate * max_speech_duration_s) if max_speech_duration_s > 0 else 0
        self.min_trigger_snr = float(min_trigger_snr)

        # Número de chunks no buffer circular de pre-roll
        self.max_pre_roll_chunks = max(1, int(np.ceil(self.pre_pad_samples / self.CHUNK_SIZE)))
        self.post_pad_chunks = int(np.ceil(self.post_pad_samples / self.CHUNK_SIZE))

        # Carrega Silero VAD offline (prioriza ONNX Runtime puro sem PyTorch; fallback para pacote silero_vad)
        self.use_onnx = use_onnx
        self.model = None
        self.vad_backend = "energy_fallback"

        if use_onnx and ort is not None:
            onnx_file = _find_silero_onnx_path()
            if onnx_file is not None:
                try:
                    self.model = _PureOnnxSileroVAD(onnx_file)
                    self.vad_backend = "silero_onnx_pure"
                except Exception:
                    self.model = None

        if self.model is None and load_silero_vad is not None and torch is not None:
            try:
                self.model = load_silero_vad(onnx=use_onnx)
                self.vad_backend = "silero_torch"
            except Exception:
                self.model = None

        # Estado da máquina e rastreamento adaptativo de energia (locutor próximo vs. vozes de fundo)
        self.state = VADState.SILENCE
        self.pre_roll_buffer: Deque[np.ndarray] = deque(maxlen=self.max_pre_roll_chunks)
        self.current_speech_chunks: List[np.ndarray] = []
        self.last_speech_chunk_idx: int = 0
        self.consecutive_silence_samples: int = 0
        self._ambient_rms_ema: float = 0.002
        self._foreground_rms_ema: float = 0.0
        self._quiet_frames_seen: int = 0

        # Base de tempo e contagem de amostras
        self.total_processed_samples: int = 0
        self.batch_start_sample: int = 0
        self.batch_counter: int = 0
        self.base_timestamp: float = 0.0

        # Ancoragem de tempo absoluto (P5 captured_at)
        self.first_captured_at: Optional[datetime] = None
        self.captured_at_reference_sample: int = 0

        # Buffer para dados que não completam múltiplos de CHUNK_SIZE
        self.leftover_samples: np.ndarray = np.empty(0, dtype=np.float32)

    @staticmethod
    def _parse_captured_at(val: Optional[Union[str, datetime, float, int]]) -> Optional[datetime]:
        """
        Converte timestamp captured_at (ISO 8601, datetime ou epoch) em datetime UTC com timezone.
        """
        if val is None:
            return None
        if isinstance(val, datetime):
            if val.tzinfo is None:
                return val.replace(tzinfo=timezone.utc)
            return val
        if isinstance(val, (int, float)):
            return datetime.fromtimestamp(val, tz=timezone.utc)
        if isinstance(val, str):
            val_str = val.strip()
            try:
                clean_str = val_str.replace("Z", "+00:00")
                dt = datetime.fromisoformat(clean_str)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                try:
                    f = float(val_str)
                    return datetime.fromtimestamp(f, tz=timezone.utc)
                except ValueError:
                    return None
        return None

    def reset(self, base_timestamp: float = 0.0) -> None:
        """
        Reinicia o estado interno do segmentador e do modelo Silero VAD.
        """
        if self.model is not None and hasattr(self.model, "reset_states"):
            self.model.reset_states()
        self.state = VADState.SILENCE
        self.pre_roll_buffer.clear()
        self.current_speech_chunks.clear()
        self.last_speech_chunk_idx = 0
        self.consecutive_silence_samples = 0
        self._ambient_rms_ema = 0.002
        self._foreground_rms_ema = 0.0
        self._quiet_frames_seen = 0
        self.total_processed_samples = 0
        self.batch_start_sample = 0
        self.batch_counter = 0
        self.base_timestamp = base_timestamp
        self.first_captured_at = None
        self.captured_at_reference_sample = 0
        self.leftover_samples = np.empty(0, dtype=np.float32)

    def _evaluate_chunk(self, chunk: np.ndarray) -> float:
        """
        Submete um chunk de 512 amostras ao Silero VAD (ONNX puro ou PyTorch) ou calcula energia RMS.
        """
        if self.model is not None:
            if isinstance(self.model, _PureOnnxSileroVAD):
                return self.model(chunk, self.sample_rate)
            if torch is not None:
                chunk_tensor = torch.from_numpy(chunk)
                prob = self.model(chunk_tensor, self.sample_rate).item()
                return prob
        # Fallback leve baseado em energia RMS (último recurso se não houver modelo ONNX)
        rms = float(np.sqrt(np.mean(chunk**2)))
        return min(1.0, rms * 15.0)

    def _create_batch(self) -> Optional[AudioBatch]:
        """
        Fecha o batch de áudio acumulado e valida o critério de duração mínima.
        """
        if not self.current_speech_chunks:
            return None

        # Trunca o silêncio excedente preservando o padding pós-fala configurado
        keep_chunks = min(
            len(self.current_speech_chunks),
            self.last_speech_chunk_idx + self.post_pad_chunks,
        )
        kept_chunks = self.current_speech_chunks[:keep_chunks]
        if not kept_chunks:
            return None

        batch_audio = np.concatenate(kept_chunks)

        # Descarta se a fala útil for menor que a duração mínima (proteção de GPU contra estalos)
        if len(batch_audio) < self.min_speech_samples:
            return None

        self.batch_counter += 1
        start_time = self.base_timestamp + (self.batch_start_sample / self.sample_rate)
        duration = len(batch_audio) / self.sample_rate
        end_time = start_time + duration

        # Ancoragem do timestamp absoluto (start_at) derivado de captured_at de P5
        start_at_str: Optional[str] = None
        end_at_str: Optional[str] = None
        if self.first_captured_at is not None:
            offset_sec = (self.batch_start_sample - self.captured_at_reference_sample) / self.sample_rate
            start_at_dt = self.first_captured_at + timedelta(seconds=offset_sec)
            end_at_dt = start_at_dt + timedelta(seconds=duration)
            start_at_str = start_at_dt.isoformat()
            end_at_str = end_at_dt.isoformat()

        metadata_dict = {
            "trimmed_silence_samples": self.consecutive_silence_samples,
            "chunks_count": len(kept_chunks),
        }
        if start_at_str:
            metadata_dict["start_at"] = start_at_str
            metadata_dict["end_at"] = end_at_str

        return AudioBatch(
            batch_index=self.batch_counter,
            audio=batch_audio,
            start_time=start_time,
            end_time=end_time,
            duration=duration,
            sample_rate=self.sample_rate,
            start_at=start_at_str,
            end_at=end_at_str,
            metadata=metadata_dict,
        )

    def push_audio(
        self,
        audio_chunk: np.ndarray,
        captured_at: Optional[Union[str, datetime, float, int]] = None,
    ) -> List[AudioBatch]:
        """
        Ingere um bloco de áudio de qualquer tamanho (streaming), divide em frames de 512
        amostras e retorna batches finalizados quando o silêncio atinge o limiar.
        Se captured_at for fornecido, ancora a base temporal de início de fala (start_at).
        """
        parsed_captured = self._parse_captured_at(captured_at)
        if parsed_captured is not None and self.first_captured_at is None:
            self.first_captured_at = parsed_captured
            self.captured_at_reference_sample = self.total_processed_samples

        if not isinstance(audio_chunk, np.ndarray) or audio_chunk.dtype != np.float32:
            audio_chunk = np.asarray(audio_chunk, dtype=np.float32)

        # Concatena com sobra de chamada anterior se houver
        if len(self.leftover_samples) > 0:
            audio_chunk = np.concatenate([self.leftover_samples, audio_chunk])
            self.leftover_samples = np.empty(0, dtype=np.float32)

        n_samples = len(audio_chunk)
        batches: List[AudioBatch] = []

        if n_samples < self.CHUNK_SIZE:
            self.leftover_samples = audio_chunk
            return batches

        # Processa chunks de 512 amostras
        n_chunks = n_samples // self.CHUNK_SIZE
        remainder = n_samples % self.CHUNK_SIZE
        if remainder > 0:
            self.leftover_samples = audio_chunk[-remainder:]

        for i in range(n_chunks):
            start_idx = i * self.CHUNK_SIZE
            end_idx = start_idx + self.CHUNK_SIZE
            chunk = audio_chunk[start_idx:end_idx]

            chunk_sample_pos = self.total_processed_samples
            self.total_processed_samples += self.CHUNK_SIZE

            chunk_rms = float(np.sqrt(np.mean(chunk * chunk)))
            prob = self._evaluate_chunk(chunk)

            if self.state == VADState.SILENCE:
                # Exige que a voz tenha energia acima de conversas muito distantes/sussurros de fundo
                snr_ok = (
                    chunk_rms >= max(0.003, self._ambient_rms_ema * self.min_trigger_snr)
                    or prob >= min(0.85, self.speech_threshold + 0.25)
                )
                if prob >= self.speech_threshold and snr_ok:
                    # Início da fala detectada!
                    self.state = VADState.SPEAKING
                    pre_roll_samples = len(self.pre_roll_buffer) * self.CHUNK_SIZE
                    self.batch_start_sample = chunk_sample_pos - pre_roll_samples
                    self.current_speech_chunks = list(self.pre_roll_buffer)
                    self.current_speech_chunks.append(chunk)
                    self.last_speech_chunk_idx = len(self.current_speech_chunks)
                    self.consecutive_silence_samples = 0
                    self._foreground_rms_ema = chunk_rms
                    self.pre_roll_buffer.clear()
                else:
                    # Atualiza piso de ruído/murmúrio ambiente suavemente enquanto em silêncio
                    self._ambient_rms_ema = 0.92 * self._ambient_rms_ema + 0.08 * chunk_rms
                    if chunk_rms < 0.0015:
                        self._quiet_frames_seen += 1
                    self.pre_roll_buffer.append(chunk)

            elif self.state == VADState.SPEAKING:
                # Ambiente tem ruído/conversa de fundo se _ambient_rms_ema >= 0.003 OU se o microfone
                # já ligou direto no meio de conversa contínua (sem nunca ter visto silêncio real).
                is_clean_studio_silence = (self._quiet_frames_seen >= 15 and self._ambient_rms_ema < 0.002)
                has_noisy_background = not is_clean_studio_silence

                # Se o ambiente já tinha conversa baixa de fundo e o buffer abriu nesse murmúrio,
                # quando entra a voz forte do cliente (> 3.2x o nível anterior), descarta o murmúrio
                # anterior preservando apenas o pre-roll de 350ms do cliente!
                if (
                    has_noisy_background
                    and self.background_drop_ratio > 0.0
                    and len(self.current_speech_chunks) > self.max_pre_roll_chunks + 8
                    and self._foreground_rms_ema > 0.0
                    and chunk_rms > max(0.03, self._foreground_rms_ema * 3.2)
                    and prob >= self.speech_threshold
                ):
                    keep_pre = self.current_speech_chunks[-self.max_pre_roll_chunks :]
                    self.current_speech_chunks = list(keep_pre)
                    self.batch_start_sample = chunk_sample_pos - (len(keep_pre) * self.CHUNK_SIZE)
                    self._foreground_rms_ema = chunk_rms
                    self.consecutive_silence_samples = 0

                self.current_speech_chunks.append(chunk)

                # Gate de primeiro plano: quando há ruído/vozes de fundo reais no ambiente,
                # fecha o lote assim que a energia cai de volta ao patamar de fundo (< 22% da voz principal).
                foreground_energy_ok = (
                    not has_noisy_background
                    or self.background_drop_ratio <= 0.0
                    or self._foreground_rms_ema < 0.025
                    or chunk_rms >= (self._foreground_rms_ema * self.background_drop_ratio)
                )

                if prob >= self.negative_threshold and foreground_energy_ok:
                    # Locução principal ativa: atualiza EMA da energia da voz principal
                    self._foreground_rms_ema = 0.85 * self._foreground_rms_ema + 0.15 * chunk_rms
                    self.last_speech_chunk_idx = len(self.current_speech_chunks)
                    self.consecutive_silence_samples = 0
                else:
                    # Frame silencioso ou apenas conversa distante ao fundo
                    self.consecutive_silence_samples += self.CHUNK_SIZE

                current_samples = len(self.current_speech_chunks) * self.CHUNK_SIZE
                reached_max_duration = (
                    self.max_speech_samples > 0 and current_samples >= self.max_speech_samples
                )

                if self.consecutive_silence_samples >= self.silence_threshold_samples or reached_max_duration:
                    batch = self._create_batch()
                    if batch is not None:
                        batches.append(batch)

                    # Atualiza piso ambiente caso tenha encerrado sobre ruído de fundo
                    if chunk_rms < self._foreground_rms_ema * 0.5:
                        self._ambient_rms_ema = 0.7 * self._ambient_rms_ema + 0.3 * chunk_rms

                    self.state = VADState.SILENCE
                    self.current_speech_chunks.clear()
                    self.last_speech_chunk_idx = 0
                    self.consecutive_silence_samples = 0
                    self._foreground_rms_ema = 0.0

        return batches

    def flush(self) -> Optional[AudioBatch]:
        """
        Finaliza qualquer batch pendente na máquina de estados (ex: término de arquivo ou interrupção de stream).
        """
        if self.state == VADState.SPEAKING and self.current_speech_chunks:
            batch = self._create_batch()
            self.state = VADState.SILENCE
            self.current_speech_chunks.clear()
            self.last_speech_chunk_idx = 0
            self.consecutive_silence_samples = 0
            return batch
        return None

    def process_full_audio(
        self,
        audio: np.ndarray,
        base_timestamp: float = 0.0,
        chunk_step_samples: int = 1024,
    ) -> List[AudioBatch]:
        """
        Processa um array de áudio completo simulando ingestão em streaming por blocos.
        """
        self.reset(base_timestamp=base_timestamp)
        all_batches: List[AudioBatch] = []

        total_len = len(audio)
        for offset in range(0, total_len, chunk_step_samples):
            chunk = audio[offset : offset + chunk_step_samples]
            batches = self.push_audio(chunk)
            all_batches.extend(batches)

        final_batch = self.flush()
        if final_batch is not None:
            all_batches.append(final_batch)

        return all_batches

