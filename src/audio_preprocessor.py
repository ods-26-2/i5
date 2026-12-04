"""
Módulo de pré-processamento de áudio, atenuação adaptativa de ruído e normalização
automática de ganho (AGC) para o componente I5.
Executado 100% em CPU com baixo custo computacional para respeitar restrições da Jetson.
"""

from typing import Optional
import numpy as np
from scipy import signal


class AudioPreprocessor:
    """
    Pré-processador de sinal de áudio responsável por:
    1. Conversão mono float32 [-1.0, 1.0];
    2. Filtragem passa-banda contínua (stateful `sosfilt` em streaming para evitar cliques
       nas bordas dos chunks de 100ms, e `sosfiltfilt` em arquivos completos);
    3. Subtração espectral adaptativa (estimando o piso de ruído pelos quadros de menor
       energia, sem cortar o ataque inicial de "Lexie");
    4. Normalização Automática de Ganho (AGC) por lote de fala antes do Whisper.
    """

    def __init__(
        self,
        target_sample_rate: int = 16000,
        lowcut: float = 100.0,
        highcut: float = 7000.0,
        filter_order: int = 5,
        enable_spectral_subtraction: bool = True,
        spectral_floor: float = 0.18,
        target_rms: float = 0.08,
        max_gain: float = 6.0,
    ):
        self.target_sample_rate = target_sample_rate
        self.lowcut = lowcut
        self.highcut = highcut
        self.filter_order = filter_order
        self.enable_spectral_subtraction = enable_spectral_subtraction
        self.spectral_floor = spectral_floor
        self.target_rms = target_rms
        self.max_gain = max_gain

        nyquist = 0.5 * target_sample_rate
        low = max(0.005, min(0.95, lowcut / nyquist))
        high = max(low + 0.05, min(0.99, highcut / nyquist))
        self.sos = signal.butter(filter_order, [low, high], btype="band", output="sos")
        self._zi_template = signal.sosfilt_zi(self.sos)
        self._zi: Optional[np.ndarray] = None

    def reset_state(self) -> None:
        """Reinicia o estado contínuo do filtro IIR entre sessões de streaming."""
        self._zi = None

    def to_mono_float32(self, audio: np.ndarray) -> np.ndarray:
        """Converte o array de áudio para formato mono em float32 normalizado (-1.0 a 1.0)."""
        if not isinstance(audio, np.ndarray):
            audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            if audio.shape[0] < audio.shape[1]:
                audio = np.mean(audio, axis=0)
            else:
                audio = np.mean(audio, axis=1)

        if np.issubdtype(audio.dtype, np.integer):
            max_val = float(np.iinfo(audio.dtype).max)
            audio = audio.astype(np.float32) / max_val
        else:
            audio = audio.astype(np.float32)

        return np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)

    def apply_bandpass(self, audio: np.ndarray, stateful: Optional[bool] = None) -> np.ndarray:
        """
        Aplica filtro passa-banda Butterworth.
        - Em chunks curtos de streaming (<= 2s), mantém estado contínuo (`sosfilt` com `zi`)
          para eliminar descontinuidades/estalos a cada 100ms.
        - Em áudios longos offline (> 2s), usa `sosfiltfilt` de fase zero.
        """
        if len(audio) == 0:
            return audio

        use_stateful = stateful if stateful is not None else (len(audio) <= self.target_sample_rate * 2)
        if use_stateful:
            if self._zi is None:
                self._zi = self._zi_template * float(audio[0])
            filtered, self._zi = signal.sosfilt(self.sos, audio, zi=self._zi)
            return filtered.astype(np.float32)

        if len(audio) < 32:
            filtered = signal.sosfilt(self.sos, audio)
            return filtered.astype(np.float32)

        filtered = signal.sosfiltfilt(self.sos, audio)
        return filtered.astype(np.float32)

    def apply_spectral_subtraction(
        self,
        audio: np.ndarray,
        noise_percentile: float = 20.0,
        oversubtraction: float = 1.25,
    ) -> np.ndarray:
        """
        Atenuação suave de ruído de fundo baseada em gating espectral (tipo Wiener suave):
        Estima o perfil de ruído pelos frames de menor energia do lote (percentil 20%),
        preservando as consoantes iniciais de "Lexie" mesmo se a fala começar no frame 0.
        """
        n_samples = len(audio)
        n_fft = 512
        hop_length = 160

        if n_samples < n_fft * 2:
            return audio

        _, _, stft_matrix = signal.stft(
            audio,
            fs=self.target_sample_rate,
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
        )

        magnitude = np.abs(stft_matrix)
        phase = np.angle(stft_matrix)

        # Estima o piso de ruído usando os quadros mais silenciosos (ignorando zeros digitais puros).
        # Se mais de 50% do áudio já for silêncio digital puro, não há ruído estacionário de fundo
        # (evita estimar a própria fala como ruído e subtrair fala de si mesma).
        frame_energies = np.mean(magnitude, axis=0)
        non_zero_energies = frame_energies[frame_energies > 1e-6]
        if len(non_zero_energies) == 0 or len(non_zero_energies) < 0.5 * len(frame_energies):
            return audio

        cutoff_energy = np.percentile(non_zero_energies, noise_percentile)
        quiet_mask = (frame_energies > 1e-6) & (frame_energies <= cutoff_energy)
        if np.any(quiet_mask):
            noise_profile = np.median(magnitude[:, quiet_mask], axis=1, keepdims=True)
        else:
            noise_profile = np.percentile(magnitude, noise_percentile, axis=1, keepdims=True)

        if float(np.mean(noise_profile)) < 1e-5:
            return audio

        # Ganho espectral suave (evita artefatos metálicos / musical noise que confundem o Whisper)
        snr_est = np.maximum(0.0, magnitude - oversubtraction * noise_profile) / (magnitude + 1e-8)
        gain = np.clip(snr_est, self.spectral_floor, 1.0)

        # Suavização leve do ganho no tempo (média móvel de 3 frames) para preservar fonemas curtos
        if gain.shape[1] >= 3:
            gain[:, 1:-1] = 0.25 * gain[:, :-2] + 0.50 * gain[:, 1:-1] + 0.25 * gain[:, 2:]

        clean_stft = (magnitude * gain) * np.exp(1j * phase)
        _, clean_audio = signal.istft(
            clean_stft,
            fs=self.target_sample_rate,
            nperseg=n_fft,
            noverlap=n_fft - hop_length,
        )

        clean_audio = clean_audio[:n_samples]
        if len(clean_audio) < n_samples:
            clean_audio = np.pad(clean_audio, (0, n_samples - len(clean_audio)))

        return clean_audio.astype(np.float32)

    def normalize_speech_gain(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalização Automática de Ganho (AGC) sobre os quadros ativos de voz:
        amplifica microfones baixos para `target_rms` sem amplificar silêncio puro.
        """
        if len(audio) == 0 or self.target_rms <= 0:
            return audio

        # Mede o RMS dos 30% frames mais fortes (a voz principal em primeiro plano)
        frame_len = 400  # 25ms a 16kHz
        if len(audio) >= frame_len * 2:
            n_frames = len(audio) // frame_len
            frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
            frame_rms = np.sqrt(np.mean(frames**2, axis=1))
            active_rms = float(np.percentile(frame_rms, 75))
        else:
            active_rms = float(np.sqrt(np.mean(audio**2)))

        # Não amplifica ruído térmico/silêncio puro (< 0.003)
        if active_rms < 0.003:
            return audio

        gain = min(self.max_gain, self.target_rms / active_rms)
        # Só aplica ajuste se o sinal estiver baixo ou estourado
        if 0.85 <= gain <= 1.15:
            return audio

        boosted = audio * gain
        peak = float(np.max(np.abs(boosted)))
        if peak > 0.95:
            boosted = boosted * (0.95 / peak)
        return boosted.astype(np.float32)

    def enhance_batch(self, audio: np.ndarray) -> np.ndarray:
        """
        Refina um lote completo de fala isolado pelo VAD antes de enviá-lo ao KWS/Whisper:
        aplica subtração espectral adaptativa + normalização de ganho (AGC).
        """
        audio = self.to_mono_float32(audio)
        if len(audio) == 0:
            return audio
        if self.enable_spectral_subtraction and len(audio) >= 1024:
            audio = self.apply_spectral_subtraction(audio)
        audio = self.normalize_speech_gain(audio)
        return audio

    def process(self, audio: np.ndarray, apply_noise_reduction: bool = True) -> np.ndarray:
        """
        Pré-processamento rápido por chunk (CPU) antes do VAD:
        - Para chunks curtos de streaming (<= 1s), aplica passa-banda contínuo (sem subtração
          espectral por chunk de 100ms, que distorceria a fala; a limpeza espectral ocorre no lote completo).
        - Para áudios completos (> 1s), aplica passa-banda + subtração espectral se habilitada.
        """
        audio = self.to_mono_float32(audio)
        audio = self.apply_bandpass(audio)

        if (
            apply_noise_reduction
            and self.enable_spectral_subtraction
            and len(audio) >= self.target_sample_rate
        ):
            audio = self.apply_spectral_subtraction(audio)

        return audio
