"""
Módulo de carregamento e validação de configurações do Componente I5.
Gerencia a leitura do arquivo YAML com fallback seguro e fusão de parâmetros CLI.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import copy
import os
import yaml

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline_config.yaml"

DEFAULT_CONFIG: Dict[str, Any] = {
    "audio": {
        "sample_rate": 16000,
        "chunk_duration_ms": 100,
        "simulate_realtime": False,
    },
    "shm": {
        "name": "jetson_audio_ring_shm",
        "mode": "auto",
        "size_bytes": 65544,
        "poll_interval_ms": 5,
        "retry_interval_s": 1.0,
    },
    "kafka": {
        "bootstrap_servers": "34.66.235.91:9093",
        "group_id": "i5-transcritor",
        "topic_input": "ods.p5.audio_chunk",
        "auto_offset_reset": "latest",
        "poll_timeout_s": 1.0,
        "enable_auto_commit": True,
    },
    "preprocessor": {
        "apply_noise_filter": True,
        "enable_spectral_subtraction": True,
        "lowcut_hz": 100.0,
        "highcut_hz": 7000.0,
        "filter_order": 5,
        "target_rms": 0.08,
    },
    "vad": {
        "speech_threshold": 0.45,
        "negative_threshold_offset": 0.15,
        "silence_threshold_ms": 650,
        "pre_speech_pad_ms": 350,
        "post_speech_pad_ms": 250,
        "min_speech_duration_ms": 250,
        "background_drop_ratio": 0.35,
        "max_speech_duration_s": 10.0,
        "use_onnx": True,
    },
    "whisper": {
        "model_name": "openai/whisper-small",
        "language": "portuguese",
        "task": "transcribe",
        "device": "auto",
        "torch_dtype": "float16",
    },
    "output": {
        "log_level": "INFO",
        "print_inference_time": True,
        "min_confidence_warning": 0.50,
        "save_json": True,
        "json_dir": "jsons_gerados",
    },
}


def _deep_merge(target: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    """
    Mescla recursivamente dicionários preservando as chaves padrão caso omitidas.
    """
    for key, value in source.items():
        if isinstance(value, dict) and key in target and isinstance(target[key], dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value
    return target


def load_pipeline_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Carrega o arquivo YAML de configuração. Caso não seja encontrado ou haja chaves
    faltantes, completa automaticamente com os defaults pré-estabelecidos.
    """
    config = copy.deepcopy(DEFAULT_CONFIG)

    resolved_path: Optional[Path] = None
    if config_path:
        p = Path(config_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        resolved_path = p
    elif DEFAULT_CONFIG_PATH.exists():
        resolved_path = DEFAULT_CONFIG_PATH

    if resolved_path and resolved_path.exists():
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                user_yaml = yaml.safe_load(f)
                if isinstance(user_yaml, dict):
                    _deep_merge(config, user_yaml)
                    config["_config_file"] = str(resolved_path)
        except Exception as e:
            print(f"[I5 - Config] Aviso ao ler '{resolved_path}': {e}. Usando defaults.")
            config["_config_file"] = None
    else:
        config["_config_file"] = None

    # Variáveis de ambiente sobrescrevem o YAML (env > YAML > default)
    env_shm_name = os.getenv("P5_SHM_NAME", "").strip()
    if env_shm_name:
        config.setdefault("shm", {})["name"] = env_shm_name
    env_shm_mode = os.getenv("P5_SHM_MODE", "").strip()
    if env_shm_mode:
        config.setdefault("shm", {})["mode"] = env_shm_mode
    env_shm_size = os.getenv("P5_SHM_SIZE", "").strip()
    if env_shm_size:
        config.setdefault("shm", {})["size_bytes"] = int(env_shm_size)

    env_broker = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "").strip()
    if env_broker:
        config.setdefault("kafka", {})["bootstrap_servers"] = env_broker
    env_topic_in = os.getenv("KAFKA_TOPIC_INPUT", "").strip()
    if env_topic_in:
        config.setdefault("kafka", {})["topic_input"] = env_topic_in
    env_group_id = os.getenv("KAFKA_GROUP_ID", "").strip()
    if env_group_id:
        config.setdefault("kafka", {})["group_id"] = env_group_id

    return config
