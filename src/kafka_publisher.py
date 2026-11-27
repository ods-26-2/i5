"""
Módulo de Publicação de Eventos no Barramento Kafka (Integração B1/B2 - Arquitetura 6c - Componente I5).

Implementa o produtor Kafka e o construtor/validador do contrato `ods.i5.transcript`
(perfil `EV-SINAL`, 12 campos no envelope + payload canônico):
- Envelope `EV-SINAL`:
  `message_type`, `message_id`, `schema`, `schema_version`, `producer`,
  `published_at`, `captured_at` (= `start_at`), `source_id`, `session_id`,
  `sequence`, `artifact_version`, `payload`.
- Payload `ods.i5.transcript`:
  `start_at`, `end_at`, `transcribed_text`, `normalized_text`,
  `language` (opcional, BCP-47), `confidence`, `uncertain`, `words` (opcional).
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import threading
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from confluent_kafka import Producer as ConfluentProducer
except ImportError:
    import sys
    from pathlib import Path

    _a7_site_packages = (
        Path(__file__).resolve().parent.parent.parent
        / "a7"
        / ".venv"
        / "lib"
        / "python3.12"
        / "site-packages"
    )
    if _a7_site_packages.exists() and str(_a7_site_packages) not in sys.path:
        sys.path.append(str(_a7_site_packages))
    try:
        from confluent_kafka import Producer as ConfluentProducer
    except ImportError:
        ConfluentProducer = None

logger = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP_SERVERS = "34.66.235.91:9093"
DEFAULT_TOPIC = "ods.i5.transcript"
DEFAULT_SCHEMA_VERSION = "1.0"
PRODUCER_ID = "I5"
DEFAULT_LANGUAGE_BCP47 = "pt-BR"

# Sessão padrão do processo atual (atualizada caso receba ods.session.started)
DEFAULT_SESSION_ID = os.getenv("ODS_SESSION_ID") or str(uuid.uuid4())
_SEQUENCE_LOCK = threading.Lock()
_SEQUENCE_BY_SESSION: Dict[str, int] = {}

# Os 12 campos obrigatórios do perfil EV-SINAL (6 fixos + 5 de sinal + payload)
CAMPOS_OBRIGATORIOS_ENVELOPE = [
    "message_type",
    "message_id",
    "schema",
    "schema_version",
    "producer",
    "published_at",
    "captured_at",
    "source_id",
    "session_id",
    "sequence",
    "artifact_version",
    "payload",
]

CAMPOS_OBRIGATORIOS_PAYLOAD = [
    "start_at",
    "end_at",
    "transcribed_text",
    "normalized_text",
    "confidence",
    "uncertain",
]

# Preenchimentos vocais não-semânticos removidos em normalized_text conforme contrato 6c
_FILLER_WORDS_PATTERN = re.compile(
    r"\b(?:eh+|éh+|hum+|hmm+|uhm+|ah+|ahn+|uh+)\b",
    flags=re.IGNORECASE,
)


def utc_now_iso() -> str:
    """Retorna o timestamp UTC atual no formato ISO 8601 terminado em 'Z'."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def format_iso_utc(ts: Optional[str]) -> str:
    """Normaliza qualquer timestamp ISO 8601 para UTC terminado em 'Z'."""
    if not ts or not str(ts).strip():
        return utc_now_iso()
    raw = str(ts).strip()
    try:
        dt = datetime.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        else:
            dt = dt.astimezone(datetime.timezone.utc)
        return dt.isoformat().replace("+00:00", "Z")
    except ValueError:
        return raw if raw.endswith("Z") else utc_now_iso()


def normalizar_idioma_bcp47(language: Optional[str]) -> str:
    """Converte nomes de idioma do Whisper para código BCP-47 (ex: 'pt-BR')."""
    if not language:
        return DEFAULT_LANGUAGE_BCP47
    lang = str(language).strip()
    lower = lang.lower()
    if lower in ("pt", "pt-br", "pt_br", "portuguese", "português", "portugues"):
        return "pt-BR"
    if lower in ("en", "en-us", "en_us", "english"):
        return "en-US"
    if lower in ("es", "es-es", "spanish"):
        return "es-ES"
    return lang


def normalizar_texto_i5(texto: str) -> str:
    """
    Gera `normalized_text` seguindo estritamente o contrato 6c de `ods.i5.transcript`:
    - Minúsculas;
    - Pontuação removida (preservando letras acentuadas, números e hífens internos como x-bacon);
    - Preenchimentos vocais ("eh", "hum", etc.) removidos;
    - Nenhuma alteração semântica ou lematização.
    """
    if not isinstance(texto, str):
        return ""
    limpo = texto.lower()
    # Remove pontuação mantendo letras Unicode (\w), espaços e hífens entre palavras
    limpo = re.sub(r"[^\w\s-]", " ", limpo, flags=re.UNICODE)
    limpo = limpo.replace("_", " ")
    # Remove hífens soltos nas bordas das palavras
    limpo = re.sub(r"(?<!\w)-|-(?!\w)", " ", limpo)
    # Remove preenchimentos vocais ("eh", "hum", "hmm", "ah", "ahn", "uh", "uhm")
    limpo = _FILLER_WORDS_PATTERN.sub(" ", limpo)
    # Colapsa espaços múltiplos
    limpo = re.sub(r"\s+", " ", limpo).strip()
    return limpo


def _proximo_sequence(session_id: str) -> int:
    """Retorna contador monotônico crescente a partir de 0 por session_id."""
    with _SEQUENCE_LOCK:
        atual = _SEQUENCE_BY_SESSION.get(session_id, 0)
        _SEQUENCE_BY_SESSION[session_id] = atual + 1
        return atual


def reset_session(new_session_id: Optional[str] = None) -> str:
    """Atualiza a sessão ativa (ex: ao receber ods.session.started) e zera seu contador."""
    global DEFAULT_SESSION_ID
    sid = new_session_id or str(uuid.uuid4())
    with _SEQUENCE_LOCK:
        DEFAULT_SESSION_ID = sid
        _SEQUENCE_BY_SESSION[sid] = 0
    return sid


def avaliar_incerteza(
    confianca: float,
    limiar_confianca: float = 0.5,
    ruido_excessivo: bool = False,
    texto_transcrito: str = "",
) -> bool:
    """
    Avalia se o resultado da transcrição deve receber `uncertain = True`.
    """
    if ruido_excessivo:
        return True
    try:
        conf_val = float(confianca)
    except (TypeError, ValueError):
        return True

    if conf_val < limiar_confianca:
        return True

    if not isinstance(texto_transcrito, str) or not texto_transcrito.strip():
        return True

    return False


def construir_envelope_transcricao(
    texto_transcrito: Optional[str] = None,
    confianca: Optional[float] = None,
    origem: str = "mic0",
    texto_preprocessado: Optional[str] = None,
    timestamp_inicio: Optional[str] = None,
    timestamp_fim: Optional[str] = None,
    ruido_excessivo: bool = False,
    limiar_confianca: float = 0.5,
    schema: Optional[str] = None,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    artifact_version: str = "whisper-small-trt-fp16:1.0.0",
    published_at: Optional[str] = None,
    source_id: Optional[str] = None,
    session_id: Optional[str] = None,
    sequence: Optional[int] = None,
    transcribed_text: Optional[str] = None,
    normalized_text: Optional[str] = None,
    confidence: Optional[float] = None,
    language: Optional[str] = DEFAULT_LANGUAGE_BCP47,
    words: Optional[List[Dict[str, Any]]] = None,
    start_at: Optional[str] = None,
    end_at: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constrói o envelope oficial da Arquitetura 6c (`EV-SINAL` + `ods.i5.transcript`).
    Aceita parâmetros tanto pelos nomes do contrato 6c (`transcribed_text`, `confidence`,
    `source_id`, `start_at`, `end_at`) quanto pelos aliases internos do pipeline.
    """
    pub_iso = format_iso_utc(published_at)
    inicio_iso = format_iso_utc(start_at or timestamp_inicio or pub_iso)
    fim_iso = format_iso_utc(end_at or timestamp_fim or inicio_iso)
    schema_final = schema or os.getenv("KAFKA_TOPIC", DEFAULT_TOPIC)

    texto_bruto = (
        transcribed_text
        if transcribed_text is not None
        else (texto_transcrito if texto_transcrito is not None else "")
    )
    texto_norm = (
        normalized_text
        if normalized_text is not None
        else (
            texto_preprocessado
            if texto_preprocessado is not None
            else normalizar_texto_i5(texto_bruto)
        )
    )

    conf_raw = confidence if confidence is not None else (confianca if confianca is not None else 0.0)
    confianca_float = round(float(conf_raw), 4)

    uncertain = avaliar_incerteza(
        confianca=confianca_float,
        limiar_confianca=limiar_confianca,
        ruido_excessivo=ruido_excessivo,
        texto_transcrito=texto_bruto,
    )

    src_id = str(source_id or origem or "mic0").strip() or "mic0"
    sess_id = str(session_id or DEFAULT_SESSION_ID)
    seq_num = int(sequence) if sequence is not None else _proximo_sequence(sess_id)

    payload: Dict[str, Any] = {
        "start_at": inicio_iso,
        "end_at": fim_iso,
        "transcribed_text": texto_bruto,
        "normalized_text": texto_norm,
        "language": normalizar_idioma_bcp47(language),
        "confidence": confianca_float,
        "uncertain": bool(uncertain),
    }

    if words is not None:
        palavras_validas: List[Dict[str, Any]] = []
        for w in words:
            if isinstance(w, dict) and "text" in w:
                item_w: Dict[str, Any] = {
                    "text": str(w["text"]),
                    "start_at": format_iso_utc(w.get("start_at", inicio_iso)),
                    "end_at": format_iso_utc(w.get("end_at", fim_iso)),
                    "confidence": round(float(w.get("confidence", confianca_float)), 4),
                }
                palavras_validas.append(item_w)
        payload["words"] = palavras_validas

    envelope: Dict[str, Any] = {
        "message_type": "event",
        "message_id": str(uuid.uuid4()),
        "schema": schema_final,
        "schema_version": str(schema_version),
        "producer": PRODUCER_ID,
        "published_at": pub_iso,
        "captured_at": inicio_iso,
        "source_id": src_id,
        "session_id": sess_id,
        "sequence": seq_num,
        "artifact_version": str(artifact_version),
        "payload": payload,
    }
    return envelope


def validar_envelope_i5(
    evento: Dict[str, Any],
    schema_esperado: Optional[str] = None,
    versao_suportada_prefixo: str = "1.",
) -> Tuple[bool, Optional[str]]:
    """
    Valida estritamente o envelope `EV-SINAL` e o payload `ods.i5.transcript` da Arquitetura 6c:
    1) Todos os 12 campos obrigatórios do perfil `EV-SINAL` no envelope;
    2) Tipos e valores de `message_type`, `producer`, `schema`, `schema_version`, `session_id` (UUID) e `sequence` (int >= 0);
    3) Campos obrigatórios do payload (`start_at`, `end_at`, `transcribed_text`, `normalized_text`, `confidence` em [0, 1], `uncertain` booleano).
    """
    if not isinstance(evento, dict):
        return False, "evento não é um dicionário JSON"

    for campo in CAMPOS_OBRIGATORIOS_ENVELOPE:
        if campo not in evento:
            return False, f"campo obrigatório ausente no envelope EV-SINAL: {campo}"

    if evento.get("message_type") != "event":
        return False, f"message_type inválido: {evento.get('message_type')}"

    if evento.get("producer") != PRODUCER_ID:
        return False, f"producer inesperado: {evento.get('producer')}"

    if schema_esperado and evento.get("schema") != schema_esperado:
        return False, f"schema inesperado: {evento.get('schema')}"

    if not str(evento.get("schema_version", "")).startswith(versao_suportada_prefixo):
        return False, f"versão não suportada: {evento.get('schema_version')}"

    if not str(evento.get("source_id", "")).strip():
        return False, "source_id vazio"

    if not str(evento.get("artifact_version", "")).strip():
        return False, "artifact_version vazio"

    try:
        uuid.UUID(str(evento.get("message_id", "")))
    except ValueError:
        return False, "message_id não é um UUID válido"

    try:
        uuid.UUID(str(evento.get("session_id", "")))
    except ValueError:
        return False, "session_id não é um UUID válido"

    seq = evento.get("sequence")
    if not isinstance(seq, int) or isinstance(seq, bool) or seq < 0:
        return False, "sequence deve ser um inteiro >= 0"

    payload = evento.get("payload")
    if not isinstance(payload, dict):
        return False, "payload não é um objeto"

    for campo_pl in CAMPOS_OBRIGATORIOS_PAYLOAD:
        if campo_pl not in payload:
            return False, f"campo obrigatório ausente no payload: {campo_pl}"

    if not isinstance(payload["transcribed_text"], str):
        return False, "transcribed_text deve ser string"

    if not isinstance(payload["normalized_text"], str):
        return False, "normalized_text deve ser string"

    if not isinstance(payload["uncertain"], bool):
        return False, "payload sem a flag booleana obrigatória 'uncertain'"

    conf = payload.get("confidence")
    if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not (0.0 <= float(conf) <= 1.0):
        return False, "confidence ausente ou fora do intervalo 0 a 1"

    if "words" in payload and not isinstance(payload["words"], list):
        return False, "campo opcional 'words' deve ser uma lista"

    return True, None


class TranscriptKafkaPublisher:
    """
    Produtor Kafka para publicação dos eventos de transcrição do Componente I5
    no tópico `ods.i5.transcript`.
    """

    def __init__(
        self,
        bootstrap_servers: Optional[str] = None,
        topic: Optional[str] = None,
        limiar_confianca: float = 0.5,
        producer_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
        extra_kafka_config: Optional[Dict[str, Any]] = None,
    ):
        self.bootstrap_servers = (
            bootstrap_servers
            or os.getenv("KAFKA_BOOTSTRAP_SERVERS", DEFAULT_BOOTSTRAP_SERVERS)
        ).strip()
        self.topic = (
            topic
            or os.getenv("KAFKA_TOPIC", DEFAULT_TOPIC)
        ).strip()
        self.limiar_confianca = float(limiar_confianca)

        kafka_config: Dict[str, Any] = {
            "bootstrap.servers": self.bootstrap_servers,
        }
        if extra_kafka_config:
            kafka_config.update(extra_kafka_config)
        self.kafka_config = kafka_config

        factory = producer_factory or ConfluentProducer
        if factory is None:
            raise RuntimeError(
                "A biblioteca 'confluent-kafka' não está instalada. "
                "Instale com: pip install confluent-kafka"
            )
        self._producer = factory(self.kafka_config)

    @staticmethod
    def _delivery_Callback(err: Any, msg: Any) -> None:
        if err is not None:
            logger.error("[I5 - Kafka] Falha na entrega da mensagem: %s", err)
        else:
            logger.info(
                "[I5 - Kafka] Evento entregue em %s [partição %s @ offset %s]",
                msg.topic(),
                msg.partition(),
                msg.offset(),
            )

    def serialize_envelope(self, envelope: Dict[str, Any]) -> bytes:
        """
        Valida o envelope 6c (`EV-SINAL` + `ods.i5.transcript`) e serializa em UTF-8.
        """
        valido, motivo = validar_envelope_i5(envelope, schema_esperado=self.topic)
        if not valido:
            raise ValueError(f"Envelope inválido para publicação no Kafka: {motivo}")
        return json.dumps(envelope, ensure_ascii=False).encode("utf-8")

    def publish_envelope(
        self,
        envelope: Dict[str, Any],
        flush: bool = True,
        flush_timeout: float = 5.0,
    ) -> bytes:
        """
        Serializa e publica um envelope já montado no tópico configurado (`ods.i5.transcript`).
        """
        payload_bytes = self.serialize_envelope(envelope)
        self._producer.produce(
            topic=self.topic,
            value=payload_bytes,
            on_delivery=self._delivery_Callback,
        )
        if hasattr(self._producer, "poll"):
            self._producer.poll(0)
        if flush:
            self._producer.flush(flush_timeout)
        return payload_bytes

    def publish_transcription(
        self,
        texto_transcrito: Optional[str] = None,
        confianca: Optional[float] = None,
        origem: str = "mic0",
        texto_preprocessado: Optional[str] = None,
        timestamp_inicio: Optional[str] = None,
        timestamp_fim: Optional[str] = None,
        ruido_excessivo: bool = False,
        artifact_version: str = "whisper-small-trt-fp16:1.0.0",
        source_id: Optional[str] = None,
        session_id: Optional[str] = None,
        sequence: Optional[int] = None,
        language: Optional[str] = DEFAULT_LANGUAGE_BCP47,
        words: Optional[List[Dict[str, Any]]] = None,
        transcribed_text: Optional[str] = None,
        normalized_text: Optional[str] = None,
        confidence: Optional[float] = None,
        start_at: Optional[str] = None,
        end_at: Optional[str] = None,
        flush: bool = True,
        flush_timeout: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Monta o envelope canônico 6c (`EV-SINAL` + `ods.i5.transcript`) e publica no Kafka.
        """
        envelope = construir_envelope_transcricao(
            texto_transcrito=texto_transcrito,
            confianca=confianca,
            origem=origem,
            texto_preprocessado=texto_preprocessado,
            timestamp_inicio=timestamp_inicio,
            timestamp_fim=timestamp_fim,
            ruido_excessivo=ruido_excessivo,
            limiar_confianca=self.limiar_confianca,
            schema=self.topic,
            artifact_version=artifact_version,
            source_id=source_id,
            session_id=session_id,
            sequence=sequence,
            language=language,
            words=words,
            transcribed_text=transcribed_text,
            normalized_text=normalized_text,
            confidence=confidence,
            start_at=start_at,
            end_at=end_at,
        )
        self.publish_envelope(envelope, flush=flush, flush_timeout=flush_timeout)
        return envelope

    def flush(self, timeout: float = 5.0) -> int:
        """Garante que todas as mensagens no buffer interno foram entregues ao broker."""
        return self._producer.flush(timeout)
