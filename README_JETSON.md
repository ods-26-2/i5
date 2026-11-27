# Guia de Build e Execução na NVIDIA Jetson — Componente I5 (Sprint 4)

> **Público-alvo:** Equipe SIS-1 (P2 / P3) e equipe VER-4 (I5 / A7)  
> **Arquitetura:** ARM64 (`aarch64`) · JetPack 6 / TensorRT 10.3 · **Sem PyTorch / Sem Transformers**

---

## 1. O que mudou para a Jetson (sem PyTorch)

Para respeitar o orçamento de memória unificada da Jetson Orin Nano (8 GB compartilhados entre CPU e GPU):

- **Imagem base leve:** `nvcr.io/nvidia/l4t-tensorrt:r10.3.0-runtime` (mesma base do I1).
- **Sem PyTorch nem Transformers:** removidos de `requirements.txt` (economiza ~1,5–2,5 GB de RAM). Todas as dependências de `requirements.txt` estão com versões fixadas (`==`) e compatíveis com `numpy<2` (`numpy==1.26.4`) exigido pelo `p2`.
- **Inferência real na GPU via P2 (SIS-1):** o `Dockerfile.jetson` instala o wheel oficial **`p2[trt]` `v0.2.0a3`** e baixa o tokenizer `models/whisper-tokenizer.json` (com verificação SHA-256). O `TranscritorWhisper` detecta o pacote `p2` e executa o Whisper em TensorRT via `WhisperBridge`.
- **Falha explícita (sem texto fixo):** se o `p2` ou os engines TensorRT não carregarem, o I5 falha imediatamente na inicialização (`P2RuntimeError`), sem nunca publicar transcrição falsa.
- **Entrada P5 via Shared Memory (fora do broker):** consome áudio direto de `/dev/shm/jetson_audio_stream_raw` (suportando tanto o schema canônico `ods.p5.audio_chunk` quanto o formato raw do P5, `S16LE`/`F32LE`, com reamostragem automática para 16 kHz mono).
- **Saída no Kafka configurável por variável de ambiente:** publica `ods.i5.transcript` no broker definido em `KAFKA_BOOTSTRAP_SERVERS`.

---

## 2. Pré-requisitos na Jetson

1. **Docker + NVIDIA Container Toolkit** (já incluído no JetPack).
2. **Engines TensorRT do Whisper-small compilados pelo B5/P2** em `/opt/ods/engines` (ou outro caminho passado via `P2_ENGINE_DIR`):
   - `whisper-small-encoder-1.0.0`
   - `whisper-small-decoder-1.0.0`

   *(Caso ainda precisem compilar os engines na placa, consulte `ods-26-2/p2`, `docs/guia-rapido.md`, seção 5 — `whisper_setup.py`.)*

3. **P5 ativo** publicando blocos de áudio na Shared Memory `/dev/shm/jetson_audio_stream_raw` (se o I5 subir antes do P5, ele aguarda automaticamente até a SHM ser criada).

---

## 3. Passo a passo — Build da Imagem na Jetson

No repositório do I5 na placa:

```bash
git clone https://github.com/ods-26-2/i5.git
cd i5
git pull origin main
```

Execute o build usando explicitamente o **`Dockerfile.jetson`** (não o `Dockerfile` de PC):

```bash
docker build -f Dockerfile.jetson -t ods-i5-jetson .
```

> O build não instala `torch` nem `transformers`. Ele instala apenas `requirements.txt` (versões fixadas), `p2[trt]` `v0.2.0a3` e baixa `models/whisper-tokenizer.json`.

---

## 4. Passo a passo — Subir o Container na Jetson

### Opção A: Via `docker run`

```bash
docker run -d --name ods-i5 \
  --restart unless-stopped \
  --runtime nvidia \
  --network host \
  --ipc=host \
  -v /opt/ods/engines:/opt/ods/engines:ro \
  -e P2_ENGINE_DIR=/opt/ods/engines \
  -e P5_INPUT_MODE=shm \
  -e P5_SHM_NAME=jetson_audio_stream_raw \
  -e KAFKA_BOOTSTRAP_SERVERS="<HOST_KAFKA>:<PORTA>" \
  -e KAFKA_TOPIC="ods.i5.transcript" \
  -e ORIGEM="mic_balcao_1" \
  ods-i5-jetson
```

### Opção B: Trecho pronto para o `docker-compose.yml` (P3 / SIS-1)

```yaml
services:
  i5:
    build:
      context: ./i5
      dockerfile: Dockerfile.jetson
    image: ods-i5-jetson:latest
    container_name: ods-i5
    restart: unless-stopped
    runtime: nvidia
    network_mode: host
    ipc: host
    volumes:
      - /opt/ods/engines:/opt/ods/engines:ro
    environment:
      P2_ENGINE_DIR: /opt/ods/engines
      P5_INPUT_MODE: shm
      P5_SHM_NAME: jetson_audio_stream_raw
      KAFKA_BOOTSTRAP_SERVERS: ${KAFKA_BROKER}
      KAFKA_TOPIC: ods.i5.transcript
      ORIGEM: mic_balcao_1
```

> **Por que `--ipc=host` (`ipc: host`) é obrigatório?**  
> O P5 grava o stream de áudio em POSIX Shared Memory (`/dev/shm/jetson_audio_stream_raw`). Sem compartilhar o namespace IPC com o host/P5, o container do I5 não enxerga esse segmento.

---

## 5. Variáveis de Ambiente Suportadas

| Variável | Padrão | Descrição |
| :--- | :--- | :--- |
| `P2_ENGINE_DIR` | `/opt/ods/engines` | Diretório onde estão os engines TensorRT compilados do P2. |
| `P2_WHISPER_ENCODER` | `whisper-small-encoder-1.0.0` | Referência do engine encoder no P2. |
| `P2_WHISPER_DECODER` | `whisper-small-decoder-1.0.0` | Referência do engine decoder no P2. |
| `P2_WHISPER_TOKENIZER` | `models/whisper-tokenizer.json` | Caminho do arquivo `tokenizer.json` do Whisper. |
| `P5_INPUT_MODE` | `shm` | Modo de entrada do P5: `shm` (Shared Memory, padrão Sprint 4) ou `kafka` (fallback). |
| `P5_SHM_NAME` | `jetson_audio_stream_raw` | Nome do segmento em `/dev/shm/<nome>`. |
| `P5_SHM_SIZE` | `16384` | Tamanho do buffer de Shared Memory em bytes. |
| `KAFKA_BOOTSTRAP_SERVERS` | `34.66.235.91:9093` | Broker Kafka (sobrescreve o `config/pipeline_config.yaml`). |
| `KAFKA_TOPIC` | `ods.i5.transcript` | Tópico Kafka de saída das transcrições. |
| `ORIGEM` | `mic_balcao_1` | Identificador da mesa/microfone enviado no payload. |

---

## 6. Verificação e Troubleshooting

Acompanhe os logs logo após subir o container:

```bash
docker logs -f ods-i5
```

- **Tudo certo:** deve aparecer `[I5 - P2] Usando biblioteca oficial P2 (SIS-1) via WhisperBridge (...)` e `[I5 - SHM] Escutando Shared Memory '/dev/shm/jetson_audio_stream_raw'`.
- **`ENGINE_NOT_FOUND` na partida:** verifique se o volume `-v /opt/ods/engines:/opt/ods/engines:ro` está montado e contém `whisper-small-encoder-1.0.0` e `whisper-small-decoder-1.0.0`.
- **`Aguardando P5 criar a Shared Memory`:** o container está saudável e aguardando o P5 iniciar (confira também se `--ipc=host` está ativo).
- **Teste local de SHM sem microfone físico:**
  ```bash
  docker exec -it ods-i5 python3 src/mock_p5_shm_producer.py --file data/audio6.ogg
  ```
- **Ambiente de desenvolvimento em PC (com PyTorch):** para rodar testes locais sem TensorRT/Jetson, instale `pip install -r requirements-dev.txt`.
