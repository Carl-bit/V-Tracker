# VolleyVision (VLY)

Analisis offline de video de voley. Entra un .mp4, sale un JSON con el balon
trackeado, metricas y eventos (saque/recepcion/armado/remate). Pipeline:
FastAPI recibe el video, lo encola en ARQ/Redis y un worker GPU (YOLO26 +
ByteTrack) lo procesa async. El front (React/Next) vive en otro repo.

> **Proyecto personal de aprendizaje (2026), en desarrollo.** Lo uso para aprender visión por computador aplicada a un deporte que practico, desde la preparación de datos hasta el procesamiento asíncrono en un servidor.

## Estado actual

- [x] Motor por terminal: lectura de video, detección y seguimiento del balón, eventos y exportación a JSON.
- [x] Detector del balón reentrenado con datos propios (el modelo genérico no detectaba bien el balón de vóley), con scripts para preparar, etiquetar y validar el dataset.
- [x] API con FastAPI y cola de trabajos con ARQ + Redis.
- [~] Ajustes del tracker para reducir falsos positivos (Fase 2).
- [ ] Contenerización con GPU en el VPS.
- [ ] Contrato final para el frontend.

El plan por fases está en [`ROADMAP.md`](ROADMAP.md) y la investigación previa en [`INVESTIGACION.md`](INVESTIGACION.md).

## Tecnologías

| Área | Tecnología |
|---|---|
| Visión por computador | YOLO (Ultralytics), ByteTrack, OpenCV |
| API | FastAPI |
| Cola de trabajos | ARQ + Redis |
| Lenguaje | Python |
| Infra | Docker Compose |

## Como correr

```
# entorno
python -m venv modo_ia && source modo_ia/bin/activate
pip install -r requirements.txt

# motor standalone (Fase 1)
python -m engine.run --video data/sample.mp4 --out out.json

# api local
uvicorn api.main:app --reload

# worker
arq worker.tasks.WorkerSettings

# docker
docker compose -f docker/compose.yml up --build
```

## Qué estoy aprendiendo

- Que un modelo preentrenado no siempre sirve: hay que validar con métricas (recall del balón) antes de construir encima.
- Preparar y etiquetar un dataset propio para reentrenar un detector.
- Separar el procesamiento pesado en workers asíncronos para no bloquear la API.

## Desarrollo asistido por IA

Este proyecto lo desarrollé apoyándome en asistentes de IA como herramienta para avanzar más rápido en la programación. Yo definí el alcance, la arquitectura y las reglas del proyecto, y revisé, probé y ajusté cada resultado antes de integrarlo. La IA aceleró la escritura de código; las decisiones de diseño y la validación fueron mías.
