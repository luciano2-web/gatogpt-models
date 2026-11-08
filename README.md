# 🐱 GatoGPT Models

Modelos de IA ligeros para el proyecto Félix/GatoGPT, entrenados desde cero con datos open source.

## Variantes
- **esp32/** — modelo ultra-ligero para ESP32 (MicroPython, <1MB).
- **tablet/** — modelo para Android/Termux (1-2B params, quantizado).
- **pc/** — modelo completo para PC/GPU.

## Enfoque
- Datos: conversaciones felinas, comandos (@gatimage, @gativeo, @help), documentación técnica, preguntas de hardware.
- Entrenamiento: desde cero (scratch) con PyTorch + Transformers, o fine-tuning de base pequeña.
- Licencia: Apache 2.0 (compatible con Félix).

## Roadmap
- [ ] Recopilar dataset (open source, sin datos personales).
- [ ] Entrenar modelo base (tablet).
- [ ] Quantizar para ESP32 (int8).
- [ ] Publicar en Ollama / Hugging Face.
