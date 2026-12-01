"""Genera felix/ficha.md y felix/out/README.md (tarjeta HF) a partir de las métricas reales."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
meta = json.loads((OUT / "train_meta.json").read_text())
ev = json.loads((OUT / "eval.json").read_text())
smoke = json.loads((OUT / "smoke_step.json").read_text())
s = ev["summary"]
REPO = "Luciano-felix26/felix-smolvlm2-500m-lora"

rows = ev["results"]
ejemplos = "\n".join(
    f"| `{Path(r['image']).name}` | {r['kind']} | {r['base'][:70]} | {r['adapter'][:70]} |"
    for r in rows
)
sens = "\n".join(f"- `{x['kind']}` → {x['answer'][:100]}" for x in ev["sensitivity"])

ficha = f"""# Ficha del adaptador Félix / GatoGPT (LoRA sobre SmolVLM2-500M)

## Qué es
Adaptador LoRA **entrenado de verdad** (pesos, no un prompt) sobre
`{meta['base_model']}` en la revisión `{meta['base_revision']}`.
Objetivo: responder en español al estado de una tablet Redmi Pad SE a partir de una imagen.

- Pesos: `adapter_model.safetensors` ({meta['lora']['trainable_params']} parámetros entrenables,
  {meta['lora']['trainable_tensors']} tensores, r={meta['lora']['r']}, alpha={meta['lora']['alpha']}).
- Módulos objetivo: `{meta['lora']['target_modules']}` (solo el modelo de lenguaje;
  el codificador visual SigLIP queda congelado).
- Repositorio del adaptador: https://huggingface.co/{REPO}

## Entorno de entrenamiento (lo que realmente hubo)
- **Sin GPU**: `torch.cuda.is_available() == False`. Todo se entrenó en CPU.
- CPU: {smoke['environment']['cpu_count']} hilos visibles, {smoke['environment']['ram_gib']} GiB de RAM.
- torch {smoke['environment']['torch']}, transformers {smoke['environment']['transformers']},
  peft {smoke['environment']['peft']}, dtype bfloat16.
- Tiempo total de entrenamiento: {meta['total_train_seconds']/60:.1f} min para {meta['steps']} pasos
  (~{meta['total_train_seconds']/max(1, meta['steps']):.0f} s/paso).

## Datos
- **Sintéticos**: 96 imágenes de entrenamiento y 24 de evaluación dibujadas con PIL
  (`make_data.py`), 6 escenas: pantalla apagada, encendida correcta, cargando, líneas/panel,
  mensaje de error, cristal roto.
- **No son fotos reales.** Aprobar con estos dibujos NO demuestra que funcione con fotos de una
  tablet de verdad.

## Entrenamiento
- {meta['steps']} pasos, batch 1, lr {meta['lr']} (OneCycle), AdamW.
- Pérdida calculada **solo sobre la respuesta del asistente**: el prompt (incluida la pregunta y
  los {smoke['tokens']['prompt_with_image']} tokens de prompt) va con `-100`; verificado que ningún
  token de imagen ({smoke['environment'].get('image_token_id', 'n/d')}) está supervisado.
- Verificación del paso único (paso 2 del encargo): pérdida finita ({smoke['loss']:.4f}),
  {smoke['adapter_tensors_changed']} tensores del adaptador cambiados, guardar/recargar/generar OK.
  Evidencia: `smoke_step.json`.
- Curva de pérdida: `train_log.csv` (48 líneas, una por paso).

## Evaluación (12 imágenes de eval, 2 por escena, generación greedy 40 tokens)
| métrica | base | adaptado |
|---|---|---|
| acierto por palabra clave | {s['base_accuracy']} | {s['adapter_accuracy']} |

- Confusiones del base (decir "avería"/"rota" cuando solo estaba apagada o bien): {s['base_confusions']}/12.
- Respuestas distintas del adaptador para 6 imágenes distintas: {s['distinct_answers_for_6_images']}/6
  (prueba de sensibilidad a la imagen: {'superada' if s['image_sensitivity_ok'] else 'NO superada'}).
- Tiempo de evaluación: {s['seconds']/60:.1f} min.

### Ejemplos antes / después
| imagen | escena | base | adaptado |
|---|---|---|---|
{ejemplos}

### Sensibilidad a la imagen (adaptado, misma pregunta)
{sens}

## Límites y fallos observados (honesto)
- El adaptador aprende el **formato** de respuesta en español ("La tablet está encendida y funciona
  normalmente", "La pantalla está apagada") pero con solo {meta['steps']} pasos en CPU **todavía
  confunde escenas**: da "encendida y funciona" ante una pantalla apagada, y sigue inventando
  detalles ("la avería está en la música").
- La precisión medida no es suficiente para uso real; hace falta más pasos y, sobre todo,
  **fotos reales** del Redmi Pad SE.
- No se ha convertido a GGUF ni verificado el proyector visual: **no se afirma que funcione en la
  tablet**. Para la tablet haría falta exportar a GGUF con `mmproj` y probarlo allí.

## Licencia
- Modelo base: SmolVLM2-500M-Video-Instruct, licencia **Apache-2.0**.
- Adaptador: Apache-2.0. Datos: sintéticos, generados por el código incluido; sin datos personales.

## Reproducir
```
python make_data.py data
FELIX_MODEL_PATH=<ruta modelo> FELIX_STEPS=48 FELIX_GRAD_CKPT=0 FELIX_IMG_SIDE=0 python train_lora.py
FELIX_MODEL_PATH=<ruta modelo> python eval_compare.py
```
"""
(HERE / "ficha.md").write_text(ficha)

card = f"""---
license: apache-2.0
language:
- es
base_model: {meta['base_model']}
base_model_relation: adapter
library_name: peft
tags:
- lora
- vision-language
- smolvlm
- spanish
---

# Félix / GatoGPT — LoRA sobre SmolVLM2-500M

Adaptador LoRA ({meta['lora']['trainable_params']} parámetros entrenables) sobre
`{meta['base_model']}` (revisión `{meta['base_revision']}`), entrenado en CPU
({meta['steps']} pasos, {meta['total_train_seconds']/60:.0f} min) con datos **sintéticos**
para describir en español el estado de una tablet Redmi Pad SE.

## Resultados
- Acierto por palabra clave en 12 imágenes sintéticas de evaluación: base {s['base_accuracy']} →
  adaptado {s['adapter_accuracy']}.
- El adaptador imita el formato de respuesta correcto, pero **todavía confunde escenas** y no está
  validado con fotos reales.

## Uso
```python
from transformers import AutoProcessor
from transformers import AutoModelForImageTextToText as AutoVLM
from peft import PeftModel

base = AutoVLM.from_pretrained("{meta['base_model']}", revision="{meta['base_revision']}",
                               torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{REPO}").eval()
processor = AutoProcessor.from_pretrained("{meta['base_model']}", revision="{meta['base_revision']}")
```

## Límites
Datos sintéticos (dibujos PIL), 48 pasos en CPU, sin validación con fotos reales.
No se ha convertido a GGUF ni probado en la tablet. Licencia Apache-2.0.
Detalles completos: `ficha.md` y `repro/` en este repositorio.
"""
(OUT / "README.md").write_text(card)
print("ficha.md y out/README.md generados")
print("base_accuracy", s["base_accuracy"], "adapter_accuracy", s["adapter_accuracy"])
