---
license: apache-2.0
language:
- es
base_model: HuggingFaceTB/SmolVLM2-500M-Video-Instruct
base_model_relation: adapter
library_name: peft
tags:
- lora
- vision-language
- smolvlm
- spanish
---

# Félix / GatoGPT — LoRA sobre SmolVLM2-500M

Adaptador LoRA (3276800 parámetros entrenables) sobre
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (revisión `4cde9d208e19519c36917aa170fffc7e381aa0ad`), entrenado en CPU
(48 pasos, 74 min) con datos **sintéticos**
para describir en español el estado de una tablet Redmi Pad SE.

## Resultados
- Acierto por palabra clave en 12 imágenes sintéticas de evaluación: base 0.25 →
  adaptado 0.25.
- El adaptador imita el formato de respuesta correcto, pero **todavía confunde escenas** y no está
  validado con fotos reales.

## Uso
```python
from transformers import AutoProcessor
from transformers import AutoModelForImageTextToText as AutoVLM
from peft import PeftModel

base = AutoVLM.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
                               torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "Luciano-felix26/felix-smolvlm2-500m-lora").eval()
processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", revision="4cde9d208e19519c36917aa170fffc7e381aa0ad")
```

## Límites
Datos sintéticos (dibujos PIL), 48 pasos en CPU, sin validación con fotos reales.
No se ha convertido a GGUF ni probado en la tablet. Licencia Apache-2.0.
Detalles completos: `ficha.md` y `repro/` en este repositorio.
