"""Comparación base vs adaptador LoRA sobre las 24 imágenes sintéticas de eval.

Escribe felix/out/eval.json con:
  * precisión por palabra clave (base y adaptado)
  * generaciones completas de ambos
  * prueba de que cambiar la imagen cambia la respuesta (adaptador)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"
MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
MODEL_SRC = os.environ.get("FELIX_MODEL_PATH", MODEL_ID)
REV_KW = {} if MODEL_SRC != MODEL_ID else {"revision": REVISION}
N_PER_KIND = int(os.environ.get("FELIX_EVAL_PER_KIND", "2"))
MAX_NEW = int(os.environ.get("FELIX_MAX_NEW", "40"))

# palabra(s) que una respuesta correcta debería contener
KEYS = {
    "apagada": ["apagada", "apagado"],
    "encendida_ok": ["encendida", "funciona", "normalidad"],
    "cargando": ["cargando", "carga"],
    "rayas": ["lín", "linea", "línea", "panel", "avería", "averia"],
    "sin_senal": ["error", "software", "conexión", "conexion"],
    "rota": ["cristal", "rota", "roto", "griet", "agriet"],
}

BAD = {  # confusiones que el encargo pide vigilar
    "apagada": ["avería", "averia", "rota", "cristal"],
    "encendida_ok": ["avería", "averia", "rota", "apagada"],
}


def build_prompt(processor, row):
    from PIL import Image

    img = Image.open(HERE / row["image"] if not Path(row["image"]).is_absolute() else row["image"]).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"]}]}]
    prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    enc = processor(text=prompt, images=[img], return_tensors="pt")
    return {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in enc.items()}, img


def generate(model, tok, enc) -> str:
    with torch.inference_mode():
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False)
    return tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score(kind: str, text: str) -> bool:
    t = text.lower()
    return any(k in t for k in KEYS[kind])


def main() -> int:
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM
    from peft import PeftModel

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    manifest = json.loads((DATA / "manifest.json").read_text())
    by_kind: dict[str, list] = {}
    for row in manifest["eval"]:
        by_kind.setdefault(row["kind"], []).append(row)
    rows = [r for k, v in by_kind.items() for r in v[:N_PER_KIND]]
    print(f"eval: {len(rows)} imágenes ({N_PER_KIND} por escena)", flush=True)

    processor = AutoProcessor.from_pretrained(MODEL_SRC, **REV_KW)
    tok = processor.tokenizer
    model = AutoVLM.from_pretrained(MODEL_SRC, **REV_KW, torch_dtype=torch.bfloat16,
                                    _attn_implementation="sdpa")
    model.eval()

    results = []
    t0 = time.time()
    for row in rows:
        enc, _ = build_prompt(processor, row)
        base_txt = generate(model, tok, enc)
        results.append({"kind": row["kind"], "image": row["image"], "question": row["question"],
                        "reference": row["answer"], "base": base_txt, "base_ok": score(row["kind"], base_txt)})
        print(f"[base] {row['kind']}: {base_txt[:110]!r}", flush=True)

    adapter_dir = OUT / "adapter"
    ft = PeftModel.from_pretrained(model, adapter_dir).eval()
    for rec in results:
        row = {"image": rec["image"], "question": rec["question"]}
        enc, _ = build_prompt(processor, row)
        txt = generate(ft, tok, enc)
        rec["adapter"] = txt
        rec["adapter_ok"] = score(rec["kind"], txt)
        rec["base_confusion"] = any(b in rec["base"].lower() for b in BAD.get(rec["kind"], []))
        print(f"[lora] {rec['kind']}: {txt[:110]!r} ok={rec['adapter_ok']}", flush=True)

    # Prueba de sensibilidad a la imagen: misma pregunta, 6 imágenes distintas
    q = "¿Qué le pasa a la tablet en la imagen? Responde en una frase."
    sens = []
    for kind, lst in by_kind.items():
        enc, _ = build_prompt(processor, {"image": lst[0]["image"], "question": q})
        sens.append({"kind": kind, "answer": generate(ft, tok, enc)})
        print(f"[sens] {kind}: {sens[-1]['answer'][:110]!r}", flush=True)
    uniq = len({s["answer"].strip().lower() for s in sens})

    n = len(results)
    summary = {
        "n_images": n,
        "base_accuracy": round(sum(r["base_ok"] for r in results) / n, 3),
        "adapter_accuracy": round(sum(r["adapter_ok"] for r in results) / n, 3),
        "base_confusions": sum(1 for r in results if r["base_confusion"]),
        "distinct_answers_for_6_images": uniq,
        "image_sensitivity_ok": uniq >= 4,
        "max_new_tokens": MAX_NEW,
        "seconds": round(time.time() - t0, 1),
        "device": "cpu",
    }
    (OUT / "eval.json").write_text(json.dumps({"summary": summary, "results": results,
                                               "sensitivity": sens}, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
