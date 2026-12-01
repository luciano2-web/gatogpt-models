"""Paso 2 del encargo: UN paso real de LoRA sobre SmolVLM2-500M.

Comprueba, con el modelo real y la revisión fijada:
  * pérdida finita
  * el adaptador cambia de pesos (gradiente real, no grafo suelto)
  * la pérdida solo cubre tokens de la RESPUESTA (ni pregunta ni tokens de imagen)
  * guardar -> recargar en un modelo base limpio -> generar

No genera ningún resultado "bonito": si algo falla, imprime el error y sale != 0.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
OUT = Path(__file__).resolve().parent / "out"
# En CPU, conv2d no acepta bfloat16: usamos float32 por defecto.
DTYPE = torch.float32 if os.environ.get("FELIX_DTYPE", "bf16") == "float32" else torch.bfloat16
GRAD_CKPT = os.environ.get("FELIX_GRAD_CKPT", "1") == "1"
IMG_SIDE = int(os.environ.get("FELIX_IMG_SIDE", "256"))
from_pretrained_kwargs: dict = {}
MODEL_SRC = os.environ.get("FELIX_MODEL_PATH", MODEL_ID)
REV_KW = {} if MODEL_SRC != MODEL_ID else {"revision": REVISION}
OUT.mkdir(parents=True, exist_ok=True)


def env_report() -> dict:
    import transformers, peft
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_device_count": torch.cuda.device_count(),
        "torch_cuda_version": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "device": "cpu",
        "dtype": str(DTYPE).replace("torch.", ""),
        "grad_checkpointing": GRAD_CKPT,
        "image_side": IMG_SIDE,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        report.update({"gpu_name": p.name, "gpu_vram_gib": round(p.total_memory / 2**30, 2)})
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    report["ram_gib"] = round(int(line.split()[1]) / 2**20, 2)
                    break
    except OSError:
        pass
    return report


def main() -> int:
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:  # transformers < 4.50
        from transformers import AutoModelForVision2Seq as AutoVLM

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    steps: dict = {}
    rep = env_report()
    print("== ENTORNO ==")
    print(json.dumps(rep, indent=1))
    if not rep["torch_cuda_available"]:
        print("!! NO HAY GPU ACCESIBLE DESDE PYTORCH (torch.cuda.is_available() == False)")
    steps["environment"] = rep

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_SRC, **REV_KW)
    model = AutoVLM.from_pretrained(
        MODEL_SRC, **REV_KW, torch_dtype=DTYPE, _attn_implementation="eager"
    )
    model.eval()
    print(f"== MODELO cargado en {time.time() - t0:.1f}s ==")
    print("processor:", type(processor).__name__, "| model:", type(model).__name__)
    tok = processor.tokenizer
    img_tok_id = getattr(model.config, "image_token_id", None)
    print("image_token_id:", img_tok_id, "| n_params:",
          sum(p.numel() for p in model.parameters()) / 1e6, "M")

    # --- LoRA solo en el modelo de lenguaje (no tocamos el codificador visual) ---
    cfg = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=r".*text_model.*\.(q_proj|v_proj)$",
    )
    model = get_peft_model(model, cfg)
    if GRAD_CKPT:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("== gradient checkpointing activado ==")
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    print(f"== LoRA: {len(names)} tensores entrenables, "
          f"{sum(p.numel() for _, p in model.named_parameters() if p.requires_grad)/1e6:.2f} M params ==")
    print("ejemplos de módulos:", names[:4])
    if not names:
        raise RuntimeError("LoraConfig no encontró módulos: el regex de target_modules no coincide")
    assert all("text_model" in n for n in names), "algún tensor LoRA fuera del modelo de texto"

    # --- imagen + pregunta ---
    img_path = Path(__file__).resolve().parent / "data" / "apagada_000.png"
    if not img_path.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_data import build
        build(img_path.parent)
    image = Image.open(img_path).convert("RGB")
    if IMG_SIDE and max(image.size) > IMG_SIDE:
        image.thumbnail((IMG_SIDE, IMG_SIDE))

    question = "¿Qué le pasa a la tablet en la imagen? Responde en una frase."
    answer = ("La pantalla está apagada. Enciende la tablet con el botón de encendido "
              "y espera unos segundos.")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    print("-- prompt --\n" + prompt)

    enc_prompt = processor(text=prompt, images=[image], return_tensors="pt")
    enc_full = processor(text=prompt + answer + tok.eos_token, images=[image], return_tensors="pt")
    n_prompt = enc_prompt["input_ids"].shape[1]
    labels = enc_full["input_ids"].clone()
    labels[:, :n_prompt] = -100
    assert enc_full["input_ids"].shape[:2] == labels.shape
    n_sup = int((labels != -100).sum())
    print(f"tokens: prompt(con imagen)={n_prompt} total={labels.shape[1]} supervisados={n_sup}")
    if img_tok_id is not None:
        sup_ids = enc_full["input_ids"][labels != -100].tolist()
        assert img_tok_id not in sup_ids, "hay tokens de imagen bajo la pérdida"
        print("OK: ningún token de imagen está supervisado")
    sup_text = tok.decode(enc_full["input_ids"][labels != -100][0], skip_special_tokens=True)
    print("texto supervisado:", repr(sup_text))
    assert question[:20] not in sup_text, "la pregunta está bajo la pérdida"

    batch = {
        "input_ids": enc_full["input_ids"],
        "attention_mask": enc_full["attention_mask"],
        "labels": labels,
    }
    for k in ("pixel_values", "pixel_attention_mask", "image_sizes"):
        if k in enc_full:
            v = enc_full[k]
            batch[k] = v.to(DTYPE) if torch.is_floating_point(v) else v

    # --- snapshot de pesos entrenables ANTES ---
    before = {n: p.detach().float().clone() for n, p in model.named_parameters() if p.requires_grad}

    model.train()
    t1 = time.time()
    out = model(**batch)
    loss = out.loss
    print(f"== LOSS = {loss.item()} (finite={torch.isfinite(loss).item()}) fwd {time.time()-t1:.1f}s ==")
    if not torch.isfinite(loss):
        raise RuntimeError(f"pérdida no finita: {loss.item()}")
    loss.backward()

    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    zero_grad = [n for n, p in model.named_parameters()
                 if p.requires_grad and p.grad is not None and p.grad.abs().sum() == 0]
    print(f"grads: {len(names)-len(no_grad)-len(zero_grad)} con gradiente != 0, "
          f"{len(no_grad)} sin grad, {len(zero_grad)} con grad cero")
    if len(no_grad) == len(names):
        raise RuntimeError("ningún parámetro recibió gradiente")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    opt.step()
    opt.zero_grad()

    changed, max_delta = 0, 0.0
    for n, p in model.named_parameters():
        if n in before:
            d = (p.detach().float() - before[n]).abs().max().item()
            if d > 0:
                changed += 1
                max_delta = max(max_delta, d)
    print(f"== PESOS ADAPTADOR: {changed}/{len(names)} tensores cambiados, max|delta|={max_delta:.3e} ==")
    if changed == 0:
        raise RuntimeError("el adaptador no cambió ningún peso")

    step_time = time.time() - t1
    print(f"== tiempo del paso (fwd+bwd+opt) = {step_time:.1f}s ==")

    # --- guardar y recargar en un modelo base limpio ---
    adapter_dir = OUT / "adapter_smoke"
    model.save_pretrained(adapter_dir)
    print("guardado en", adapter_dir, "->", sorted(p.name for p in adapter_dir.iterdir()))

    del model
    base2 = AutoVLM.from_pretrained(MODEL_SRC, **REV_KW,
                                    torch_dtype=DTYPE, _attn_implementation="eager")
    from peft import PeftModel
    reloaded = PeftModel.from_pretrained(base2, adapter_dir).eval()
    print("recargado OK:", type(reloaded).__name__)

    t2 = time.time()
    with torch.inference_mode():
        gp = {k: (v.to(DTYPE) if torch.is_floating_point(v) else v) for k, v in enc_prompt.items()}
        gen = reloaded.generate(**gp,
                                max_new_tokens=24, do_sample=False)
    text = tok.decode(gen[0, enc_prompt["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"== GENERACIÓN con adaptador recargado ({time.time()-t2:.1f}s) ==\n{text!r}")

    summary = {
        "environment": rep,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "lora": {"r": 8, "alpha": 16, "target_modules": cfg.target_modules,
                 "trainable_tensors": len(names),
                 "trainable_params": sum(p.numel() for p in before.values())},
        "tokens": {"prompt_with_image": n_prompt, "total": int(labels.shape[1]),
                   "supervised": n_sup, "supervised_text": sup_text},
        "loss": loss.item(),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "adapter_tensors_changed": changed,
        "max_abs_delta": max_delta,
        "step_seconds_cpu": step_time,
        "reload_and_generate": text,
        "grad_checkpointing": GRAD_CKPT,
        "status": "ok",
    }
    (OUT / "smoke_step.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("== OK: paso único verificado ==")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        Path(OUT / "smoke_step_error.txt").write_text(traceback.format_exc())
        sys.exit(1)
