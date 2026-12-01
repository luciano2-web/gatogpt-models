"""Entrenamiento real del adaptador LoRA de Félix/GatoGPT (SmolVLM2-500M).

- Base fijada: HuggingFaceTB/SmolVLM2-500M-Video-Instruct @ 4cde9d208e19519c36917aa170fffc7e381aa0ad
- LoRA solo en el modelo de lenguaje (el codificador visual queda congelado).
- La pérdida se calcula SOLO sobre la respuesta del asistente (prompt e imágenes en -100).
- Reanudable: guarda adaptador + optimizador + paso en out/ckpt.pt cada SAVE_EVERY pasos.

Variables de entorno:
  FELIX_MODEL_PATH   ruta local del modelo (por defecto el id de HF con revisión fijada)
  FELIX_STEPS        pasos totales (96 por defecto)
  FELIX_IMG_SIDE     lado máximo de la imagen (160 por defecto; menos = más rápido en CPU)
  FELIX_LR           learning rate (2e-4)
  FELIX_GRAD_CKPT    1/0 checkpointing de gradientes (1 por defecto)
  FELIX_RESUME       1/0 reanudar desde out/ckpt.pt
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE / "data"

MODEL_SRC = os.environ.get("FELIX_MODEL_PATH", MODEL_ID)
REV_KW = {} if MODEL_SRC != MODEL_ID else {"revision": REVISION}
STEPS = int(os.environ.get("FELIX_STEPS", "96"))
IMG_SIDE = int(os.environ.get("FELIX_IMG_SIDE", "160"))
# El procesador de SmolVLM reescala siempre a longest_edge=512. Bajarlo reduce mucho
# los tokens de imagen (y el coste en CPU) sin tocar el modelo base.
IMG_EDGE = int(os.environ.get("FELIX_IMG_EDGE", "0"))  # 0 = no tocar el procesador
ATTN = os.environ.get("FELIX_ATTN", "sdpa")
LR = float(os.environ.get("FELIX_LR", "2e-4"))
GRAD_CKPT = os.environ.get("FELIX_GRAD_CKPT", "1") == "1"
RESUME = os.environ.get("FELIX_RESUME", "1") == "1"
SAVE_EVERY = int(os.environ.get("FELIX_SAVE_EVERY", "8"))
DTYPE = torch.bfloat16
LORA_R = 16
LORA_ALPHA = 32


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_model():
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as AutoVLM
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLM

    processor = AutoProcessor.from_pretrained(MODEL_SRC, **REV_KW)
    if IMG_EDGE:
        processor.image_processor.max_image_size = {"longest_edge": IMG_EDGE}
    model = AutoVLM.from_pretrained(
        MODEL_SRC, **REV_KW, torch_dtype=DTYPE, _attn_implementation=ATTN
    )
    return processor, model, AutoVLM


def build_peft(model):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj)$",
    )
    model = get_peft_model(model, cfg)
    if GRAD_CKPT:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    return model, cfg


def prepare(processor, row: dict) -> dict:
    from PIL import Image

    tok = processor.tokenizer
    img_path = Path(row["image"])
    if not img_path.is_absolute():
        img_path = HERE / img_path
    img = Image.open(img_path).convert("RGB")
    if IMG_EDGE:
        # Imagen CUADRADA de lado IMG_EDGE: así el número de parches que calcula el
        # procesador coincide exactamente con el que espera el modelo.
        from PIL import ImageOps

        img = ImageOps.pad(img, (IMG_EDGE, IMG_EDGE), color=(0, 0, 0))
    elif IMG_SIDE and max(img.size) > IMG_SIDE:
        img.thumbnail((IMG_SIDE, IMG_SIDE))
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"]}]}
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    enc_p = processor(text=prompt, images=[img], return_tensors="pt")
    enc_f = processor(text=prompt + row["answer"] + tok.eos_token, images=[img], return_tensors="pt")
    labels = enc_f["input_ids"].clone()
    n_prompt = enc_p["input_ids"].shape[1]
    labels[:, :n_prompt] = -100
    batch = {
        "input_ids": enc_f["input_ids"],
        "attention_mask": enc_f["attention_mask"],
        "labels": labels,
    }
    for k in ("pixel_values", "pixel_attention_mask", "image_sizes"):
        if k in enc_f:
            v = enc_f[k]
            batch[k] = v.to(DTYPE) if torch.is_floating_point(v) else v
    batch["_prompt_ids"] = enc_p["input_ids"]
    batch["_n_supervised"] = int((labels != -100).sum())
    return batch


def main() -> int:
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    OUT.mkdir(parents=True, exist_ok=True)

    manifest_path = DATA / "manifest.json"
    if not manifest_path.exists():
        sys.path.insert(0, str(HERE))
        from make_data import build

        build(DATA)
    manifest = json.loads(manifest_path.read_text())
    train_rows = manifest["train"]
    log(f"entrenamiento: {len(train_rows)} ejemplos, steps={STEPS}, img_side={IMG_SIDE}, lr={LR}")

    t0 = time.time()
    processor, model, _ = load_model()
    log(f"modelo cargado en {time.time() - t0:.1f}s")
    model, cfg = build_peft(model)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_params = sum(p.numel() for _, p in trainable)
    log(f"LoRA: {len(trainable)} tensores, {n_params/1e6:.2f} M params")

    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=STEPS, pct_start=0.1, anneal_strategy="cos"
    )

    start_step = 0
    ckpt = OUT / "ckpt.pt"
    if RESUME and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["lora"], strict=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start_step = int(state["step"])
        log(f"reanudado en el paso {start_step}")

    csv_path = OUT / "train_log.csv"
    new_file = not csv_path.exists() or start_step == 0
    f_csv = open(csv_path, "w" if new_file else "a", newline="")
    writer = csv.writer(f_csv)
    if new_file:
        writer.writerow(["step", "loss", "lr", "sec", "supervised_tokens", "sample"])

    model.train()
    step = start_step
    t_start = time.time()
    while step < STEPS:
        row = train_rows[step % len(train_rows)]
        batch = prepare(processor, row)
        if step == 0:
            sup = batch["input_ids"][batch["labels"] != -100].flatten()
            log(f"paso 0: prompt={batch['_prompt_ids'].shape[1]} tokens, "
                f"supervisados={batch['_n_supervised']}, texto supervisado="
                + repr(processor.tokenizer.decode(sup, skip_special_tokens=True)))
        t = time.time()
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            pixel_values=batch["pixel_values"],
            pixel_attention_mask=batch.get("pixel_attention_mask"),
        )
        loss = out.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"pérdida no finita en el paso {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - t
        writer.writerow([step, round(loss.item(), 5), f"{sched.get_last_lr()[0]:.2e}",
                         round(dt, 2), batch["_n_supervised"], row["kind"]])
        f_csv.flush()
        eta = (STEPS - step) * ((time.time() - t_start) / (step - start_step))
        log(f"paso {step}/{STEPS} loss={loss.item():.4f} {dt:.1f}s eta={eta/60:.0f}min")

        if step % SAVE_EVERY == 0 or step == STEPS:
            model.save_pretrained(OUT / "adapter")
            torch.save({
                "step": step,
                "lora": {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad},
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            }, ckpt)
            log(f"checkpoint guardado en el paso {step}")

    f_csv.close()
    model.save_pretrained(OUT / "adapter")
    meta = {
        "base_model": MODEL_ID,
        "base_revision": REVISION,
        "local_model_path": MODEL_SRC if MODEL_SRC != MODEL_ID else None,
        "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "target_modules": cfg.target_modules,
                 "trainable_tensors": len(trainable), "trainable_params": n_params},
        "steps": STEPS,
        "img_side": IMG_SIDE,
        "image_longest_edge": IMG_EDGE,
        "attn_implementation": ATTN,
        "lr": LR,
        "device": "cpu",
        "dtype": "bfloat16",
        "grad_checkpointing": GRAD_CKPT,
        "train_examples": len(train_rows),
        "data": "sintética (PIL, generada por felix/make_data.py); ver ficha.md",
        "total_train_seconds": round(time.time() - t_start, 1),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log(f"ENTRENAMIENTO TERMINADO en {(time.time() - t_start)/60:.1f} min -> {OUT/'adapter'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        (OUT / "train_error.txt").write_text(traceback.format_exc())
        sys.exit(1)
