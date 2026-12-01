"""Sube el adaptador LoRA a Hugging Face usando el token del entorno (HF_TOKEN).

No imprime ni guarda el token. Crea/reutiliza el repositorio indicado y sube:
  adapter/, train_log.csv, train_meta.json, eval.json, ficha.md, make_data.py,
  train_lora.py, eval_compare.py, smoke_step.py

Uso: HF_TOKEN=... python felix/upload_hf.py <usuario>/<repo> [--private]
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def main() -> int:
    if len(sys.argv) < 2:
        print("uso: upload_hf.py <usuario>/<repo> [--private]")
        return 2
    repo_id = sys.argv[1]
    private = "--private" in sys.argv
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("FALTA HF_TOKEN en el entorno")
        return 2

    api = HfApi(token=token)
    who = api.whoami()
    print("cuenta:", who.get("name"))

    create_repo(repo_id, token=token, private=private, exist_ok=True, repo_type="model")
    print("repo listo:", repo_id, "(private)" if private else "(público)")

    files = [
        OUT / "adapter" / "adapter_config.json",
        OUT / "adapter" / "adapter_model.safetensors",
        OUT / "train_log.csv",
        OUT / "train_meta.json",
        OUT / "eval.json",
        OUT / "README.md",
        HERE / "ficha.md",
        HERE / "make_data.py",
        HERE / "train_lora.py",
        HERE / "eval_compare.py",
        HERE / "smoke_step.py",
    ]
    for f in files:
        if not f.exists():
            print("AVISO: falta", f)
            continue

    api.upload_file(path_or_fileobj=str(OUT / "adapter" / "adapter_model.safetensors"),
                    path_in_repo="adapter_model.safetensors", repo_id=repo_id, token=token)
    api.upload_file(path_or_fileobj=str(OUT / "adapter" / "adapter_config.json"),
                    path_in_repo="adapter_config.json", repo_id=repo_id, token=token)
    for f in files:
        if f.name in ("adapter_model.safetensors", "adapter_config.json") or not f.exists():
            continue
        api.upload_file(path_or_fileobj=str(f), path_in_repo=f"repro/{f.name}",
                        repo_id=repo_id, token=token) if f.suffix == ".py" else \
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=repo_id, token=token)

    url = f"https://huggingface.co/{repo_id}"
    (OUT / "hf_repo.json").write_text(json.dumps({"repo_id": repo_id, "url": url,
                                                  "private": private}, indent=1))
    print("SUBIDO:", url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
