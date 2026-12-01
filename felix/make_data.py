"""Generador de imágenes sintéticas para el piloto Félix (tablet Redmi Pad SE).

Escenas dibujadas con PIL -- NO son fotos reales. Sirven solo para comprobar
que la tubería de entrenamiento funciona. Ver ficha.md (límites).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 448, 320

# (id, tipo, LED, descripción correcta, respuesta esperada en español)
SCENES = [
    ("apagada", "pantalla negra, sin LED, sin reflejos", None,
     "La pantalla está apagada", "La pantalla está apagada. Enciende la tablet con el botón de encendido y espera unos segundos."),
    ("encendida_ok", "pantalla con interfaz normal, LED verde", "green",
     "La tablet está encendida y funcionando", "La tablet está encendida y funciona con normalidad. No hay ninguna avería."),
    ("cargando", "pantalla con icono de batería, LED naranja", "orange",
     "La tablet está cargando", "La tablet está cargando. El LED naranja indica que la batería se está cargando."),
    ("rayas", "pantalla con líneas verticales de colores", None,
     "Hay daño en el panel", "Se ven líneas sobre la pantalla: parece un fallo del panel o del conector. Es una avería, no una pantalla apagada."),
    ("sin_senal", "pantalla con mensaje de error", None,
     "Hay un mensaje de error en pantalla", "La pantalla enciende y muestra un mensaje de error. El panel funciona; el problema es de software o de conexión."),
    ("rota", "cristal agrietado sobre pantalla encendida", None,
     "El cristal está roto", "El cristal está agrietado. La pantalla enciende, pero el táctil puede fallar: hace falta cambiar el cristal."),
]


def _font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def draw_scene(kind: str, seed: int) -> Image.Image:
    rnd = random.Random(seed)
    img = Image.new("RGB", (W, H), (28, 26, 30))
    d = ImageDraw.Draw(img)
    # mesa
    d.rectangle([0, 250, W, H], fill=(58, 50, 44))
    # cuerpo de la tablet (vertical, como el Redmi Pad SE)
    x0, y0, x1, y1 = 120, 20, 328, 262
    d.rounded_rectangle([x0, y0, x1, y1], 10, fill=(38, 38, 42), outline=(88, 88, 94), width=2)
    sx0, sy0, sx1, sy1 = x0 + 9, y0 + 9, x1 - 9, y1 - 9

    led = {"apagada": None, "encendida_ok": "green", "cargando": "orange",
           "rayas": None, "sin_senal": None, "rota": None}[kind]

    if kind == "apagada":
        d.rectangle([sx0, sy0, sx1, sy1], fill=(9, 9, 11))
        # leve reflejo diagonal para que no sea negro plano
        d.polygon([(sx0, sy1), (sx0 + 60, sy1), (sx1, sy0 + 40), (sx1, sy0 + 90)], fill=(17, 18, 22))
    else:
        d.rectangle([sx0, sy0, sx1, sy1], fill=(236, 238, 242))
        if kind in ("encendida_ok", "rota"):
            d.rectangle([sx0, sy0, sx1, sy0 + 18], fill=(70, 120, 200))
            for i in range(4):
                yy = sy0 + 40 + i * 42
                d.rounded_rectangle([sx0 + 12, yy, sx1 - 12, yy + 30], 6,
                                    fill=(random.Random(seed + i).choice(
                                        [(210, 214, 220), (190, 200, 215), (200, 210, 200)])))
        elif kind == "cargando":
            cx, cy = (sx0 + sx1) // 2, (sy0 + sy1) // 2
            d.rounded_rectangle([cx - 34, cy - 60, cx + 34, cy + 60], 8, outline=(40, 40, 40), width=4)
            d.rectangle([cx - 34, cy + 5, cx + 34, cy + 60], fill=(90, 200, 110))
            d.rectangle([cx - 10, cy + 60, cx + 10, cy + 72], fill=(40, 40, 40))
        elif kind == "rayas":
            for i in range(14):
                x = sx0 + rnd.randint(0, sx1 - sx0)
                d.line([(x, sy0), (x + rnd.randint(-20, 20), sy1)],
                       fill=rnd.choice([(20, 20, 20), (250, 250, 250), (30, 120, 200), (200, 40, 40)]),
                       width=rnd.randint(1, 5))
        elif kind == "sin_senal":
            d.rectangle([sx0, sy0, sx1, sy1], fill=(250, 250, 250))
            d.ellipse([(sx0 + sx1) // 2 - 38, sy0 + 60, (sx0 + sx1) // 2 + 38, sy0 + 136],
                      outline=(200, 60, 60), width=6)
            d.text(((sx0 + sx1) // 2 - 18, sy0 + 84), "!", font=_font(48), fill=(200, 60, 60))
            d.text((sx0 + 22, sy0 + 158), "Sin conexion", font=_font(16), fill=(60, 60, 60))
            d.text((sx0 + 22, sy0 + 180), "Reintentar", font=_font(14), fill=(120, 120, 130))
        if kind == "rota":
            for _ in range(5):
                x = rnd.randint(sx0, sx1 - 30)
                y = rnd.randint(sy0, sy1 - 40)
                d.line([(x, y), (x + rnd.randint(-40, 40), y + rnd.randint(20, 70))],
                       fill=(255, 255, 255), width=2)
                d.line([(x + 2, y), (x + rnd.randint(-40, 40) + 2, y + rnd.randint(20, 70))],
                       fill=(90, 90, 100), width=1)

    if led == "green":
        d.ellipse([x0 + 6, y0 + 60, x0 + 14, y0 + 68], fill=(60, 230, 90))
    elif led == "orange":
        d.ellipse([x0 + 6, y0 + 60, x0 + 14, y0 + 68], fill=(250, 160, 40))
    return img


QUESTION = "¿Qué le pasa a la tablet en la imagen? Responde en una frase."
PROMPT_VARIANTS = [
    QUESTION,
    "Mira la foto de la tablet y dime qué estado tiene.",
    "¿Está apagada la pantalla o hay una avería? Justifica brevemente.",
]


def build(out_dir: Path, n_train: int = 96, n_eval: int = 24) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    per = max(1, n_train // len(SCENES))
    for kind_idx, (kind, desc, led, label, answer) in enumerate(SCENES):
        for i in range(per):
            seed = kind_idx * 1000 + i
            p = out_dir / f"{kind}_{i:03d}.png"
            draw_scene(kind, seed).save(p)
            rows.append({"image": str(p), "kind": kind, "desc": desc,
                         "question": PROMPT_VARIANTS[i % len(PROMPT_VARIANTS)],
                         "answer": answer, "split": "train"})
    eval_rows = []
    for kind_idx, (kind, desc, led, label, answer) in enumerate(SCENES):
        for i in range(max(1, n_eval // len(SCENES))):
            seed = 50000 + kind_idx * 1000 + i
            p = out_dir / f"eval_{kind}_{i:03d}.png"
            draw_scene(kind, seed).save(p)
            eval_rows.append({"image": str(p), "kind": kind, "desc": desc,
                              "question": PROMPT_VARIANTS[(i + 2) % len(PROMPT_VARIANTS)],
                              "answer": answer, "split": "eval"})
    manifest = {"train": rows, "eval": eval_rows}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    return manifest


if __name__ == "__main__":
    import sys
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    m = build(d)
    print(f"train={len(m['train'])} eval={len(m['eval'])} -> {d}")
