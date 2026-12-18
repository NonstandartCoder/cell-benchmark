from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAIR_ORDER = ["A vs B", "A vs C", "B vs C", "A vs GT", "B vs GT", "C vs GT"]
DATASET_ORDER = ["PhC-C2DH-U373", "DIC-C2DH-HeLa"]


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


def plot_nf(csv_path: Path, output_path: Path) -> pd.DataFrame:
    data = pd.read_csv(csv_path)
    data = data[data["feature"] == "classic_mean"].copy()
    if "scope" in data:
        data = data[data["scope"] == "dataset"].copy()
    if data.empty:
        raise ValueError("No pooled dataset-level classic_mean rows to report")
    data["pair"] = pd.Categorical(data["pair"], PAIR_ORDER, ordered=True)
    datasets = [name for name in DATASET_ORDER if name in set(data["dataset"])]
    datasets += sorted(set(data["dataset"]) - set(datasets))
    fig, axes = plt.subplots(1, len(datasets), figsize=(8 * len(datasets), 5.8), dpi=150, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        subset = data[data["dataset"] == dataset].sort_values("pair")
        x = range(len(subset))
        ax.bar(x, subset["systematic"], color="#D17A22", label="systematic")
        ax.bar(x, subset["random"], bottom=subset["systematic"], color="#236B8E", label="random")
        for index, row in enumerate(subset.itertuples()):
            if dataset == "DIC-C2DH-HeLa" and "C" in row.pair:
                ax.bar(index, row.noise, fill=False, edgecolor="#555555", hatch="//", linewidth=0)
            ax.text(index, row.noise + 0.025, f"{row.noise:.3f}", ha="center", fontsize=10, fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{row.pair}\nn={int(row.n)}" for row in subset.itertuples()], fontsize=9)
        ax.set_title(dataset)
        ax.set_ylabel("Noise Fraction (меньше — лучше)")
        ax.set_ylim(0, max(1.25, float(subset["noise"].max()) + 0.18))
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].legend(loc="upper left")
    fig.suptitle("Метрика Арины: classic_mean NF, systematic + random", fontsize=15)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return data


def generate_nf_report(csv_path: Path, output_dir: Path) -> Path:
    data = plot_nf(csv_path, output_dir / "nf_historical.png")
    display = data[["dataset", "pair", "n", "noise", "systematic", "random"]].copy()
    display["n"] = display["n"].astype(int)
    for column in ["noise", "systematic", "random"]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display.columns = ["Набор", "Пара", "n", "NF", "Systematic", "Random"]
    text = f"""# Метрика Арины: Noise Fraction сегментации

## Что интегрировано

В проект перенесён без изменения предоставленный внешний `segmentation_noise.py`; его SHA-256 зафиксирован в `results/nf_provenance.json`. NF вычисляется для сопоставленных клеток-кадров по формуле `mean((x-y)^2) / (2 * (Var(concat(x,y), ddof=0) + 1e-12))`. Дополнительно вычисляются `systematic = mean(x-y)^2 / D` и `random = Var(x-y, ddof=0) / D`. Для `classic_mean` пять признаков — log area, aspect ratio, circularity, solidity и shape index — усредняются с одинаковыми весами. Минимум для расчёта — 15 совпадений. **Меньше NF — ближе форма; 0 означает совпадение; значение не является процентом шума.**

![Noise Fraction](nf_historical.png)

## Присланные результаты

{_table(display)}

Это исторические результаты Арины на CTC train, серии 01 и 02 объединены. Отдельной валидации и официального test-прогона не было; контрольные суммы её исходных архивов не сохранились. Числа приняты как предоставленный baseline, а не представлены как независимо воспроизведённые из масок результаты. Сам скрипт проверен проектными тестами на аналитических примерах.

## Модели и диагностика сопоставления

- **A:** Cellpose-SAM, Cellpose 4.
- **B:** Cellpose 3.1.1.3, `cyto3`; диаметр 65 пикселей для U373 и 117 пикселей для HeLa.
- **C:** CellSAM `general` v1.2.

Медианный IoU по присланному отчёту:

| Набор | A–B | A–C | B–C |
|---|---:|---:|---:|
| PhC-C2DH-U373 | 0,94 | 0,86 | 0,87 |
| DIC-C2DH-HeLa | 0,91 | 0,36 | 0,37 |

Для Cellpose-SAM на U373 подходящая маска найдена для 86,5% TRA-маркеров. Эти диагностики необходимы для интерпретации NF, но не заменяют полный coverage/missing/merged/border-отчёт для каждой модели и пары.

## Решение для MVP

На **PhC-C2DH-U373** допустимы пары A–B, A–C и B–C для whole-cell track: модели в основном сегментируют одну и ту же целую клетку. На **DIC-C2DH-HeLa** в MVP входит A–B; пары с CellSAM отмечены как `diagnostic_only_different_object`, поскольку CellSAM часто выделяет ядро вместо целой клетки. Медианная площадь CellSAM на HeLa составила 36% от Cellpose-SAM по отчёту Арины. Синтетический Fluo-N2DH-SIM+ остаётся отдельным nuclear track. BF-C2DL-MuSC и Fluo-C2DL-MSC — кандидаты до аудита всех моделей, а не автоматически принятые MVP-наборы.

## Обязательные ограничения

NF условен на успешном сопоставлении двух масок и сам не измеряет полноту. Для каждого нового запуска необходимо сообщать `n`, coverage по всем TRA-маркерам, медианный IoU, missing/merged и border-contact. Нельзя выбирать датасет только по минимальному NF: модель с большим числом пропусков может получить обманчиво малое расхождение на оставшихся клетках. Объединённые клетки-кадры не являются независимыми биологическими повторностями; для подтвердительного сравнения нужен bootstrap по последовательностям и заранее зафиксированный split.
"""
    destination = output_dir / "NF.md"
    destination.write_text(text, encoding="utf-8")
    return destination
