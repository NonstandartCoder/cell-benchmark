from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "DIC-C2DH-HeLa": "#236B8E",
    "Fluo-N2DL-HeLa": "#D17A22",
    "PhC-C2DL-PSC": "#668F4D",
    "Fluo-N2DH-SIM+": "#8B5FA8",
    "PhC-C2DH-U373": "#C44E52",
    "Fluo-C2DL-MSC": "#4C9A9A",
}


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "Нет данных."
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _summary_display(summary: pd.DataFrame) -> pd.DataFrame:
    display = summary[["dataset", "model", "auc_error", "long_short_growth", "mean_coverage", "mean_count_mae"]].copy()
    display.columns = ["Набор", "Модель", "AUC ошибки", "Рост long/short", "Покрытие", "MAE числа клеток"]
    for column in ["AUC ошибки", "Рост long/short", "Покрытие", "MAE числа клеток"]:
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    return display


def _plot_clean(by_horizon: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    for (dataset, model), group in by_horizon.groupby(["dataset", "model"]):
        group = group.sort_values("horizon")
        ax.plot(
            group["horizon"], group["rmse_normalized"],
            marker="o", linewidth=2, markersize=4,
            color=COLORS.get(dataset, "#555555"),
            linestyle="-" if model == "persistence" else "--",
            label=f"{dataset} · {model}",
        )
    ax.set_title("Ошибка baseline-роллаута по горизонту")
    ax.set_xlabel("Горизонт h, кадров")
    ax.set_ylabel("Нормированный RMSE положения")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_corruption(by_horizon: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=150)
    maximum_horizon = by_horizon["horizon"].max()
    for dataset, group in by_horizon[by_horizon["horizon"] == maximum_horizon].groupby("dataset"):
        jitter = group[group["corruption"].str.startswith("jitter")].sort_values("jitter_px")
        drop = group[group["corruption"].str.startswith("drop")].sort_values("drop_fraction")
        color = COLORS.get(dataset, "#555555")
        axes[0].plot(jitter["jitter_px"], jitter["rmse_normalized"], marker="o", color=color, label=dataset)
        axes[1].plot(drop["drop_fraction"], drop["rmse_normalized"], marker="o", color=color, label=dataset)
        axes[2].plot(drop["drop_fraction"], drop["coverage"], marker="o", color=color, label=dataset)
    axes[0].set_title(f"Дрожание центроидов, h={maximum_horizon}")
    axes[0].set_xlabel("σ jitter, пикселей")
    axes[1].set_title(f"Пропуск объектов, h={maximum_horizon}")
    axes[1].set_xlabel("Доля удалённых объектов")
    axes[2].set_title(f"Покрытие треков, h={maximum_horizon}")
    axes[2].set_xlabel("Доля удалённых объектов")
    axes[0].set_ylabel("Нормированный RMSE")
    axes[1].set_ylabel("Нормированный RMSE")
    axes[2].set_ylabel("Доля сопоставленных стартовых треков")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def generate_report(results_root: Path, destination: Path) -> None:
    by_horizon = pd.read_csv(results_root / "rollout_by_horizon.csv")
    summary = pd.read_csv(results_root / "rollout_summary.csv")
    _plot_clean(by_horizon, results_root / "rollout.png")
    summary_display = _summary_display(summary)

    candidate_section = ""
    candidate_path = results_root / "candidate_rollout_summary.csv"
    if candidate_path.exists():
        candidate = pd.read_csv(candidate_path)
        candidate_section = (
            "## Baseline для MVP-кандидата\n\n"
            "Fluo-C2DL-MSC проверен как источник tracking GT, но остаётся кандидатом "
            "до all-model whole-cell/coverage/border аудита. Эти значения не входят "
            "в core-сводку выше и не являются принятием набора в сегментационный MVP.\n\n"
            + _markdown_table(_summary_display(candidate))
        )
        candidate_horizons_path = results_root / "candidate_rollout_by_horizon.csv"
        if candidate_horizons_path.exists():
            candidate_horizons = sorted(pd.read_csv(candidate_horizons_path)["horizon"].unique())
            if max(candidate_horizons) < 50:
                horizon_text = ", ".join(str(value) for value in candidate_horizons)
                candidate_section += (
                    f"\n\nГоризонты кандидата: h = {horizon_text}. Обе серии MSC содержат "
                    "по 48 кадров, поэтому h = 50 недоступен; candidate AUC нельзя "
                    "напрямую сравнивать с core AUC на h = 1–50."
                )
        candidate_validation_path = results_root / "candidate_validation.json"
        if candidate_validation_path.exists():
            candidate_validation = json.loads(candidate_validation_path.read_text(encoding="utf-8"))
            candidate_sequences = [sequence for dataset in candidate_validation for sequence in dataset["sequences"]]
            candidate_section += (
                f"\n\nКонвертировано последовательностей: **{len(candidate_sequences)}**; "
                f"кадров: **{sum(row['frames'] for row in candidate_sequences)}**; "
                f"экземпляров: **{sum(row['instances'] for row in candidate_sequences)}**; "
                f"треков: **{sum(row['tracks'] for row in candidate_sequences)}**; "
                f"division links: **{sum(row['division_links'] for row in candidate_sequences)}**."
            )

    comparisons = []
    for dataset, group in summary.groupby("dataset"):
        indexed = group.set_index("model")
        if {"persistence", "constant_velocity"}.issubset(indexed.index):
            persistence = indexed.loc["persistence", "auc_error"]
            velocity = indexed.loc["constant_velocity", "auc_error"]
            winner = "constant_velocity" if velocity < persistence else "persistence"
            comparisons.append(
                f"- **{dataset}:** меньший AUC ошибки у `{winner}` "
                f"({min(persistence, velocity):.4f} против {max(persistence, velocity):.4f})."
            )

    corruption_section = "Corruption-тест не запускался."
    corruption_path = results_root / "corruption_by_horizon.csv"
    if corruption_path.exists():
        corruption = pd.read_csv(corruption_path)
        _plot_corruption(corruption, results_root / "corruption.png")
        corruption_section = "![Corruption-тесты](corruption.png)\n\nТесты выполнены парно на тех же стартовых окнах. При object drop RMSE считается только по сохранившимся совпадениям, поэтому его снижение не означает улучшение модели: потерю объектов нужно читать через coverage и count error. Это проверка pipeline, а не метрика Арины."

    nf_section = ""
    nf_path = results_root / "nf_historical.csv"
    if nf_path.exists():
        from ..segmentation.report import generate_nf_report
        generate_nf_report(nf_path, results_root)
        nf_section = (
            "## Ось устойчивости к сегментации: метрика Арины\n\n"
            "Интегрирована исходная Noise Fraction без изменения формулы. "
            "Ниже — предоставленные Ариной pooled-результаты на CTC train, "
            "а не независимо воспроизведённые из исходных масок значения. "
            "Подробное определение и ограничения: [NF.md](NF.md).\n\n"
            "![Noise Fraction](nf_historical.png)\n\n"
            "Для whole-cell MVP на U373 допустимы все три пары моделей; "
            "на HeLa основная пара — A–B, а пары с CellSAM остаются диагностикой другого объекта."
        )

    validation_path = results_root / "validation.json"
    validation_section = ""
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        rows = []
        for dataset in validation:
            for sequence in dataset["sequences"]:
                rows.append({
                    "Набор": dataset["dataset"], "Seq": sequence["sequence_id"],
                    "Кадры": sequence["frames"], "Экземпляры": sequence["instances"],
                    "Треки": sequence["tracks"], "Division links": sequence["division_links"],
                })
        table = pd.DataFrame(rows)
        totals = table[["Кадры", "Экземпляры", "Треки", "Division links"]].sum()
        fmt = lambda value: f"{int(value):,}".replace(",", " ")
        validation_section = (
            "## Проверка конвертации\n\n"
            f"Всего: **{fmt(totals['Кадры'])} кадров**, "
            f"**{fmt(totals['Экземпляры'])} экземпляров**, "
            f"**{fmt(totals['Треки'])} треков**, "
            f"**{fmt(totals['Division links'])} division links**."
            + "\n\n" + _markdown_table(table)
        )

    text = f"""# Первые результаты cell-dynamics-benchmark v0.3

## Что уже работает

Выполнены загрузка официальных CTC training-архивов, конвертация tracking GT в единый формат, проверка ссылок lineage и два детерминированных baseline-роллаута. `persistence` сохраняет последнее состояние, `constant_velocity` экстраполирует последний наблюдаемый сдвиг. Будущий ground truth используется только для оценки. Это **проверка инфраструктуры** и исходный baseline-результат. Отдельные `model_proof_*` таблицы проверяют все восемь исполняемых методов, но не являются итоговым рейтингом.

![Кривые роллаута](rollout.png)

## Сводные показатели

{_markdown_table(summary_display)}

AUC вычислен по кривой нормированного RMSE на доступных горизонтах; меньше лучше. Рост long/short сравнивает среднюю ошибку на h ≥ 20 и h ≤ 5. Покрытие — доля стартовых треков, для которых найден эталонный трек на горизонте; ошибка численности сообщается отдельно, чтобы не скрыть исчезновение объектов внутри RMSE сопоставленных клеток.

{chr(10).join(comparisons)}

{candidate_section}

## Первые corruption-тесты

{corruption_section}

{nf_section}

{validation_section}

## Границы результата

В текущей версии оцениваются только положения размеченных CTC-треков и численность объектов. Маски real gold tracking truth не трактуются как полная морфология, а `unknown_termination` не превращается в гибель. Division links проверены структурно, но event F1 для обучаемых моделей ещё не вычисляется. Noise Fraction Арины интегрирована из исходного скрипта; её исторические pooled-значения отделены от новых rollout-результатов и требуют coverage/IoU/n при интерпретации. Условия использования данных: официальная страница [CTC](https://celltrackingchallenge.net/datasets/).
"""
    destination.write_text(text, encoding="utf-8")
