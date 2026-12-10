"""Подготовить data/regression из готового разбиения data/splits."""

import csv
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "validation", "test")
WELL = "Cкважина"
DO = "ДО"
FIELD = "Месторождение"
PLAST = "Пласт"
REG_TARGET = "Зафиксированная скорость коррозии, мм/год"
WALL_COL = "Толщина стенки НКТ, мм"
NNO_COL = "ННО текущ., сут"

REG_CORE_8 = (
    "Cредняя обводненность, %",
    "Cредний дебит по жидкости, м3",
    "Температура пластовая, оC",
    "рН воды, ед",
    "CО2, мг/л",
    "Cl-",
    "HCO3-",
    "Ca2+",
)
REG_EXTRA_NUM = (
    "Mg2+",
    "Na+ K+",
    "SO42-",
    "CO32-",
    "Давление на устье, атм",
    "Давление пластовое, атм",
    "CO2, % мол,",
    "Глубина скважины, м",
    "Глубина спуска насоса, м",
    "Плотность воды, кг/м3",
)
REG_CATS = ("Режим работы ЭЦН",)
REG_FEATURES = (*REG_CORE_8, *REG_EXTRA_NUM, *REG_CATS)
REG_NUMERIC = (*REG_CORE_8, *REG_EXTRA_NUM)
REG_COLUMNS = (WELL, DO, FIELD, PLAST, *REG_FEATURES, REG_TARGET)


def _norm_num(value: str) -> str:
    return value.strip().replace(",", ".")


def prepare() -> None:
    output = ROOT / "data/regression"
    output.mkdir(exist_ok=True)
    wells: dict[str, set[str]] = {}
    stats: list[str] = []

    with TemporaryDirectory(dir=output) as stage:
        for part in PARTS:
            wells[part] = set()
            fields: set[str] = set()
            rows_written = 0
            max_err = 0.0

            src_path = ROOT / f"data/splits/{part}.csv"
            dst_path = Path(stage) / f"{part}.csv"
            with src_path.open(encoding="utf-8-sig", newline="") as src, dst_path.open(
                "w", encoding="utf-8-sig", newline=""
            ) as dst:
                reader = csv.DictReader(src)
                required = set(REG_COLUMNS) | {WALL_COL, NNO_COL}
                missing = required - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"{part}: отсутствуют столбцы {sorted(missing)}")

                writer = csv.DictWriter(dst, fieldnames=REG_COLUMNS, extrasaction="ignore")
                writer.writeheader()

                for line_no, row in enumerate(reader, start=2):
                    raw_target = _norm_num(row[REG_TARGET])
                    if not raw_target:
                        continue

                    y = float(raw_target)
                    if y <= 0:
                        raise ValueError(f"{part}:{line_no}: целевая скорость <= 0 ({y})")

                    for key in (WELL, DO, FIELD, PLAST):
                        row[key] = row[key].strip()
                        if not row[key]:
                            raise ValueError(f"{part}:{line_no}: пустое служебное поле {key!r}")

                    wall = float(_norm_num(row[WALL_COL]))
                    nno = float(_norm_num(row[NNO_COL]))
                    if wall <= 0 or nno <= 0:
                        raise ValueError(f"{part}:{line_no}: некорректные wall={wall}, nno={nno}")
                    err = abs(y - 365.0 * wall / nno)
                    if err >= 1e-9:
                        raise ValueError(
                            f"{part}:{line_no}: нарушение формулы 365*wall/nno (err={err:.3e})"
                        )
                    max_err = max(max_err, err)

                    for col in REG_NUMERIC:
                        val = _norm_num(row[col])
                        if val:
                            float(val)
                        row[col] = val
                    for col in REG_CATS:
                        row[col] = row[col].strip()
                    row[REG_TARGET] = raw_target

                    wells[part].add(row[WELL])
                    fields.add(row[FIELD])
                    writer.writerow(row)
                    rows_written += 1

            stats.append(
                f"{part}: rows={rows_written}, wells={len(wells[part])}, "
                f"fields={len(fields)}, max|y-365*wall/nno|={max_err:.2e}"
            )

        for a, b in combinations(PARTS, 2):
            overlap = wells[a] & wells[b]
            if overlap:
                raise ValueError(
                    f"Пересечение скважин между {a} и {b}: {len(overlap)} ({sorted(overlap)[:5]})"
                )

        for part in PARTS:
            (Path(stage) / f"{part}.csv").replace(output / f"{part}.csv")

    for line in stats:
        print(line)
    print("well_overlap=0")


if __name__ == "__main__":
    prepare()
