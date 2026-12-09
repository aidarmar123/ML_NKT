"""Подготовить data/classification из готового разбиения data/splits."""

import csv
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "validation", "test")
WELL = "Cкважина"
TARGET = "Факты выявления коррозии НКТ на скважине"
IONS = ("Ca2+", "Mg2+", "Na+ K+", "Cl-", "SO42-", "HCO3-", "CO32-")
PH = "рН воды, ед"
FLOW = "Cредний дебит по жидкости, м3"
WATER_CUT = "Cредняя обводненность, %"
WATER_FLOW = "Расчётный дебит воды, м3/сут"
CO2_MOL = "CO2, % мол,"
CATEGORIES = ("Режим работы ЭЦН", "Диаметр НКТ")
CONDITIONS = (
    PH, WATER_CUT, FLOW, WATER_FLOW, "Температура пластовая, оC",
    "Давление на устье, атм", "Давление пластовое, атм", "CО2, мг/л",
    CO2_MOL, *CATEGORIES,
)
FEATURES = (*IONS, *CONDITIONS)


def prepare():
    output = ROOT / "data/classification"
    output.mkdir(exist_ok=True)
    wells = {}
    with TemporaryDirectory(dir=output) as stage:
        for part in PARTS:
            wells[part] = set()
            with (ROOT / f"data/splits/{part}.csv").open(encoding="utf-8-sig", newline="") as src, (
                Path(stage) / f"{part}.csv"
            ).open("w", encoding="utf-8-sig", newline="") as dst:
                reader = csv.DictReader(src)
                columns = (WELL, *FEATURES, TARGET)
                missing = set(columns) - {WATER_FLOW} - set(reader.fieldnames or [])
                if missing:
                    raise ValueError(f"{part}: отсутствуют столбцы {sorted(missing)}")
                writer = csv.DictWriter(dst, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                for row in reader:
                    if not row[WELL] or row[TARGET] not in {"0", "1"}:
                        raise ValueError(f"{part}: неверный идентификатор или метка")
                    wells[part].add(row[WELL])
                    row[PH] = row[PH].strip().replace(",", ".")
                    row[CO2_MOL] = row[CO2_MOL].strip().replace(",", ".")
                    row[WATER_FLOW] = ""
                    if row[FLOW] and row[WATER_CUT]:
                        row[WATER_FLOW] = float(row[FLOW]) * float(row[WATER_CUT]) / 100
                    writer.writerow(row)
        if any(a & b for a, b in combinations(wells.values(), 2)):
            raise ValueError("Исходные выборки пересекаются по коду скважины")
        for part in PARTS:
            (Path(stage) / f"{part}.csv").replace(output / f"{part}.csv")


if __name__ == "__main__":
    prepare()
