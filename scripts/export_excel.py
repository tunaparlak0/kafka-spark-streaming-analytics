"""Export an Excel overview of the data used in the project.

Usage:
    .venv/bin/python scripts/export_excel.py [--rows 5000]

Writes docs/flights_data_overview.xlsx with sheets:
  Sutunlar     - every column, its meaning and how the model uses it
  Model girdisi - sample rows with only the model inputs, the label and the split
  Ham veri     - the same sample rows with all 32 columns, colored by role
  Turetilen ozellikler - features computed inside the model pipeline
  Bolunme      - train / validation / test sizes
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "processed" / "flights_1m.csv"
DST = ROOT / "docs" / "flights_data_overview.xlsx"

FEATURE, LABEL, FILTER, LEAK, UNUSED = ("Model girdisi", "Etiket kaynağı", "Satır filtresi",
                                        "Çıkarıldı: sızıntı", "Kullanılmadı")
ROLE_FILL = {
    FEATURE: "C6EFCE",  # green
    LABEL: "FFEB9C",    # yellow
    FILTER: "DDEBF7",   # blue
    LEAK: "F8CBAD",     # red
    UNUSED: "E7E6E6",   # gray
}

# column -> (Turkish description, role, note)
COLUMNS = {
    "FL_DATE": ("Uçuş tarihi", FEATURE, "Ay ve haftanın günü buradan türetilir"),
    "AIRLINE": ("Havayolu adı", UNUSED, "AIRLINE_CODE ile aynı bilgi"),
    "AIRLINE_DOT": ("Havayolu adı ve kodu", UNUSED, "AIRLINE_CODE ile aynı bilgi"),
    "AIRLINE_CODE": ("Havayolu kodu (AA, DL, UA...)", FEATURE, "Kategorik"),
    "DOT_CODE": ("Havayolunun DOT kimlik numarası", UNUSED, "AIRLINE_CODE ile aynı bilgi"),
    "FL_NUMBER": ("Uçuş numarası", UNUSED, "Kimlik bilgisi, genellenebilir değil"),
    "ORIGIN": ("Kalkış havalimanı kodu", FEATURE, "Kategorik, ~380 değer"),
    "ORIGIN_CITY": ("Kalkış şehri", UNUSED, "ORIGIN ile aynı bilgi"),
    "DEST": ("Varış havalimanı kodu", FEATURE, "Kategorik"),
    "DEST_CITY": ("Varış şehri", UNUSED, "DEST ile aynı bilgi"),
    "CRS_DEP_TIME": ("Planlanan kalkış saati (ssdd)", FEATURE, "Kalkış saati (0-23) türetilir"),
    "DEP_TIME": ("Gerçek kalkış saati", LEAK, "Kalkıştan sonra belli olur"),
    "DEP_DELAY": ("Kalkış gecikmesi (dk)", LEAK, "Kalkıştan sonra belli olur"),
    "TAXI_OUT": ("Kalkışta taksi süresi (dk)", LEAK, "Kalkıştan sonra belli olur"),
    "WHEELS_OFF": ("Tekerleklerin yerden kesildiği saat", LEAK, "Kalkıştan sonra belli olur"),
    "WHEELS_ON": ("Tekerleklerin yere değdiği saat", LEAK, "İnişte belli olur"),
    "TAXI_IN": ("İnişte taksi süresi (dk)", LEAK, "İnişte belli olur"),
    "CRS_ARR_TIME": ("Planlanan varış saati (ssdd)", FEATURE, "Varış saati (0-23) türetilir"),
    "ARR_TIME": ("Gerçek varış saati", LEAK, "İnişte belli olur"),
    "ARR_DELAY": ("Varış gecikmesi (dk)", LABEL, "Etiket: ARR_DELAY > 15 ise DELAYED = 1"),
    "CANCELLED": ("İptal edildi mi (1 = evet)", FILTER, "İptal edilen uçuşlar eğitimden çıkarıldı"),
    "CANCELLATION_CODE": ("İptal nedeni", LEAK, "Sadece iptal edilen uçuşlarda dolu"),
    "DIVERTED": ("Yönü değiştirildi mi (1 = evet)", FILTER, "Yönü değişen uçuşlar eğitimden çıkarıldı"),
    "CRS_ELAPSED_TIME": ("Planlanan uçuş süresi (dk)", FEATURE, "Sayısal, eksikler medyanla dolduruldu"),
    "ELAPSED_TIME": ("Gerçek uçuş süresi (dk)", LEAK, "İnişte belli olur"),
    "AIR_TIME": ("Havada geçen süre (dk)", LEAK, "İnişte belli olur"),
    "DISTANCE": ("Mesafe (mil)", FEATURE, "Sayısal"),
    "DELAY_DUE_CARRIER": ("Havayolu kaynaklı gecikme (dk)", LEAK, "Sadece geciken uçuşlarda, uçuştan sonra dolar"),
    "DELAY_DUE_WEATHER": ("Hava durumu kaynaklı gecikme (dk)", LEAK, "Sadece geciken uçuşlarda, uçuştan sonra dolar"),
    "DELAY_DUE_NAS": ("Hava trafik sistemi kaynaklı gecikme (dk)", LEAK, "Sadece geciken uçuşlarda, uçuştan sonra dolar"),
    "DELAY_DUE_SECURITY": ("Güvenlik kaynaklı gecikme (dk)", LEAK, "Sadece geciken uçuşlarda, uçuştan sonra dolar"),
    "DELAY_DUE_LATE_AIRCRAFT": ("Önceki uçağın gecikmesi (dk)", LEAK, "Sadece geciken uçuşlarda, uçuştan sonra dolar"),
}

MODEL_COLS = ["FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "CRS_DEP_TIME", "CRS_ARR_TIME",
              "DISTANCE", "CRS_ELAPSED_TIME"]
HEADER_FONT = Font(bold=True)


def split_of(date: str) -> str:
    if date >= "2023-01-01":
        return "Test (2023, akış)"
    if date >= "2022-07-01":
        return "Eğitim / doğrulama (Tem-Ara 2022)"
    return "Eğitim"


def to_number(v: str):
    if v == "":
        return None
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except ValueError:
        return v


def style_sheet(ws, widths=None, freeze="A2"):
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions
    for i, col in enumerate(ws.columns, start=1):
        width = (widths or {}).get(i) or min(45, max(10, max(len(str(c.value or "")) for c in col[:200]) + 2))
        ws.column_dimensions[get_column_letter(i)].width = width


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5000)
    args = ap.parse_args()

    with SRC.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = list(reader)

    idx = {c: i for i, c in enumerate(header)}
    missing = Counter()
    for r in rows:
        for c, i in idx.items():
            if r[i] == "":
                missing[c] += 1
    split_counts = Counter()
    for r in rows:
        if r[idx["CANCELLED"]] == "0.0" and r[idx["DIVERTED"]] == "0.0" and r[idx["ARR_DELAY"]]:
            split_counts[split_of(r[idx["FL_DATE"]])] += 1

    random.seed(42)
    sample = sorted(random.sample(rows, args.rows), key=lambda r: (r[idx["FL_DATE"]], int(r[idx["CRS_DEP_TIME"]])))

    wb = Workbook()

    # 1) column dictionary
    ws = wb.active
    ws.title = "Sutunlar"
    ws.append(["Sütun", "Açıklama", "Rolü", "Not", "Örnek değer", "Eksik değer (%)"])
    example = rows[0]
    for c in header:
        desc, role, note = COLUMNS[c]
        ws.append([c, desc, role, note, to_number(example[idx[c]]), round(missing[c] / len(rows) * 100, 2)])
        ws.cell(ws.max_row, 3).fill = PatternFill("solid", fgColor=ROLE_FILL[role])
    style_sheet(ws, widths={1: 26, 2: 40, 3: 20, 4: 46, 5: 22, 6: 14})
    ws.append([])
    ws.append(["Renkler:"])
    for role, color in ROLE_FILL.items():
        ws.append([role])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=color)

    # 2) model input view
    ws = wb.create_sheet("Model girdisi")
    ws.append(MODEL_COLS + ["ARR_DELAY", "DELAYED (etiket)", "Bölüm"])
    for r in sample:
        if r[idx["CANCELLED"]] != "0.0" or r[idx["DIVERTED"]] != "0.0" or not r[idx["ARR_DELAY"]]:
            continue  # rows without a label are not used for training
        arr = float(r[idx["ARR_DELAY"]])
        ws.append([to_number(r[idx[c]]) for c in MODEL_COLS] + [to_number(r[idx["ARR_DELAY"]]),
                                                               int(arr > 15), split_of(r[idx["FL_DATE"]])])
    for cell in ws[1][:len(MODEL_COLS)]:
        cell.fill = PatternFill("solid", fgColor=ROLE_FILL[FEATURE])
    for cell in ws[1][len(MODEL_COLS):len(MODEL_COLS) + 2]:
        cell.fill = PatternFill("solid", fgColor=ROLE_FILL[LABEL])
    style_sheet(ws)

    # 3) raw sample, all columns
    ws = wb.create_sheet("Ham veri")
    ws.append(header)
    for r in sample:
        ws.append([to_number(v) for v in r])
    for cell in ws[1]:
        cell.fill = PatternFill("solid", fgColor=ROLE_FILL[COLUMNS[cell.value][1]])
    style_sheet(ws, freeze="B2")

    # 4) features derived inside the model pipeline
    ws = wb.create_sheet("Turetilen ozellikler")
    ws.append(["Özellik", "Nasıl hesaplanır", "Kaynak sütun(lar)"])
    derived = [
        ("MONTH", "Uçuş tarihinin ayı (1-12)", "FL_DATE"),
        ("DAY_OF_WEEK", "Haftanın günü (1 = Pazar)", "FL_DATE"),
        ("DEP_HOUR", "Planlanan kalkış saati (0-23)", "CRS_DEP_TIME"),
        ("ARR_HOUR", "Planlanan varış saati (0-23)", "CRS_ARR_TIME"),
        ("ORIGIN_rate", "Kalkış havalimanının geçmiş gecikme oranı", "ORIGIN"),
        ("DEST_rate", "Varış havalimanının geçmiş gecikme oranı", "DEST"),
        ("ROUTE_rate", "Rotanın (kalkış-varış) geçmiş gecikme oranı", "ORIGIN, DEST"),
        ("AIRLINE_ORIGIN_rate", "Havayolunun o havalimanındaki geçmiş gecikme oranı", "AIRLINE_CODE, ORIGIN"),
        ("ORIGIN_HOUR_rate", "Havalimanının o kalkış saatindeki geçmiş gecikme oranı", "ORIGIN, CRS_DEP_TIME"),
    ]
    for row in derived:
        ws.append(list(row))
    ws.append([])
    ws.append(["Not", "Gecikme oranları sadece eğitim verisinden hesaplanır. Eğitim satırları için 5 katlı "
                      "out-of-fold kullanılır: her satırın oranı, kendisinin olmadığı diğer 4 parçadan gelir. "
                      "Az uçuşlu gruplar genel ortalamaya doğru yumuşatılır; hiç görülmemiş gruplar genel "
                      "gecikme oranını (%16,85) alır."])
    ws.cell(ws.max_row, 2).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[ws.max_row].height = 75
    style_sheet(ws, widths={1: 22, 2: 60, 3: 26})

    # 5) split sizes
    ws = wb.create_sheet("Bolunme")
    ws.append(["Bölüm", "Uçuş sayısı", "Açıklama"])
    ws.append(["Toplam örneklem", len(rows), "3M satırlık veriden rastgele 1M satır (seed 42)"])
    ws.append(["İptal / yönü değişen / gecikmesi boş", len(rows) - sum(split_counts.values()),
               "Etiketi olmadığı için eğitimde kullanılmadı"])
    ws.append(["Eğitim", split_counts["Eğitim"], "2019 - Haziran 2022: modeller bununla eğitildi"])
    ws.append(["Eğitim / doğrulama (Tem-Ara 2022)", split_counts["Eğitim / doğrulama (Tem-Ara 2022)"],
               "Modelleri karşılaştırmak için; sonra eğitime eklendi"])
    ws.append(["Test (2023, akış)", split_counts["Test (2023, akış)"],
               "Modelin hiç görmediği veri; Kafka ile akış olarak da gönderilecek"])
    style_sheet(ws, widths={1: 36, 2: 14, 3: 70})

    DST.parent.mkdir(parents=True, exist_ok=True)
    wb.save(DST)
    print(f"wrote {DST} ({args.rows:,} sample rows)")


if __name__ == "__main__":
    main()
