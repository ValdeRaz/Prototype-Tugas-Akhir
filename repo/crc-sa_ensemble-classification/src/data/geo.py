import csv
import gzip

import pandas as pd


def read_series_matrix(file):
    meta, start = {}, None
    with gzip.open(file, "rt", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle):
            if line.startswith("!series_matrix_table_begin"):
                start = number + 1
                break
            row = next(csv.reader([line.rstrip("\n")], delimiter="\t", quotechar='"'))
            if row and row[0]:
                meta.setdefault(row[0], []).append(row[1:])
    expression = pd.read_csv(file, sep="\t", skiprows=start, index_col=0, comment="!", compression="gzip")
    return meta, expression


def sample_table(meta):
    table = pd.DataFrame(
        {"title": meta["!Sample_title"][0]}, index=meta["!Sample_geo_accession"][0]
    )
    for row in meta["!Sample_characteristics_ch1"]:
        name = row[0].split(": ", 1)[0]
        table[name] = [value.split(": ", 1)[1] for value in row]
    table["patient"] = table["title"].str.extract(r"patient (\d+)")[0]
    return table


def build_dataset(table, expression, tissue, labels, allow_repeated_patients=False):
    tissues = [tissue] if isinstance(tissue, str) else tissue
    chosen = table[table["tissue"].isin(tissues) & table["metastasis"].isin(labels)].copy()
    chosen["recurrence"] = chosen["metastasis"].map(labels).astype(int)
    if not allow_repeated_patients and chosen["patient"].duplicated().any():
        raise ValueError("more than one specimen per patient; patient-grouped splitting is required")
    probes = expression[chosen.index].T
    probes.index.name = None
    return pd.concat([chosen[["patient", "recurrence", "stage"]], probes], axis=1)
