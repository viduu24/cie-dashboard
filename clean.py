#!/usr/bin/env python3
"""
clean.py — Step 1 of the canine CIE multi-omics pipeline: CLEAN + VALIDATE.

Runs entirely on your own machine. Nothing is uploaded anywhere.

  1. Put your raw files in data/raw/ (names set in CONFIG below)
  2. python clean.py
  3. Read data/clean/validation_report.md  — fix ERRORs, decide on WARNs
  4. Re-run until you are happy, then move on to EDA / the dashboard

What it does
  16S        : reads ASV table (+ "# Constructed from biom" line), SILVA taxonomy
               (fixes Excel-mangled confidence), QIIME2 metadata (drops #q2:types row)
  Metabolome : reads every lipid / polar version, splits sample info vs features,
               separates internal standards, handles duplicate columns, flags QC/blank rows,
               blanks/"<LOD" -> missing, compares versions to each other
  Clinical   : reads clinical.csv (hand-made from the patient summary .docx)
  Linking    : builds ONE sample map keyed on Dog + Visit across all datasets and
               flags name / date / stage / CE-type disagreements
  QC         : optional MultiQC general-stats file

Outputs (data/clean/)
  asv_counts.csv          ASV x sample counts (all sequenced samples)
  taxonomy.csv            ASV -> Domain..Species, label, confidence
  samples_16s.csv         cleaned 16S metadata (+ read depth, in_asv_table)
  lipid_raw.csv           samples x lipids (raw peak areas, index = sample_key)
  lipid_samples.csv       sample info for lipid file (weight, stage, ...)
  lipid_features.csv      lipid annotation (class, % missing)
  lipid_standards.csv     internal standards per sample
  polar_*                 same four files for polar metabolites
  clinical_clean.csv
  sample_map.csv          one row per Dog + Visit: which data exists, IDs in each dataset
  multiqc_clean.csv       (if MultiQC file given)
  validation_report.md

Raw values are NOT normalised here on purpose — normalisation is a choice
(weight? internal standard? both?) that you should make after reading the report.
"""
import csv
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================
# CONFIG — edit file names to match yours. First file in each list = the one you trust.
# =============================================================================
CONFIG = {
    "raw_dir": "data/raw",
    "out_dir": "data/clean",
    "asv_table": "ASV table.xlsx",
    "taxonomy": "Taxonomy_Silva_ASV.xlsx",
    "metadata_16s": "Metadata_Multiomics_16S.xlsx",
    # "file.xlsx::Sheet name" reads a specific sheet. First entry = the version used downstream.
    # LC_MS exports: weight = extraction weight x (mg_dry / mg_wet) = dry-matter weight.
    # Data Matrix sheets (facility originals): weight = wet extraction weight; include internal standards + QCs.
    # Data Matrix[1].xlsx and [2].xlsx are byte-identical copies of the polar Data Matrix: not listed.
    "lipid_files": [
        "MA_JD_255_LC_MS_Lipid.xlsx",
        "MA-JD-255_IBDLipidomics Data Matrix.xlsx::MA-JD-255_IBD Dog Faecal Lipido",
    ],
    "polar_files": [
        "MA_JD_255_LC_MS_Polar.xlsx",
        "MA-JD-255_LCMS_Polar_Data Matrix.xlsx::MH-Pro_combined",
    ],
    "samples_info": "MA-JD-255_LCMS_Polar_Data Matrix.xlsx::Samples Info",   # mg_wet, mg_dry, weights
    "clinical": None,  # "clinical.csv" once you make it from Patient summary.docx                       # set to None if you don't have it yet
    "multiqc": None,  # "multiqc_general_stats.txt"           # from multiqc_data/ ; None to skip
    "date_format_16s": ["%d/%m/%y", "%d/%m/%Y"],      # 16S metadata = day/month
    "date_format_metab": ["%m/%d/%Y", "%m/%d/%y"],    # metabolomics = month/day
    "link_sample_type": "faeces",                   # which 16S samples are linked to (faecal) metabolomics
    "min_reads": 5000,                                # flag 16S samples below this depth
    "max_date_gap_days": 3,                           # flag same Dog+Visit with dates further apart
    "max_missing_feature": 0.5,                       # flag features missing in > 50% of samples
}

# =============================================================================
# Report helpers
# =============================================================================
ISSUES, _SECTION = [], ["setup"]


def section(title):
    _SECTION[0] = title
    print(f"\n=== {title} ===")


def note(level, msg):
    """level: ERROR (must fix), WARN (decide), INFO (fyi)"""
    ISSUES.append({"section": _SECTION[0], "level": level, "message": msg})
    print(f"  [{level:5}] {msg}")


def preview(items, n=8):
    items = list(items)
    s = ", ".join(map(str, items[:n]))
    return s + (f" … (+{len(items) - n} more)" if len(items) > n else "")


def norm_col(c):
    return re.sub(r"[^a-z0-9]+", "_", str(c).lower()).strip("_")


def cell(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return str(x).strip()


# =============================================================================
# Generic reader that keeps duplicate column names and finds the real header row
# =============================================================================
def split_sheet(path):
    """'data/raw/file.xlsx::Sheet' -> (Path('data/raw/file.xlsx'), 'Sheet')"""
    s = str(path)
    if "::" in s:
        f, sheet = s.split("::", 1)
        return Path(f), sheet
    return Path(s), 0


def read_with_header(path, is_header):
    path, sheet = split_sheet(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        rows = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object).values.tolist()
    else:
        delim = "," if path.suffix.lower() == ".csv" else "\t"
        with open(path, encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.reader(fh, delimiter=delim))
    for i, r in enumerate(rows):
        if is_header([cell(x) for x in r]):
            break
    else:
        raise ValueError(f"Could not find the header row in {path.name}")
    header = [cell(x) for x in rows[i]]
    body = [(list(r) + [None] * len(header))[: len(header)] for r in rows[i + 1:]]
    df = pd.DataFrame(body, columns=header, dtype=object)
    df = df.map(lambda v: np.nan if (v is None or (isinstance(v, str) and v.strip() == "")) else v)
    return df.dropna(how="all"), i


def parse_dates(series, formats, label):
    out = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    excel_dates = 0
    for i, v in series.items():
        if pd.isna(v):
            continue
        if isinstance(v, (dt.datetime, dt.date, pd.Timestamp)):
            out[i] = pd.Timestamp(v)
            excel_dates += 1
            continue
        # ISO dates (2019-03-04 or 2019-03-04 00:00:00) are unambiguous, so always accept them
        for f in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"] + list(formats):
            try:
                out[i] = pd.to_datetime(str(v).strip(), format=f)
                break
            except ValueError:
                pass
    bad = series.notna() & out.isna()
    if excel_dates:
        note("WARN", f"{excel_dates} {label} dates were already Excel dates — Excel may have "
                     f"guessed day/month order. Spot-check a few against the lab sheet.")
    if bad.any():
        note("ERROR", f"{bad.sum()} {label} dates could not be parsed: {preview(series[bad].unique())}")
    return out


def to_int(series):
    if series is None:
        return pd.NA
    return pd.to_numeric(series, errors="coerce").astype("Int64")


# =============================================================================
# 16S
# =============================================================================
def load_asv(path):
    section(f"16S ASV table — {path.name}")
    df, hdr = read_with_header(path, lambda r: r[0].lstrip("#").strip().lower() in
                               {"otu id", "feature id", "otu_id", "featureid"})
    if hdr:
        note("INFO", f"skipped {hdr} line(s) above the header (e.g. '# Constructed from biom file')")
    cols = list(df.columns)
    dup_samples = pd.Index(cols[1:])[pd.Index(cols[1:]).duplicated()]
    if len(dup_samples):
        note("ERROR", f"duplicate sample columns: {preview(dup_samples)}")
    df = df.set_index(cols[0])
    df.index.name = "asv_id"
    if df.index.duplicated().any():
        note("ERROR", f"{df.index.duplicated().sum()} duplicate ASV IDs")
    num = df.apply(pd.to_numeric, errors="coerce")
    nonnum = (df.notna() & num.isna()).sum().sum()
    if nonnum:
        note("ERROR", f"{nonnum} non-numeric count cells")
    num = num.fillna(0)
    if (num < 0).any().any():
        note("ERROR", "negative counts found")
    if not np.allclose(num.values, np.round(num.values)):
        note("WARN", "counts are not whole numbers — is this already relative abundance?")
    num = num.round().astype(int)

    depth = num.sum()
    zero_asv = (num.sum(axis=1) == 0).sum()
    note("INFO", f"{num.shape[0]} ASVs x {num.shape[1]} samples; depth median {int(depth.median()):,} "
                 f"(min {int(depth.min()):,}, max {int(depth.max()):,})")
    if zero_asv:
        note("INFO", f"{zero_asv} ASVs are zero in every sample (will be dropped)")
        num = num[num.sum(axis=1) > 0]
    low = depth[depth < CONFIG["min_reads"]]
    if len(low):
        note("WARN", f"{len(low)} samples below {CONFIG['min_reads']:,} reads: "
                     f"{preview(f'{s} ({int(d)})' for s, d in low.items())}")
    singles = (num > 0).sum(axis=1).eq(1).sum()
    note("INFO", f"{singles} ASVs occur in only one sample")
    return num


def fix_confidence(v):
    """Excel turns 0.9297065288 into '9,297,065,288'. Put the decimal point back."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip()
    try:
        f = float(s)
        if 0 <= f <= 1:
            return f
        s = f"{int(round(f))}"
    except ValueError:
        pass
    digits = re.sub(r"\D", "", s)
    if not digits:
        return np.nan
    if set(digits) <= {"1", "0"} and digits.startswith("1"):
        return 1.0
    return float("0." + digits)


RANKS = {"d": "Domain", "k": "Domain", "p": "Phylum", "c": "Class", "o": "Order",
         "f": "Family", "g": "Genus", "s": "Species"}


def load_taxonomy(path, asv_ids):
    section(f"Taxonomy — {path.name}")
    df, _ = read_with_header(path, lambda r: r[0].lower().lstrip("#") in {"feature id", "featureid", "otu id"}
                             and any(c.lower() == "taxon" for c in r))
    df = df[~df.iloc[:, 0].astype(str).str.startswith("#q2")]
    df.columns = [norm_col(c) for c in df.columns]
    id_col = df.columns[0]
    df = df.rename(columns={id_col: "asv_id"})
    if df.asv_id.duplicated().any():
        note("ERROR", f"{df.asv_id.duplicated().sum()} duplicated ASV IDs in taxonomy")

    raw_conf = df["confidence"].astype(str)
    mangled = raw_conf.str.contains(",") | pd.to_numeric(raw_conf, errors="coerce").gt(1)
    df["confidence"] = df["confidence"].map(fix_confidence)
    if mangled.any():
        note("WARN", f"{mangled.sum()} confidence values were Excel-mangled (e.g. '{raw_conf[mangled].iloc[0]}') "
                     f"and repaired. Better: re-export taxonomy.tsv straight from QIIME2, never open it in Excel.")
    if df.confidence.between(0, 1).all():
        note("INFO", f"confidence range {df.confidence.min():.3f}–{df.confidence.max():.3f}")

    parsed = []
    for t in df["taxon"].fillna(""):
        rec = {r: "" for r in dict.fromkeys(RANKS.values())}
        for part in str(t).split(";"):
            part = part.strip()
            m = re.match(r"^([a-z])__(.*)$", part)
            if m and m.group(1) in RANKS:
                rec[RANKS[m.group(1)]] = m.group(2).strip()
        parsed.append(rec)
    tax = pd.concat([df[["asv_id", "taxon", "confidence"]].reset_index(drop=True),
                     pd.DataFrame(parsed)], axis=1)
    for r in ["Domain", "Phylum", "Class", "Order", "Family", "Genus", "Species"]:
        tax[r] = tax[r].mask(tax[r].isin(["", "uncultured", "Unassigned"]))
    tax["label"] = tax[["Genus", "Family", "Order", "Class", "Phylum", "Domain"]].bfill(axis=1).iloc[:, 0]
    tax["label"] = tax["label"].fillna("Unassigned")
    no_genus = tax.Genus.isna().mean()
    note("INFO", f"{len(tax)} ASVs; {no_genus:.0%} have no genus-level assignment")

    missing = set(asv_ids) - set(tax.asv_id)
    extra = set(tax.asv_id) - set(asv_ids)
    if missing:
        note("ERROR", f"{len(missing)} ASVs in the count table have NO taxonomy: {preview(missing, 3)}")
    if extra:
        note("INFO", f"{len(extra)} taxonomy rows have no counts (fine — usually filtered ASVs)")
    for g in ["Peptacetobacter", "Escherichia-Shigella", "Faecalibacterium", "Fusobacterium", "Blautia",
              "Turicibacter", "Streptococcus", "Clostridium_sensu_stricto_1"]:
        if g not in set(tax.Genus.dropna()):
            note("INFO", f"dysbiosis-index genus '{g}' not found (check SILVA spelling)")
    return tax.set_index("asv_id")


def load_metadata_16s(path, asv_counts):
    section(f"16S metadata — {path.name}")
    df, _ = read_with_header(path, lambda r: r[0].lower().lstrip("#") in
                             {"sample-id", "sampleid", "sample_id", "id", "sample-name"})
    df = df[~df.iloc[:, 0].astype(str).str.lower().str.startswith("#q2")]
    df.columns = [norm_col(c) for c in df.columns]
    df = df.rename(columns={df.columns[0]: "sample_id", "dog_number": "dog"})
    df["sample_id"] = df.sample_id.astype(str).str.strip()
    if df.sample_id.duplicated().any():
        note("ERROR", f"duplicate sample-id: {preview(df.sample_id[df.sample_id.duplicated()])}")
    df["dog"] = to_int(df["dog"])
    df["visit"] = to_int(df["visit"])
    df["collection_date"] = parse_dates(df["collection_date"], CONFIG["date_format_16s"], "16S")
    for c in ["stage", "type_ce", "pre_post_tx"]:
        if c in df:
            df[c] = df[c].astype(str).str.strip()
            note("INFO", f"{c} values: {df[c].value_counts().to_dict()}")
    st = df["sample_type"].astype(str).str.lower() if "sample_type" in df else pd.Series("faeces", index=df.index)
    df["sample_class"] = np.select(
        [st.str.contains("control"), st.str.contains("donor"), st.str.startswith(("faeces", "feces")),
         st.str.contains("biopsy|brush")],
        ["control", "donor", "faeces", "tissue"], default="other")
    bp = df["blocking_primer"].astype(str).str.lower() if "blocking_primer" in df else pd.Series("yes", index=df.index)
    df["link_to_metabolomics"] = (df.sample_class == CONFIG["link_sample_type"]) & (bp != "no") & df.dog.notna()
    if "sample_type" in df:
        note("INFO", "sample types: " + ", ".join(f"{k} {v}" for k, v in df.sample_type.value_counts().items()))
    nb = df.sample_id.str.endswith("-NB")
    if nb.any():
        note("INFO", f"{nb.sum()} '-NB' samples = same sample sequenced WITHOUT blocking primer (kept, not linked)")
    link = df[df.link_to_metabolomics]
    dup = link.duplicated(["dog", "visit"], keep=False)
    if dup.any():
        note("WARN", f"{dup.sum()} faecal samples share the same Dog+Visit — which one to link? "
                     f"{preview(link.loc[dup, 'sample_id'])}")
    note("INFO", f"{len(link)} faecal samples (blocking primer) will be linked to metabolomics. Tissue, brush, "
                 f"donor and control samples stay in samples_16s.csv for their own analyses.")

    in_table, in_meta = set(asv_counts.columns), set(df.sample_id)
    df["in_asv_table"] = df.sample_id.isin(in_table)
    df["read_depth"] = df.sample_id.map(asv_counts.sum()).astype("Int64")
    ctl = df[df.sample_class == "control"]
    if len(ctl):
        neg = ctl[ctl.sample_type.astype(str).str.contains("negative", case=False)]
        fae = df[df.sample_class == "faeces"]
        note("INFO", f"{len(ctl)} sequencing/extraction controls ({len(neg)} negative). Read depth median: "
                     f"negative controls {neg.read_depth.median()}, faeces {fae.read_depth.median()}")
    no_seq = in_meta - in_table
    no_meta = sorted(in_table - in_meta)
    if no_seq:
        note("WARN", f"{len(no_seq)} metadata samples have no sequencing data: {preview(sorted(no_seq))}")
    if no_meta:
        nb = [s for s in no_meta if s.endswith("-NB")]
        other = [s for s in no_meta if not s.endswith("-NB")]
        if nb:
            note("WARN", f"{len(nb)} '-NB' columns in ASV table with no metadata (no-blocking-primer "
                         f"replicates?) — ask before using: {preview(nb)}")
        if other:
            note("WARN", f"{len(other)} other ASV-table samples with no metadata (donors? controls? another "
                         f"study?) — ask before using: {preview(other)}")
    return df


# =============================================================================
# Metabolomics (lipid + polar share one loader)
# =============================================================================
STD_PAT = re.compile(r"\(IS\)|^\*")          # spiked internal standards: "(IS)" lipids, "*13C..." polar
PREFIX_PAT = re.compile(r"^(STD[\w-]*\*|\d+\*|\d+_)\s*(.+)$")


def lipid_class(name):
    m = re.match(r"^([A-Za-z]+\d?[A-Za-z]*)", name)
    return m.group(1) if m else "Other"


def load_metab(path, kind):
    section(f"{kind.title()} — {Path(str(path)).name}")
    df, _ = read_with_header(path, lambda r: any("weight" in c.lower() for c in r)
                             and any(c.lower() == "visit" for c in r))
    cols = list(df.columns)
    wi = next(i for i, c in enumerate(cols) if "weight" in c.lower())
    meta = df.iloc[:, : wi + 1].copy()
    feats = df.iloc[:, wi + 1:].copy()

    names = []
    for j, c in enumerate(meta.columns):
        n = "raw_id" if j == 0 else ("weight" if "weight" in c.lower() else norm_col(c))
        while n in names:
            n += "_2"
        names.append(n)
    meta.columns = names

    # QC / blank / pool rows
    is_qc = meta["raw_id"].astype(str).str.contains(r"qc|blank|pool|blk", case=False, na=False)
    if "group" in meta:
        is_qc |= ~meta["group"].astype(str).str.strip().str.lower().isin(["sample", "nan"])
    is_qc |= to_int(meta["dog"]).isna()
    if is_qc.any():
        note("INFO", f"{is_qc.sum()} QC/blank/pool rows set aside (not samples): "
                     f"{preview(meta.loc[is_qc, 'raw_id'])}")
    meta, feats = meta[~is_qc].reset_index(drop=True), feats[~is_qc].reset_index(drop=True)

    meta["dog"] = to_int(meta["dog"])
    meta["visit"] = to_int(meta["visit"])
    if "sample_number" not in meta:
        note("INFO", f"no sample_number column; columns before the weight are: {list(meta.columns)}")
    meta["sample_number"] = to_int(meta["sample_number"]) if "sample_number" in meta else pd.NA
    meta["weight"] = pd.to_numeric(meta["weight"], errors="coerce")
    meta["collection_date"] = parse_dates(meta["collection_date"], CONFIG["date_format_metab"], kind)
    meta["raw_id"] = meta["raw_id"].astype(str).str.strip()
    for c in ("stage", "type_ce", "name"):                       # 2.0 -> "2", " Active" -> "Active"
        if c in meta:
            meta[c] = meta[c].map(lambda v: np.nan if pd.isna(v) else
                                  (str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip()))
    meta["sample_key"] = [f"D{d}-V{v}" for d, v in zip(meta.dog, meta.visit)]
    if meta.sample_key.duplicated().any():
        note("ERROR", f"same Dog+Visit appears twice: {preview(meta.sample_key[meta.sample_key.duplicated()])}")
        meta["sample_key"] = meta.sample_key + np.where(meta.sample_key.duplicated(), "_dup", "")
    if (meta.weight <= 0).any() or meta.weight.isna().any():
        note("ERROR", f"{((meta.weight <= 0) | meta.weight.isna()).sum()} samples with missing/zero weight")
    note("INFO", f"{len(meta)} samples; weight range {meta.weight.min()}–{meta.weight.max()}; "
                 f"stage values {meta['stage'].astype(str).value_counts().to_dict()}")

    # ---- features: numeric conversion, positionally (duplicate names allowed)
    raw_names = [str(c).strip() for c in feats.columns]
    arr = feats.to_numpy(dtype=object)
    vals = np.full(arr.shape, np.nan)
    nonnum = []
    for j in range(arr.shape[1]):
        col = pd.to_numeric(pd.Series(arr[:, j]), errors="coerce")
        bad = pd.Series(arr[:, j]).notna() & col.isna()
        if bad.any():
            nonnum.append(f"{raw_names[j]} ({preview(pd.Series(arr[:, j])[bad].unique(), 3)})")
        vals[:, j] = col.to_numpy(dtype=float)
    if nonnum:
        note("WARN", f"non-numeric cells set to missing in {len(nonnum)} features: {preview(nonnum, 4)}")
    if np.nanmin(vals) < 0:
        note("WARN", "negative intensities found")

    # ---- duplicate feature names
    keep, final_names = [], []
    seen = {}
    for j, n in enumerate(raw_names):
        if n in seen:
            first = seen[n][0]
            same = np.allclose(vals[:, j], vals[:, first], equal_nan=True)
            if same:
                note("INFO", f"'{n}' appears twice with identical values — kept one")
                continue
            new = f"{n} [{len(seen[n]) + 1}]"
            note("WARN", f"'{n}' appears twice with DIFFERENT values — kept both as '{n}' and '{new}'. "
                         f"Ask which is right (different adduct/retention time?)")
            seen[n].append(j)
            keep.append(j)
            final_names.append(new)
        else:
            seen[n] = [j]
            keep.append(j)
            final_names.append(n)
    mat = pd.DataFrame(vals[:, keep], columns=final_names, index=meta.sample_key)
    mat.index.name = "sample_key"

    # ---- annotation
    ann = pd.DataFrame({"feature": final_names})
    ann["is_standard"] = ann.feature.str.contains(STD_PAT)
    if kind == "polar":
        m = ann.feature.str.extract(PREFIX_PAT)
        ann["panel"] = m[0].str.rstrip("*_").fillna("")
        ann["compound"] = m[1].fillna(ann.feature).str.strip()
        ann.loc[ann.feature.str.startswith("*"), "compound"] = ann.feature.str.lstrip("*").str.strip()
        std_mix = ann.feature.str.match(r"^STD", case=False)
        if std_mix.any():
            note("WARN", f"{std_mix.sum()} 'STD…*' columns kept as metabolites (assumed: identified against a "
                         f"standard mix). Confirm with whoever ran the LC-MS: {preview(ann.feature[std_mix], 3)}")
        dups = ann[~ann.is_standard].compound.value_counts()
        dups = dups[dups > 1]
        if len(dups):
            note("WARN", f"{len(dups)} compounds measured in more than one panel (pick one or average): "
                         f"{preview(f'{c} x{k}' for c, k in dups.items())}")
    else:
        ann["compound"] = ann.feature
        ann["lipid_class"] = ann.feature.map(lipid_class)
        note("INFO", "lipid classes: " + ", ".join(f"{k} {v}" for k, v in
                                                   ann[~ann.is_standard].lipid_class.value_counts().items()))
    ann["pct_missing"] = mat.isna().mean().values.round(3)
    ann["pct_zero"] = (mat == 0).mean().values.round(3)
    ann = ann.set_index("feature")

    std = mat.loc[:, ann.is_standard]
    mat = mat.loc[:, ~ann.is_standard]
    note("INFO", f"{mat.shape[1]} measured features, {std.shape[1]} internal standards/spikes set aside")
    if std.shape[1]:
        cv = (std.std() / std.mean()).sort_values(ascending=False)
        hi = cv[cv > 0.3]
        if len(hi):
            note("WARN", f"{len(hi)} standards vary >30% CV across samples (injection/extraction drift?): "
                         f"{preview(f'{k} ({v:.0%})' for k, v in hi.items())}")
    miss = mat.isna().mean()
    many = miss[miss > CONFIG["max_missing_feature"]]
    note("INFO", f"overall missing {mat.isna().mean().mean():.1%}; zeros {(mat == 0).mean().mean():.1%}")
    if len(many):
        note("WARN", f"{len(many)} features missing in >{CONFIG['max_missing_feature']:.0%} of samples: "
                     f"{preview(many.index)}")
    smiss = mat.isna().mean(axis=1)
    if (smiss > 0.3).any():
        note("WARN", f"samples with >30% missing: {preview(smiss[smiss > 0.3].index)}")
    return {"meta": meta.set_index("sample_key"), "matrix": mat, "standards": std, "features": ann,
            "file": Path(str(path)).name}


def load_samples_info(path):
    """Samples Info sheet: mg_wet, mg_dry and extraction weights per Dog+Visit."""
    section(f"Sample weights — {Path(str(path)).name}")
    df, _ = read_with_header(path, lambda r: any(c.lower() == "visit" for c in r) and
                             any("mg_wet" in c.lower() or "weight" in c.lower() for c in r))
    df.columns = [norm_col(c) for c in df.columns]
    df["dog"], df["visit"] = to_int(df["dog"]), to_int(df["visit"])
    df = df.dropna(subset=["dog", "visit"])
    for c in df.columns:
        if c.startswith("mg_") or "weight" in c:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["sample_key"] = [f"D{d}-V{v}" for d, v in zip(df.dog, df.visit)]
    if {"mg_wet", "mg_dry"} <= set(df.columns):
        df["dry_fraction"] = df.mg_dry / df.mg_wet
        bad = df[(df.dry_fraction <= 0) | (df.dry_fraction > 1)]
        if len(bad):
            note("WARN", f"mg_dry > mg_wet (or zero) for {preview(bad.sample_key)}: check the weighing sheet")
        note("INFO", f"{len(df)} samples; faecal dry-matter fraction {df.dry_fraction.min():.2f}–"
                     f"{df.dry_fraction.max():.2f} (median {df.dry_fraction.median():.2f})")
    return df.set_index("sample_key")


def explain_weights(x, y, info):
    """Return a sentence if y = x * dry_fraction (or x = y * dry_fraction), else None."""
    if info is None or "dry_fraction" not in info:
        return None
    k = x.index.intersection(info.index)
    f = info.loc[k, "dry_fraction"]
    if np.isclose(y[k], x[k] * f, rtol=1e-3).mean() > 0.95:
        return "primary = wet weight, other = dry-matter weight (wet x mg_dry/mg_wet)"
    if np.isclose(x[k], y[k] * f, rtol=1e-3).mean() > 0.95:
        return "primary = dry-matter weight (wet x mg_dry/mg_wet), other = wet weight"
    return None


def compare_versions(kind, versions, info=None):
    section(f"{kind.title()} — comparing file versions")
    base = versions[0]
    note("INFO", f"primary file = {base['file']} (first in CONFIG)")
    for other in versions[1:]:
        tag = f"{other['file']} vs primary"
        a, b = base["matrix"], other["matrix"]
        keys = a.index.intersection(b.index)
        feats = a.columns.intersection(b.columns)
        problems, notes_ = [], []
        if set(a.index) != set(b.index):
            problems.append(f"samples differ ({len(a.index.symmetric_difference(b.index))} not shared)")
        if set(a.columns) != set(b.columns):
            problems.append(f"features differ ({len(a.columns.symmetric_difference(b.columns))} not shared: "
                            f"{preview(a.columns.symmetric_difference(b.columns), 4)})")
        A, B = a.loc[keys, feats].to_numpy(), b.loc[keys, feats].to_numpy()
        neq = ~np.isclose(A, B, equal_nan=True, rtol=1e-6)
        if neq.any():
            with np.errstate(divide="ignore", invalid="ignore"):
                r = B[neq] / A[neq]
            problems.append(f"{neq.sum()} of {neq.size} feature values differ (median ratio {np.nanmedian(r):.3g})")
        else:
            notes_.append("all shared feature values identical")
        # weight
        if "weight" in base["meta"] and "weight" in other["meta"]:
            x, y = base["meta"].loc[keys, "weight"], other["meta"].loc[keys, "weight"]
            if not np.isclose(x, y, rtol=1e-3).all():
                why = explain_weights(x, y, info)
                (notes_ if why else problems).append(f"weights differ — {why}" if why else
                                                     f"weights differ in {(~np.isclose(x, y, rtol=1e-3)).sum()} "
                                                     f"samples and can't be explained by mg_wet/mg_dry")
        # categorical columns: different coding is fine if it maps one-to-one
        for col in ["stage", "type_ce", "name", "collection_date"]:
            if col in base["meta"] and col in other["meta"]:
                x = base["meta"].loc[keys, col].astype(str)
                y = other["meta"].loc[keys, col].astype(str)
                if (x == y).all():
                    continue
                pairs = pd.DataFrame({"x": x, "y": y}).drop_duplicates()
                one_to_one = pairs.x.is_unique and pairs.y.is_unique
                if one_to_one and col in ("stage", "type_ce"):
                    notes_.append(f"{col} coded differently but consistently: "
                                  + ", ".join(f"{q}={p}" for p, q in zip(pairs.x, pairs.y)))
                else:
                    d = x != y
                    ex = d[d].index[0]
                    problems.append(f"{col} differs in {d.sum()} samples (e.g. {ex}: {x[ex]} vs {y[ex]})")
        if not problems:
            note("INFO", f"{tag}: same data. " + "; ".join(notes_))
        else:
            note("WARN", f"{tag}: " + "; ".join(problems) + (f"  [ok: {'; '.join(notes_)}]" if notes_ else ""))
        if base["standards"].shape[1] == 0 and other["standards"].shape[1] > 0:
            base["standards"] = other["standards"]
            note("INFO", f"primary has no internal standards; using the {other['standards'].shape[1]} from "
                         f"{other['file']} for QC")


# =============================================================================
# Clinical, MultiQC, sample map
# =============================================================================
def load_clinical(path):
    section(f"Clinical — {path.name}")
    df, _ = read_with_header(path, lambda r: any(norm_col(c) in {"dog", "dog_number"} for c in r))
    df.columns = [norm_col(c) for c in df.columns]
    df = df.rename(columns={"dog_number": "dog"})
    df["dog"] = to_int(df["dog"])
    if df.dog.isna().any():
        note("ERROR", "clinical rows without a Dog number — add it so it can be linked")
    if df.dog.duplicated().any():
        note("ERROR", f"dog listed twice: {preview(df.dog[df.dog.duplicated()])}")
    for a, b in [("ccecai_1", "ccecai_2"), ("crp_1", "crp_2")]:
        if a in df and b in df:
            df[a], df[b] = pd.to_numeric(df[a], errors="coerce"), pd.to_numeric(df[b], errors="coerce")
            df[f"{a.split('_')[0]}_change"] = df[b] - df[a]
    if "ccecai_1" in df:
        note("INFO", "CCECAI change per dog: " + ", ".join(
            f"D{d}: {a:g}→{b:g}" for d, a, b in zip(df.dog, df.ccecai_1, df.ccecai_2)))
    note("INFO", f"{len(df)} dogs")
    return df


def load_multiqc(path):
    section(f"Sequencing QC — {path.name}")
    df, _ = read_with_header(path, lambda r: r[0].lower() == "sample")
    pat = re.compile(r"CE-D(\d+)-V(\d+)-([\w-]+?)_S\d+_L\d+_(R[12])", re.I)
    p = df.iloc[:, 0].astype(str).str.extract(pat)
    df["dog"], df["visit"], df["sample_id"], df["read"] = to_int(p[0]), to_int(p[1]), p[2], p[3]
    unparsed = df.dog.isna()
    if unparsed.any():
        note("WARN", f"{unparsed.sum()} sample names did not match CE-D#-V#-ID: {preview(df.iloc[:, 0][unparsed], 3)}")
    rename = {}
    for c in df.columns:
        lc = c.lower()
        if "total_sequences" in lc:
            rename[c] = "total_sequences"
        elif "percent_duplicates" in lc:
            rename[c] = "pct_dups"
        elif "percent_gc" in lc:
            rename[c] = "pct_gc"
    df = df.rename(columns=rename)
    num = [c for c in ["total_sequences", "pct_dups", "pct_gc"] if c in df]
    df[num] = df[num].apply(pd.to_numeric, errors="coerce")
    out = df.dropna(subset=["dog"]).groupby(["dog", "visit", "sample_id"], as_index=False)[num].mean()
    note("INFO", f"{len(df)} read files → {len(out)} samples (R1/R2 combined)")
    return out


def build_sample_map(s16, lip, pol, clin, mq):
    section("Linking datasets on Dog + Visit")
    parts = []
    m16 = s16[s16.link_to_metabolomics][["dog", "visit", "sample_id", "name", "collection_date", "stage", "type_ce",
               "in_asv_table", "read_depth"]].copy()
    m16.columns = ["dog", "visit", "id_16s", "name_16s", "date_16s", "stage_16s", "type_ce_16s",
                   "has_16s", "read_depth"]
    parts.append(m16)
    for kind, d in (("lipid", lip), ("polar", pol)):
        if d is None:
            continue
        m = d["meta"].reset_index()[["dog", "visit", "raw_id", "sample_number", "name", "collection_date",
                                     "stage", "type_ce", "weight"]].copy()
        m.columns = ["dog", "visit", f"id_{kind}", f"sample_number_{kind}", f"name_{kind}", f"date_{kind}",
                     f"stage_{kind}", f"type_ce_{kind}", f"weight_{kind}"]
        m[f"has_{kind}"] = True
        parts.append(m)
    sm = parts[0]
    for p in parts[1:]:
        sm = sm.merge(p, on=["dog", "visit"], how="outer")
    for k in ("has_16s", "has_lipid", "has_polar"):
        if k in sm:
            sm[k] = sm[k].astype("boolean").fillna(False).astype(bool)
    sm["sample_key"] = [f"D{d}-V{v}" for d, v in zip(sm.dog, sm.visit)]

    # names
    nm = [c for c in sm if c.startswith("name_")]
    def name_ok(r):
        vals = {str(r[c]).strip().lower() for c in nm if pd.notna(r[c])}
        return len(vals) <= 1
    bad = sm[~sm.apply(name_ok, axis=1)]
    if len(bad):
        note("WARN", f"dog name differs between datasets in {len(bad)} rows: "
                     f"{preview(f'{r.sample_key} ' + '/'.join(str(r[c]) for c in nm) for _, r in bad.iterrows())}")
    if clin is not None and "name" in clin:
        cn = dict(zip(clin.dog, clin.name.astype(str).str.strip()))
        other = sm.groupby("dog")[nm].first().bfill(axis=1).iloc[:, 0]
        mism = [f"D{d}: clinical '{cn[d]}' vs '{other[d]}'" for d in other.index
                if d in cn and str(other[d]).lower() != cn[d].lower()]
        if mism:
            note("WARN", f"clinical sheet spells names differently: {preview(mism)} (linking uses Dog #, so OK)")

    # dates
    dates = [c for c in sm if c.startswith("date_")]
    if len(dates) > 1:
        comparable = sm[dates].notna().sum(axis=1) >= 2
        span = sm[dates].max(axis=1) - sm[dates].min(axis=1)
        far = sm[span.dt.days > CONFIG["max_date_gap_days"]]
        if comparable.sum() == 0:
            note("WARN", "could NOT check collection dates across datasets — no Dog+Visit has dates in 2+ "
                         "datasets (see date parsing errors above)")
        elif len(far):
            note("WARN", f"{len(far)} Dog+Visit rows where collection dates disagree by >"
                         f"{CONFIG['max_date_gap_days']} days — is 'Visit' the same thing in both datasets? "
                         f"{preview(f'{r.sample_key} ({(r[dates].max() - r[dates].min()).days}d)' for _, r in far.iterrows())}")
        else:
            note("INFO", f"collection dates agree across datasets for all {comparable.sum()} "
                         f"comparable Dog+Visit rows ✓")
        if 0 < comparable.sum() < len(sm) // 2:
            note("WARN", f"dates could only be compared for {comparable.sum()} of {len(sm)} rows")

    # stage
    st = [c for c in sm if c.startswith("stage_")]
    def stage_ok(r):
        vals = {str(r[c]).strip().lower() for c in st if pd.notna(r[c]) and str(r[c]).strip() not in ("0", "nan")}
        return len(vals) <= 1
    bad = sm[~sm.apply(stage_ok, axis=1)]
    if len(bad):
        note("WARN", f"Stage disagrees in {len(bad)} rows: {preview(bad.sample_key)}")

    # CE type: letters (16S) vs numbers (metabolomics)
    if "type_ce_16s" in sm:
        for kind in ("lipid", "polar"):
            col = f"type_ce_{kind}"
            if col in sm:
                x = sm.dropna(subset=["type_ce_16s", col])
                tab = x.groupby(col)["type_ce_16s"].agg(lambda s: sorted(set(s)))
                txt = ", ".join(f"{k}→{'/'.join(v)}" for k, v in tab.items())
                conflict = [k for k, v in tab.items() if len(v) > 1]
                note("WARN" if conflict else "INFO",
                     f"Type_CE code in {kind} file vs 16S letters: {txt}"
                     + (f"  CONFLICT for code(s) {conflict}" if conflict else "  (confirm this mapping with your prof)"))

    # coverage
    flags = [c for c in ("has_16s", "has_lipid", "has_polar") if c in sm]
    combo = sm[flags].apply(lambda r: "+".join(c[4:] for c in flags if r[c]) or "none", axis=1)
    note("INFO", "Dog+Visit coverage: " + ", ".join(f"{k}: {v}" for k, v in combo.value_counts().items()))
    note("INFO", f"{(sm[flags].all(axis=1)).sum()} Dog+Visit samples have ALL of {', '.join(f[4:] for f in flags)} "
                 f"(these are your integration samples)")

    if clin is not None:
        no_clin = sorted(set(sm.dog.dropna()) - set(clin.dog.dropna()))
        if no_clin:
            note("WARN", f"dogs with samples but no clinical row: {[int(d) for d in no_clin]}")
        cols = [c for c in ["dog", "patient_id", "ccecai_1", "ccecai_2", "ccecai_change"] if c in clin]
        sm = sm.merge(clin[cols], on="dog", how="left")

    if mq is not None:
        sm = sm.merge(mq.rename(columns={"sample_id": "id_seqqc", "total_sequences": "qc_total_sequences"})
                      [["dog", "visit", "id_seqqc", "qc_total_sequences"]], on=["dog", "visit"], how="left")
        x = sm.dropna(subset=["id_16s", "id_seqqc"])
        mism = x[x.id_16s.astype(str) != x.id_seqqc.astype(str)]
        if len(mism):
            note("WARN", f"sample ID in MultiQC name ≠ 16S sample-id for {len(mism)} rows: "
                         f"{preview(f'{r.sample_key}: {r.id_16s} vs {r.id_seqqc}' for _, r in mism.iterrows())}")
        else:
            note("INFO", "MultiQC sample names match 16S sample-ids ✓")

    front = ["sample_key", "dog", "visit"] + flags
    return sm[front + [c for c in sm.columns if c not in front]].sort_values(["dog", "visit"])


# =============================================================================
# Report
# =============================================================================
def write_report(out):
    df = pd.DataFrame(ISSUES)
    counts = df.level.value_counts()
    lines = ["# Validation report", "",
             f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}", "",
             f"**{counts.get('ERROR', 0)} errors · {counts.get('WARN', 0)} warnings · {counts.get('INFO', 0)} info**",
             "", "- **ERROR** — fix before analysis", "- **WARN** — decide / ask your prof",
             "- **INFO** — for your notes", ""]
    if counts.get("ERROR", 0) or counts.get("WARN", 0):
        lines += ["## Needs attention", ""]
        for lvl in ("ERROR", "WARN"):
            for _, r in df[df.level == lvl].iterrows():
                lines.append(f"- **{lvl}** · *{r.section}* — {r.message}")
        lines.append("")
    lines += ["## Full log", ""]
    for sec, g in df.groupby("section", sort=False):
        lines.append(f"### {sec}")
        lines += [f"- `{r.level}` {r.message}" for _, r in g.iterrows()]
        lines.append("")
    (out / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    return counts


def main():
    # Windows consoles default to cp1252, which can't print → or ✓
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    raw, out = Path(CONFIG["raw_dir"]), Path(CONFIG["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    def p(key):
        name = CONFIG.get(key)
        if not name:
            return None
        f = raw / name
        if not split_sheet(f)[0].exists():
            section("Files")
            note("ERROR", f"{key}: {f} not found")
            return None
        return f

    need = {k: p(k) for k in ("asv_table", "taxonomy", "metadata_16s")}
    if any(v is None for v in need.values()):
        print("\nStopping: fix the file names in CONFIG (top of clean.py) to match data/raw/")
        write_report(out)
        return 1
    asv = load_asv(need["asv_table"])
    tax = load_taxonomy(need["taxonomy"], asv.index)
    s16 = load_metadata_16s(need["metadata_16s"], asv)

    info = load_samples_info(p("samples_info")) if p("samples_info") else None

    metab = {}
    for kind in ("lipid", "polar"):
        files = [raw / f for f in CONFIG[f"{kind}_files"] if split_sheet(raw / f)[0].exists()]
        missing = [f for f in CONFIG[f"{kind}_files"] if not split_sheet(raw / f)[0].exists()]
        if missing:
            section("Files")
            note("WARN", f"{kind} files not found: {missing}")
        versions = [load_metab(f, kind) for f in files]
        if len(versions) > 1:
            compare_versions(kind, versions, info)
        metab[kind] = versions[0] if versions else None

    clin = load_clinical(p("clinical")) if p("clinical") else None
    mq = load_multiqc(p("multiqc")) if p("multiqc") else None
    smap = build_sample_map(s16, metab["lipid"], metab["polar"], clin, mq)

    # ---- write
    asv.to_csv(out / "asv_counts.csv")
    tax.to_csv(out / "taxonomy.csv")
    s16.to_csv(out / "samples_16s.csv", index=False)
    for kind, d in metab.items():
        if d is None:
            continue
        d["matrix"].to_csv(out / f"{kind}_raw.csv")
        d["meta"].to_csv(out / f"{kind}_samples.csv")
        d["features"].to_csv(out / f"{kind}_features.csv")
        d["standards"].to_csv(out / f"{kind}_standards.csv")
    if clin is not None:
        clin.to_csv(out / "clinical_clean.csv", index=False)
    if mq is not None:
        mq.to_csv(out / "multiqc_clean.csv", index=False)
    if info is not None:
        info.to_csv(out / "sample_weights.csv")
    smap.to_csv(out / "sample_map.csv", index=False)

    counts = write_report(out)
    print(f"\nDone → {out}/   ERRORS {counts.get('ERROR', 0)} · WARN {counts.get('WARN', 0)} · "
          f"INFO {counts.get('INFO', 0)}\nRead {out}/validation_report.md")
    return 1 if counts.get("ERROR", 0) else 0


if __name__ == "__main__":
    sys.exit(main())
