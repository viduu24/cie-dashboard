"""
app.py — Canine CIE multi-omics dashboard (Streamlit)

Run from the cie/ folder, after clean.py:
    pip install -r requirements.txt
    streamlit run app.py

Reads only the cleaned tables in data/clean/. Everything runs locally.
"""
import hmac
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist, squareform

st.set_page_config(page_title="Canine CIE multi-omics", page_icon="🐕", layout="wide")


def password_ok():
    """Optional login. Only active when a 'password' secret is set (on Streamlit Cloud: App settings → Secrets).
    Running locally without a secrets file skips it."""
    try:
        pw = st.secrets.get("password")
    except Exception:
        pw = None
    if not pw or st.session_state.get("auth_ok"):
        return True
    st.title("🐕 Canine CIE multi-omics")
    st.caption("Unpublished data · access restricted")
    entered = st.text_input("Password", type="password")
    if entered:
        if hmac.compare_digest(entered.encode(), str(pw).encode()):
            st.session_state["auth_ok"] = True
            st.rerun()
        st.error("Incorrect password.")
    return False


if not password_ok():
    st.stop()

DATA = Path("data/clean")
STAGE_COLORS = {"Active": "#D55E00", "Remission": "#009E73"}
CE_COLORS = {"FRE": "#0072B2", "FMT": "#E69F00", "IRE": "#CC79A7", "Donor": "#999999"}
TYPE_COLORS = {"Faeces": "#8C564B", "Duodenum_Biopsy": "#1F77B4", "Ileum_Biopsy": "#17BECF",
               "Cytology_Brush": "#9467BD", "Faeces_Donor": "#BCBD22",
               "Positive_control": "#7F7F7F", "Negative_control": "#C7C7C7"}
PRIMARY_BA = ["cholic acid", "taurocholic acid", "allocholic acid"]
SECONDARY_BA = ["deoxycholic acid", "lithocholic acid", "ursodeoxycholic acid", "hyodeoxycholic acid",
                "taurodeoxycholic acid", "tauroursodeoxycholic acid", "3-oxocholic acid",
                "3b-hydroxy-5-cholenoic acid", "7a-hydroxy-3-oxo-5b-cholanoic acid"]
SCFA = ["butyric acid", "propionic acid", "valeric acid", "caproic acid", "capric acid", "caprylic acid"]
HIRANONIS = ["Peptacetobacter", "Peptoclostridium"]   # C. hiranonis: name depends on SILVA version
DI_GENERA = HIRANONIS + ["Escherichia-Shigella", "Faecalibacterium", "Fusobacterium", "Blautia",
             "Turicibacter", "Streptococcus", "Clostridium_sensu_stricto_1"]


# =============================================================================
# Loading
# =============================================================================
@st.cache_data(show_spinner="Loading cleaned data…")
def load():
    need = ["asv_counts.csv", "taxonomy.csv", "samples_16s.csv", "sample_map.csv"]
    missing = [f for f in need if not (DATA / f).exists()]
    if missing:
        return None, missing
    d = {"asv": pd.read_csv(DATA / "asv_counts.csv", index_col=0)}
    d["asv"].columns = d["asv"].columns.astype(str)
    d["tax"] = pd.read_csv(DATA / "taxonomy.csv", index_col=0)
    s16 = pd.read_csv(DATA / "samples_16s.csv", dtype={"sample_id": str})
    s16 = s16[s16.sample_id.isin(d["asv"].columns)].set_index("sample_id")
    s16["sample_key"] = [f"D{int(a)}-V{int(b)}" if pd.notna(a) and pd.notna(b) else "" for a, b in
                         zip(s16.dog, s16.visit)]
    d["s16"] = s16
    d["map"] = pd.read_csv(DATA / "sample_map.csv", dtype={"id_16s": str})
    # map metabolomics Type_CE codes (0/1/2) to the 16S letters, using linked samples
    code2ce = {}
    for k in ("lipid", "polar"):
        col = f"type_ce_{k}"
        if col in d["map"]:
            x = d["map"].dropna(subset=[col, "type_ce_16s"])
            for code, g in x.groupby(col):
                code2ce[str(code).replace(".0", "")] = g.type_ce_16s.mode().iat[0]
    for k in ("lipid", "polar"):
        if not (DATA / f"{k}_raw.csv").exists():
            continue
        d[f"{k}_raw"] = pd.read_csv(DATA / f"{k}_raw.csv", index_col=0)
        meta = pd.read_csv(DATA / f"{k}_samples.csv", index_col=0)
        meta["type_ce"] = meta["type_ce"].astype(str).str.replace(".0", "", regex=False).map(
            lambda c: code2ce.get(c, c))
        d[f"{k}_meta"] = meta
        d[f"{k}_feat"] = pd.read_csv(DATA / f"{k}_features.csv", index_col=0)
        p = DATA / f"{k}_standards.csv"
        d[f"{k}_std"] = pd.read_csv(p, index_col=0) if p.exists() else pd.DataFrame()
    d["code2ce"] = code2ce
    p = DATA / "sample_weights.csv"
    d["weights"] = pd.read_csv(p, index_col=0) if p.exists() else None
    if d["weights"] is not None and "type_ce" in d["weights"]:
        d["weights"]["type_ce"] = (d["weights"]["type_ce"].astype(str).str.replace(".0", "", regex=False)
                                   .map(lambda c: code2ce.get(c, c)))
    p = DATA / "validation_report.md"
    d["report"] = p.read_text(encoding="utf-8") if p.exists() else ""
    return d, []


D, MISSING = load()
if D is None:
    st.error(f"Missing files in `{DATA}/`: {', '.join(MISSING)}. Run `python clean.py` first.")
    st.stop()


# =============================================================================
# Helpers
# =============================================================================
@st.cache_data
def taxa_table(level):
    asv, tax = D["asv"], D["tax"].reindex(D["asv"].index)
    lab = tax[level]
    fallback = tax["label"].fillna("Unassigned") + " (unclass.)"
    lab = lab.where(lab.notna(), fallback)
    return asv.groupby(lab.values).sum()


@st.cache_data
def rarefy(sample_ids, depth, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for s in sample_ids:
        c = D["asv"][s].to_numpy(dtype=np.int64)
        out[s] = rng.multivariate_hypergeometric(c, depth) if c.sum() >= depth else np.full_like(c, -1)
    return pd.DataFrame(out, index=D["asv"].index)


def shannon(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def pcoa(dist):
    n = dist.shape[0]
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dist ** 2) @ j
    w, v = np.linalg.eigh(b)
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    coords = v[:, :2] * np.sqrt(np.clip(w[:2], 0, None))
    expl = w[:2] / w[w > 0].sum()
    return coords, expl


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(ranked, 0, 1)
    q[ok] = res
    return q


def clr(counts_df, pseudo=0.5):
    x = np.log(counts_df + pseudo)
    return x - x.mean(axis=0)


def sort_key(keys):
    def k(s):
        try:
            d, v = s.split("-V")
            return int(d[1:]), int(v)
        except Exception:
            return 10 ** 6, 0
    return sorted(keys, key=k)


@st.cache_data
def metab_matrix(kind, norm, max_missing, log):
    raw, meta, feat = D[f"{kind}_raw"], D[f"{kind}_meta"], D[f"{kind}_feat"]
    keep = feat.reindex(raw.columns)["pct_missing"].fillna(0) <= max_missing
    X = raw.loc[:, keep.values].astype(float)
    note = ""
    w = D["weights"]
    wcol = "lipidomics_weight" if kind == "lipid" else "polar_weight"
    if norm in ("Dry weight", "Wet weight") and w is not None and wcol in w:
        wet = w.reindex(X.index)[wcol]
        div = wet * w.reindex(X.index)["dry_fraction"] if norm == "Dry weight" else wet
        X = X.div(div, axis=0)
    elif norm in ("Dry weight", "Wet weight"):
        X = X.div(meta.reindex(X.index)["weight"], axis=0)
        note = "sample_weights.csv not found — used the weight column of the data file."
    elif norm == "Total signal":
        X = X.div(X.sum(axis=1), axis=0) * X.sum(axis=1).median()
    X = X.where(X > 0)
    X = X.fillna(X.min() / 2)                               # half-minimum imputation
    X = X.loc[:, X.notna().all()]                           # drop anything still empty
    if log:
        X = np.log2(X)
    return X, int((~keep).sum()), note


def stage_test(X, meta, paired):
    m = meta.reindex(X.index)
    a, r = m.stage == "Active", m.stage == "Remission"
    rows = []
    if paired:
        g = X.groupby([m.dog, m.stage]).mean()
        dogs = [d for d in m.dog.unique() if (d, "Active") in g.index and (d, "Remission") in g.index]
        if len(dogs) < 3:
            return None, len(dogs)
        A = g.loc[[(d, "Active") for d in dogs]].to_numpy()
        R = g.loc[[(d, "Remission") for d in dogs]].to_numpy()
        for j, f in enumerate(X.columns):
            diff = R[:, j] - A[:, j]
            p = stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
            rows.append((f, float(np.mean(diff)), p))
        n = len(dogs)
    else:
        for f in X.columns:
            xa, xr = X.loc[a, f], X.loc[r, f]
            p = stats.mannwhitneyu(xr, xa).pvalue if len(xa) > 1 and len(xr) > 1 else np.nan
            rows.append((f, float(xr.mean() - xa.mean()), p))
        n = int(a.sum()), int(r.sum())
    res = pd.DataFrame(rows, columns=["feature", "log2FC", "p"])
    res["q"] = bh(res.p)
    res["-log10 p"] = -np.log10(res.p.clip(lower=1e-300))
    return res.sort_values("p"), n


def find_compounds(feat, names):
    c = feat.compound.astype(str).str.strip().str.lower()
    return list(feat.index[c.isin(names)])


def stage_box(df, y, title, log_y=False):
    fig = px.box(df, x="stage", y=y, color="stage", points="all", color_discrete_map=STAGE_COLORS,
                 hover_data=[c for c in ("sample_key", "dog", "visit", "type_ce") if c in df],
                 category_orders={"stage": ["Active", "Remission"]}, title=title, log_y=log_y)
    fig.update_layout(showlegend=False, height=380, margin=dict(t=50, b=10))
    return fig


def stage_symbols(stages):
    return ["star" if s == "Remission" else "circle" for s in stages]


def dog_lines(df, y, title, log_y=False):
    """One unbroken line per dog, coloured by CE type; ★ marks Remission visits."""
    df = df.dropna(subset=[y, "dog", "visit"]).sort_values(["dog", "visit"])
    fig = go.Figure()
    shown = set()
    for dog, g in df.groupby("dog"):
        ce = str(g.type_ce.iat[0]) if "type_ce" in g else ""
        keys = g.sample_key if "sample_key" in g else g.index.astype(str)
        fig.add_trace(go.Scatter(
            x=g.visit, y=g[y], mode="lines+markers", name=ce, legendgroup=ce, showlegend=ce not in shown,
            line=dict(color=CE_COLORS.get(ce, "#888"), width=1.5),
            marker=dict(symbol=stage_symbols(g.stage), size=10, color=CE_COLORS.get(ce, "#888")),
            customdata=np.c_[keys, g.stage], hovertemplate=f"D{int(dog)} · %{{customdata[0]}}<br>"
                                                          f"%{{customdata[1]}}<br>{y}: %{{y:.3g}}<extra></extra>"))
        shown.add(ce)
    fig.update_layout(title=title, height=380, margin=dict(t=50, b=10), legend_title_text="",
                      xaxis=dict(title="visit", dtick=1), yaxis=dict(title=y, type="log" if log_y else "linear"))
    fig.add_annotation(text="● Active  ★ Remission", xref="paper", yref="paper", x=1, y=1.08,
                       showarrow=False, font=dict(size=11, color="#666"))
    return fig


def faecal_ids(min_reads=0, excl=()):
    s = D["s16"]
    ok = (s.sample_class == "faeces") & ~s.index.str.endswith("-NB") & (s.read_depth >= min_reads)
    return list(s.index[ok & ~s.sample_key.isin(excl)])


@st.cache_data
def faecal_shannon(depth=10000):
    """Shannon on ASVs, every faecal sample rarefied to the same depth."""
    ids = tuple(i for i in faecal_ids() if D["s16"].read_depth[i] >= depth)
    return rarefy(ids, depth).apply(shannon)


@st.cache_data
def ba_ratio():
    """log2(secondary / primary bile acids) per sample_key, dry-weight normalised."""
    if "polar_raw" not in D:
        return None
    X, _, _ = metab_matrix("polar", "Dry weight", 0.5, True)
    feat = D["polar_feat"].loc[D["polar_feat"].index.intersection(X.columns)]
    pba, sba = find_compounds(feat, PRIMARY_BA), find_compounds(feat, SECONDARY_BA)
    if not (pba and sba):
        return None
    lin = 2 ** X
    return np.log2(lin[sba].sum(axis=1) / lin[pba].sum(axis=1))


@st.cache_data
def donor_links():
    """Donor samples are labelled 'Faeces_Donor <recipient name> V<visit>'."""
    s = D["s16"]
    names = (s.dropna(subset=["dog"]).assign(n=lambda x: x["name"].astype(str).str.strip().str.lower())
             .groupby("n").dog.first())
    rows = []
    for sid, r in s[s.sample_class == "donor"].iterrows():
        m = re.search(r"donor\s+(\S+)\s+v(\d+)", str(r["tissue"]), re.I)
        rec = m.group(1).lower() if m else None
        rows.append(dict(donor_sample=sid, donor_dog=str(r["name"]),
                         recipient=m.group(1).title() if m else None,
                         recipient_dog=int(names[rec]) if rec in names.index else None,
                         fmt_visit=int(m.group(2)) if m else None))
    return pd.DataFrame(rows, columns=["donor_sample", "donor_dog", "recipient", "recipient_dog", "fmt_visit"])


@st.cache_data
def asv_sharing():
    """Number of ASVs shared by every pair of faecal samples, labelled same dog vs different dogs."""
    ids = faecal_ids()
    P = (D["asv"][ids] > 0).astype(np.int32)
    S = (P.T @ P).to_numpy()
    dogs = D["s16"].dog.reindex(ids).to_numpy()
    i, j = np.triu_indices(len(ids), 1)
    return pd.DataFrame({"shared ASVs": S[i, j],
                         "pair": np.where(dogs[i] == dogs[j], "Same dog, different visits", "Different dogs")})


def fmt_age(months):
    if pd.isna(months):
        return "?"
    y, m = divmod(int(months), 12)
    return f"{y}y {m}m" if y else f"{m}m"


# =============================================================================
# Sidebar
# =============================================================================
st.sidebar.title("🐕 Canine CIE")
st.sidebar.caption("Microbiome + metabolome in dogs with chronic inflammatory enteropathy")
all_ce = sorted({*D["s16"].type_ce.dropna().astype(str)} - {"nan"})
ce_sel = st.sidebar.multiselect("CE type", all_ce, default=[c for c in all_ce if c != "Donor"],
                                help="FRE = food-responsive, FMT = faecal transplant, IRE = immunosuppressant-responsive")
if not ce_sel:
    st.sidebar.warning("No CE type selected, so showing all of them.")
    ce_sel = all_ce
excl_keys = st.sidebar.multiselect(
    "Exclude Dog+Visit", sort_key(D["map"].sample_key.dropna().unique()),
    help="e.g. D12-V2: 16S and metabolomics dates are 50 days apart")
min_reads = st.sidebar.number_input("Min 16S reads per sample", 0, 100000, 5000, step=1000)
st.sidebar.divider()
st.sidebar.caption("Stats here are exploratory: dogs are sampled repeatedly, so samples aren't independent. "
                   "Use the paired (per-dog) options where offered.")

tabs = st.tabs(["Overview", "Microbiome", "Metabolome", "Integration", "Data & QC"])

# =============================================================================
# 1. Overview
# =============================================================================
with tabs[0]:
    st.header("Study overview")
    ov = st.tabs(["Study", "Dog profile"])
    with ov[0]:
        st.caption(f"Showing CE types: **{', '.join(ce_sel) or 'none'}**"
                   + (f" · excluding {', '.join(excl_keys)}" if excl_keys else "")
                   + "  (change these in the sidebar)")
        smap = D["map"].copy()
        if "type_ce_16s" in smap:
            smap = smap[smap.type_ce_16s.isin(ce_sel)]
        smap = smap[~smap.sample_key.isin(excl_keys)]
        s16 = D["s16"]
        s16 = s16[s16.type_ce.isin(ce_sel) | s16.type_ce.isna()]          # keep lab controls (no CE type)
        s16 = s16[~s16.sample_key.isin(excl_keys)]
        fae = s16[s16.sample_class == "faeces"]
        if fae.empty:
            st.info("No samples for the selected CE types. Pick at least one in the sidebar.")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Dogs", int(fae.dog.nunique()))
        c2.metric("Faecal 16S samples", len(fae))
        c3.metric("Samples with 16S + lipids + polar",
                  int((smap.has_16s & smap.has_lipid & smap.has_polar).sum()) if "has_lipid" in smap else 0)
        c4.metric("Lipids", D["lipid_raw"].shape[1] if "lipid_raw" in D else 0)
        c5.metric("Polar metabolites", D["polar_raw"].shape[1] if "polar_raw" in D else 0)

        st.subheader("Sampling timeline")
        st.caption("Each row is a dog, each point a visit. Colour = disease stage; shape = which data exist.")
        tl = fae.dropna(subset=["dog", "visit"]).copy()
        tl["dog"] = tl.dog.astype(int)
        tl["visit"] = tl.visit.astype(int)
        tl["sample_key"] = "D" + tl.dog.astype(str) + "-V" + tl.visit.astype(str)
        have = smap.set_index("sample_key")
        tl["metabolomics"] = tl.sample_key.map(lambda k: bool(have.has_lipid.get(k, False))
                                               if "has_lipid" in have else False)
        tl["data"] = np.where(tl.metabolomics, "16S + metabolomics", "16S only")
        tl["stage"] = tl.stage.fillna("Unknown")
        tl["dog_label"] = "D" + tl.dog.astype(str) + " · " + tl.type_ce.fillna("?").astype(str)
        order = tl.sort_values(["type_ce", "dog"]).dog_label.unique().tolist()
        fig = px.scatter(tl, x="visit", y="dog_label", color="stage", symbol="data",
                         color_discrete_map={**STAGE_COLORS, "Unknown": "#999"},
                         symbol_map={"16S + metabolomics": "diamond", "16S only": "circle-open"},
                         hover_data=["sample_key", "collection_date", "pre_post_tx"],
                         category_orders={"dog_label": order})
        fig.update_traces(marker_size=12)
        fig.update_layout(height=max(380, 22 * len(order)), yaxis_title="", xaxis=dict(dtick=1),
                          legend_title_text="", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")

        a, b = st.columns(2)
        with a:
            st.subheader("16S samples by type")
            st.caption("Lab controls have no CE type, so they're always included.")
            tc = s16.sample_type.value_counts().rename_axis("sample_type").reset_index(name="n")
            fig = px.bar(tc, x="n", y="sample_type", orientation="h", color="sample_type",
                         color_discrete_map=TYPE_COLORS)
            fig.update_layout(showlegend=False, height=320, yaxis_title="", margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
        with b:
            st.subheader("Stool dry matter by stage")
            st.caption("Dry/wet weight of the faecal sample: lower = more watery stool.")
            w = D["weights"]
            if w is not None and "dry_fraction" in w:
                w = w.copy()
                w["stage"] = w.stage.astype(str).replace({"0": "Active", "1": "Remission", "0.0": "Active",
                                                           "1.0": "Remission"})
                w = w[~w.index.isin(excl_keys)]
                if "type_ce" in w:
                    w = w[w.type_ce.isin(ce_sel)]
                st.plotly_chart(stage_box(w.reset_index(), "dry_fraction", ""), width="stretch")
            else:
                st.info("sample_weights.csv not found.")

    with ov[1]:
        s16a = D["s16"]
        dinfo = (s16a.dropna(subset=["dog"]).assign(dog=lambda x: x.dog.astype(int))
                 .groupby("dog").agg(name=("name", "first"), breed=("breed", "first"), sex=("sex", "first"),
                                     neuter=("neutering_status", "first"), age=("age_months", "first"),
                                     ce=("type_ce", "first")))
        if dinfo.ce.isin(ce_sel).any():
            dinfo = dinfo[dinfo.ce.isin(ce_sel)]
        else:
            st.info("No dogs in the selected CE types, so all dogs are listed. Pick a CE type in the sidebar.")
        labels = {d: f"D{d} · {r['name']} · {r.ce}" for d, r in dinfo.iterrows()}
        st.caption(f"{len(labels)} dogs in the selected CE types ({', '.join(ce_sel)}).")
        pick = st.selectbox("Choose a dog", list(labels.values()), key="profile_dog")
        dog = {v: k for k, v in labels.items()}[pick]
        r = dinfo.loc[dog]
        fids = [i for i in faecal_ids() if s16a.dog[i] == dog]
        fm = s16a.loc[fids].sort_values("visit")
        dl = donor_links()
        fmt = dl[dl.recipient_dog == dog]

        c = st.columns(5)
        c[0].metric("Treatment group", r.ce)
        c[1].metric("Breed", str(r.breed))
        c[2].metric("Sex", f"{r.sex}, {str(r.neuter).lower()}")
        c[3].metric("Age", fmt_age(r.age))
        c[4].metric("Faecal samples", len(fm))
        stages = " → ".join(f"V{int(v)} {'🟢' if s == 'Remission' else '🟠'}" for v, s in zip(fm.visit, fm.stage))
        st.markdown(f"**Course:** {stages}  &nbsp; (🟠 Active · 🟢 Remission)")
        if len(fmt):
            st.markdown("**FMT received:** " + "; ".join(
                f"at visit {int(x.fmt_visit)} from donor **{x.donor_dog}**" for _, x in fmt.iterrows()))

        if len(fm) == 0:
            st.info("No faecal 16S samples for this dog.")
        else:
            # visit table
            smap_i = D["map"].set_index("sample_key")
            other = (s16a[(s16a.dog == dog) & (s16a.sample_class == "tissue") & ~s16a.index.str.endswith("-NB")]
                     .groupby("visit").sample_type.agg(lambda x: ", ".join(sorted(set(x).difference({"Faeces"})))))
            vt = pd.DataFrame({
                "Visit": fm.visit.astype(int).values,
                "Date": fm.collection_date.astype(str).str[:10].values,
                "Stage": fm.stage.values,
                "Treatment timing": fm.pre_post_tx.fillna("").str.replace("_", " ").values,
                "16S reads": fm.read_depth.astype("Int64").values,
                "Metabolomics": ["✓" if bool(smap_i.has_lipid.get(k, False)) else "" for k in fm.sample_key]
                if "has_lipid" in smap_i else "",
                "Also sampled": [other.get(v, "") for v in fm.visit],
            })
            st.dataframe(vt, hide_index=True, width="stretch")

            vlab = "V" + fm.visit.astype(int).astype(str)
            gt = taxa_table("Genus")[fids]
            rel = (gt / gt.sum()).set_axis(vlab.values, axis=1)
            a, b = st.columns(2)
            with a:
                top = rel.mean(axis=1).nlargest(10).index
                comp = rel.loc[top].T
                comp["Other"] = 1 - comp.sum(axis=1)
                long = comp.reset_index(names="visit").melt(id_vars="visit", var_name="genus", value_name="rel")
                fig = px.bar(long, x="visit", y="rel", color="genus", title="Top genera at each visit",
                             category_orders={"visit": list(vlab), "genus": list(top) + ["Other"]},
                             color_discrete_sequence=px.colors.qualitative.Alphabet)
                fig.update_layout(height=400, yaxis_tickformat=".0%", yaxis_title="", xaxis_title="",
                                  margin=dict(t=50, b=10), legend_title_text="")
                st.plotly_chart(fig, width="stretch")
            with b:
                sh = faecal_shannon().reindex(fids)
                d_ = pd.DataFrame({"visit": vlab.values, "Shannon": sh.values, "stage": fm.stage.values})
                fig = px.line(d_, x="visit", y="Shannon", markers=True, title="Diversity (Shannon)")
                fig.add_trace(go.Scatter(x=d_.visit, y=d_.Shannon, mode="markers", showlegend=False,
                                         marker=dict(size=14, color=[STAGE_COLORS.get(s, "#999") for s in d_.stage])))
                med = faecal_shannon().median()
                fig.add_hline(med, line_dash="dot", line_color="#999", annotation_text="all-dog median")
                fig.update_layout(height=400, xaxis_title="", margin=dict(t=50, b=10))
                st.plotly_chart(fig, width="stretch")
                st.caption("Faecal samples rarefied to 10,000 reads. Marker colour = stage.")

            a, b = st.columns(2)
            with a:
                keyg = [g for g in HIRANONIS + ["Escherichia-Shigella", "Faecalibacterium", "Fusobacterium"]
                        if g in rel.index]
                kd = (rel.loc[keyg].T * 100).reset_index(names="visit").melt(
                    id_vars="visit", var_name="genus", value_name="pct")
                fig = px.line(kd, x="visit", y="pct", color="genus", markers=True, title="Key genera (% of reads)")
                fig.update_layout(height=380, xaxis_title="", yaxis_title="%", margin=dict(t=50, b=10),
                                  legend_title_text="")
                st.plotly_chart(fig, width="stretch")
            with b:
                ratio = ba_ratio()
                keys = fm.sample_key.tolist()
                if ratio is not None and ratio.index.intersection(keys).size:
                    rr = pd.DataFrame({"visit": vlab.values, "ratio": ratio.reindex(keys).values,
                                       "stage": fm.stage.values}).dropna()
                    fig = px.line(rr, x="visit", y="ratio", markers=True,
                                  title="Secondary : primary bile acids (log2)")
                    fig.add_trace(go.Scatter(x=rr.visit, y=rr.ratio, mode="markers", showlegend=False,
                                             marker=dict(size=14, color=[STAGE_COLORS.get(s, "#999") for s in rr.stage])))
                    fig.add_hline(float(ratio.median()), line_dash="dot", line_color="#999",
                                  annotation_text="all-sample median")
                    fig.update_layout(height=380, xaxis_title="", margin=dict(t=50, b=10))
                    st.plotly_chart(fig, width="stretch")
                    st.caption("Higher = more bile acids converted by gut bacteria.")
                else:
                    st.info("No polar metabolomics for this dog's visits.")

# =============================================================================
# 2. Microbiome
# =============================================================================
with tabs[1]:
    st.header("Microbiome (16S)")
    s16 = D["s16"]
    types = list(s16.sample_type.dropna().unique())
    c1, c2, c3 = st.columns([2, 1, 1])
    type_sel = c1.multiselect("Sample type", types, default=["Faeces"] if "Faeces" in types else types[:1])
    level = c2.selectbox("Taxonomic level", ["Genus", "Family", "Phylum"])
    include_nb = c3.checkbox("Include '-NB' (no blocking primer)", False)
    sel = s16[s16.sample_type.isin(type_sel) & (s16.read_depth >= min_reads)]
    if not include_nb:
        sel = sel[~sel.index.str.endswith("-NB")]
    sel = sel[sel.type_ce.isin(ce_sel) | sel.type_ce.isna()]
    sel = sel[~sel.sample_key.isin(excl_keys)]
    st.caption(f"{len(sel)} samples selected")

    if len(sel) < 3:
        st.warning("Select at least 3 samples.")
    else:
        tt = taxa_table(level)[sel.index]
        rel = tt / tt.sum()
        sub = st.tabs(["Composition", "Diversity", "Ordination (beta)", "Key taxa", "Active vs Remission",
                       "FMT engraftment"])

        with sub[0]:
            n_top = st.slider("Top taxa shown", 5, 25, 12)
            top = rel.mean(axis=1).nlargest(n_top).index
            comp = rel.loc[top].T
            comp["Other"] = 1 - comp.sum(axis=1)
            meta = sel[["dog", "visit", "stage", "type_ce", "sample_type", "sample_key"]].copy()
            meta["label"] = [f"{k} · {i}" if k else i for k, i in zip(meta.sample_key, meta.index)]
            group = st.radio("Show", ["Each sample", "Mean by stage", "Mean by CE type"], horizontal=True)
            long = comp.join(meta).melt(id_vars=list(meta.columns), var_name="taxon", value_name="rel")
            if group == "Each sample":
                order = meta.sort_values(["type_ce", "dog", "visit"]).label.tolist()
                fig = px.bar(long, x="label", y="rel", color="taxon", hover_data=["stage", "sample_type"],
                             category_orders={"label": order, "taxon": list(top) + ["Other"]},
                             color_discrete_sequence=px.colors.qualitative.Alphabet)
                fig.update_xaxes(tickangle=-90, title="")
            else:
                key = "stage" if "stage" in group else "type_ce"
                agg = long.groupby([key, "taxon"], as_index=False).rel.mean()
                fig = px.bar(agg, x=key, y="rel", color="taxon",
                             category_orders={"taxon": list(top) + ["Other"]},
                             color_discrete_sequence=px.colors.qualitative.Alphabet)
            fig.update_layout(height=520, yaxis_title="Relative abundance", yaxis_tickformat=".0%",
                              legend_title_text=level, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")

        with sub[1]:
            depth = int(sel.read_depth.min())
            st.caption(f"Computed on ASVs after rarefying every sample to the shallowest selected depth "
                       f"({depth:,} reads), so samples are comparable.")
            rar = rarefy(tuple(sel.index), depth)
            div = pd.DataFrame({"Shannon": rar.apply(shannon), "Observed ASVs": (rar > 0).sum()})
            div = div.join(sel[["dog", "visit", "stage", "type_ce", "sample_key", "sample_type"]])
            metric = st.radio("Metric", ["Shannon", "Observed ASVs"], horizontal=True)
            a, b = st.columns(2)
            dd = div.dropna(subset=["stage"])
            a.plotly_chart(stage_box(dd, metric, f"{metric} by stage"), width="stretch")
            b.plotly_chart(dog_lines(dd.dropna(subset=["dog", "visit"]), metric, f"{metric} over visits"),
                           width="stretch")
            if len(type_sel) > 1:
                fig = px.box(div, x="sample_type", y=metric, points="all", color="sample_type",
                             color_discrete_map=TYPE_COLORS, title=f"{metric} by sample type")
                fig.update_layout(showlegend=False, height=360)
                st.plotly_chart(fig, width="stretch")

        with sub[2]:
            c1, c2 = st.columns(2)
            colour = c1.selectbox("Colour by", ["stage", "type_ce", "sample_type", "dog"])
            st.caption("PCoA on Bray–Curtis distances between samples (relative abundance at the chosen level). "
                       "Points closer together have more similar communities.")
            dist = squareform(pdist(rel.T.to_numpy(), metric="braycurtis"))
            coords, expl = pcoa(dist)
            pc = pd.DataFrame(coords, index=rel.columns, columns=["PC1", "PC2"]).join(sel)
            pc["dog"] = "D" + pc.dog.astype("Int64").astype(str)
            fig = px.scatter(pc, x="PC1", y="PC2", color=colour, symbol="sample_type" if len(type_sel) > 1 else None,
                             color_discrete_map={**STAGE_COLORS, **CE_COLORS, **TYPE_COLORS},
                             hover_data=["sample_key", "stage", "type_ce"])
            if c2.checkbox("Connect each dog's visits", value=False):
                for dog, g in pc.dropna(subset=["visit"]).sort_values("visit").groupby("dog"):
                    fig.add_trace(go.Scatter(x=g.PC1, y=g.PC2, mode="lines", line=dict(color="#bbb", width=1),
                                             showlegend=False, hoverinfo="skip"))
            fig.update_traces(marker_size=10, selector=dict(mode="markers"))
            fig.update_layout(height=560, xaxis_title=f"PC1 ({expl[0]:.0%})", yaxis_title=f"PC2 ({expl[1]:.0%})")
            st.plotly_chart(fig, width="stretch")

        with sub[3]:
            avail = [g for g in DI_GENERA if g in rel.index]
            st.caption("Genera from the canine faecal dysbiosis index are listed first. "
                       "*Peptoclostridium* / *Peptacetobacter* (= *C. hiranonis*) converts primary to secondary bile acids.")
            options = avail + [t for t in rel.mean(axis=1).sort_values(ascending=False).index if t not in avail]
            taxon = st.selectbox("Taxon", options)
            kt = sel[["dog", "visit", "stage", "type_ce", "sample_key"]].copy()
            kt["rel"] = rel.loc[taxon].reindex(kt.index) * 100
            kt["rel_plot"] = kt.rel + 0.01
            logy = st.checkbox("Log scale", True)
            a, b = st.columns(2)
            a.plotly_chart(stage_box(kt.dropna(subset=["stage"]), "rel_plot", f"{taxon} (% reads)", logy),
                           width="stretch")
            b.plotly_chart(dog_lines(kt.dropna(subset=["dog", "visit", "stage"]), "rel_plot",
                                     f"{taxon} over visits", logy), width="stretch")
            if level != "Genus":
                st.info("Dysbiosis-index genera appear only at Genus level.")

        with sub[4]:
            st.caption(f"Which {level.lower()} change between active disease and remission? Abundances are "
                       f"CLR-transformed (the standard fix for compositional data), then compared.")
            c1, c2 = st.columns(2)
            paired_m = c1.toggle("Paired by dog (recommended)", True, key="mb_paired",
                                 help="Averages each dog's Active and Remission samples and compares within dog "
                                      "(Wilcoxon signed-rank).")
            min_prev = c2.slider("Only taxa present in at least this fraction of samples", 0.05, 0.5, 0.1, 0.05,
                                 key="mb_prev")
            keep = (tt > 0).mean(axis=1) >= min_prev
            mm = sel[["dog", "stage"]].dropna()
            mm = mm[mm.stage.isin(["Active", "Remission"])]
            C = clr(tt).loc[keep, mm.index].T
            res, n = stage_test(C, mm, paired_m)
            if res is None:
                st.warning(f"Only {n} dogs have both Active and Remission samples in this selection — need 3.")
            else:
                relm = rel.loc[keep, mm.index]
                res["% Active"] = res.feature.map(relm.loc[:, mm.stage.eq("Active").values].mean(axis=1) * 100)
                res["% Remission"] = res.feature.map(relm.loc[:, mm.stage.eq("Remission").values].mean(axis=1) * 100)
                res = res.rename(columns={"log2FC": "CLR change"})
                st.caption(f"{'Dogs with both stages: ' + str(n) if paired_m else f'Active n={n[0]}, Remission n={n[1]}'}"
                           f" · {int(keep.sum())} {level.lower()} tested · CLR change > 0 = higher in Remission · "
                           f"q = Benjamini–Hochberg FDR.")
                qcut = st.select_slider("FDR threshold", [0.01, 0.05, 0.1, 0.2], 0.1, key="mb_q")
                res["result"] = np.where(res.q < qcut, np.where(res["CLR change"] > 0, "Up in Remission",
                                                                "Up in Active"), "n.s.")
                fig = px.scatter(res, x="CLR change", y="-log10 p", color="result", hover_name="feature",
                                 size=res[["% Active", "% Remission"]].max(axis=1).clip(lower=0.05), size_max=28,
                                 hover_data={"q": ":.3f", "% Active": ":.2f", "% Remission": ":.2f"},
                                 color_discrete_map={"Up in Remission": STAGE_COLORS["Remission"],
                                                     "Up in Active": STAGE_COLORS["Active"], "n.s.": "#c8c8c8"})
                for _, rw in res.head(8).iterrows():                     # label the 8 strongest
                    fig.add_annotation(x=rw["CLR change"], y=rw["-log10 p"], text=rw.feature, showarrow=False,
                                       yshift=12, font=dict(size=10))
                fig.add_vline(0, line_color="#999", line_dash="dot")
                fig.update_layout(height=520, legend_title_text="")
                st.plotly_chart(fig, width="stretch")
                st.caption("Bubble size = mean abundance (bigger = more common).")
                st.dataframe(res.head(30)[["feature", "CLR change", "% Active", "% Remission", "p", "q", "result"]],
                             hide_index=True, width="stretch",
                             column_config={"p": st.column_config.NumberColumn(format="%.2e"),
                                            "q": st.column_config.NumberColumn(format="%.3f"),
                                            "CLR change": st.column_config.NumberColumn(format="%.2f"),
                                            "% Active": st.column_config.NumberColumn(format="%.2f"),
                                            "% Remission": st.column_config.NumberColumn(format="%.2f")})

        with sub[5]:
            dl = donor_links()
            if dl.empty:
                st.info("No FMT donor samples in the 16S metadata.")
            else:
                st.caption("Did the transplanted microbiome 'take'? Each line is one dog: how similar its faecal "
                           "microbiome is to the donor stool it received, at each visit. If the transplant "
                           "engrafts, similarity should jump after the FMT visit and stay up.")
                show_pool = st.checkbox("Also show FMT-group dogs without a matched donor sample", False)
                st.caption("Compared at genus level. (ASV level isn't used: in this table ASV IDs are not "
                           "consistent between samples, see Data & QC.)")
                fids_all = faecal_ids(min_reads, tuple(excl_keys))
                dids = [d for d in dl.donor_sample if d in D["asv"].columns]
                rr = taxa_table("Genus")[fids_all + dids]
                rr = rr / rr.sum()
                S = pd.DataFrame(1 - squareform(pdist(rr.T.to_numpy(), "braycurtis")),
                                 index=rr.columns, columns=rr.columns)
                fmeta = D["s16"].loc[fids_all]
                rows, summ = [], []
                for _, d in dl.dropna(subset=["recipient_dog"]).iterrows():
                    g = fmeta[fmeta.dog == d.recipient_dog].sort_values("visit")
                    lab = f"{d.recipient} ← {d.donor_dog} (FMT V{int(d.fmt_visit)})"
                    for sid, x in g.iterrows():
                        rows.append(dict(dog=lab, visit=int(x.visit), stage=x.stage, similarity=S.loc[sid, d.donor_sample],
                                         group=x.type_ce))
                    before = [S.loc[s, d.donor_sample] for s, x in g.iterrows() if x.visit < d.fmt_visit]
                    after = [S.loc[s, d.donor_sample] for s, x in g.iterrows() if x.visit > d.fmt_visit]
                    summ.append({"Recipient": f"{d.recipient} (D{int(d.recipient_dog)})",
                                 "Group": g.type_ce.iat[0] if len(g) else "",
                                 "Donor": d.donor_dog, "FMT at visit": int(d.fmt_visit),
                                 "Similarity before": np.mean(before) if before else np.nan,
                                 "Similarity after": np.mean(after) if after else np.nan})
                known = set(dl.recipient_dog.dropna().astype(int))
                if show_pool and dids:
                    for dog_, g in fmeta[(fmeta.type_ce == "FMT") & ~fmeta.dog.isin(known)].groupby("dog"):
                        for sid, x in g.sort_values("visit").iterrows():
                            rows.append(dict(dog=f"{x['name']} ← donor pool", visit=int(x.visit), stage=x.stage,
                                             similarity=S.loc[sid, dids].mean(), group="FMT"))
                ed = pd.DataFrame(rows)
                ref = fmeta[(fmeta.type_ce != "FMT") & ~fmeta.dog.isin(known)]
                ref_sim = S.loc[ref.index, dids].mean(axis=1) if len(ref) and dids else pd.Series(dtype=float)
                if ed.empty:
                    st.info("No faecal samples from FMT recipients pass the current filters.")
                else:
                    ed = ed.sort_values(["dog", "visit"])
                    fig = px.line(ed, x="visit", y="similarity", color="dog", markers=True,
                                  hover_data={"group": True, "stage": True, "similarity": ":.2f"},
                                  color_discrete_sequence=px.colors.qualitative.Bold)
                    for tr in fig.data:                                   # ★ on Remission visits
                        tr.marker.symbol = stage_symbols(ed[ed.dog == tr.name].stage)
                        tr.marker.size = 11
                    for _, d in dl.dropna(subset=["recipient_dog"]).iterrows():   # ▼ = FMT given
                        lab = f"{d.recipient} ← {d.donor_dog} (FMT V{int(d.fmt_visit)})"
                        tr = next((t for t in fig.data if t.name == lab), None)
                        if tr is not None:
                            fig.add_trace(go.Scatter(x=[d.fmt_visit], y=[0.97], mode="markers", showlegend=False,
                                                     marker=dict(symbol="triangle-down", size=13,
                                                                 color=tr.line.color),
                                                     hovertemplate=f"FMT to {d.recipient} at visit "
                                                                   f"{int(d.fmt_visit)}<extra></extra>"))
                    if len(ref_sim):
                        q1, q3 = ref_sim.quantile([.25, .75])
                        fig.add_hrect(y0=q1, y1=q3, fillcolor="#bbb", opacity=0.25, line_width=0,
                                      annotation_text="dogs that never had FMT (middle 50%)",
                                      annotation_position="bottom right", annotation_font_color="#777")
                    fig.update_layout(height=520, xaxis=dict(dtick=1, title="Visit"),
                                      yaxis=dict(title="Similarity to donor (1 − Bray–Curtis)", range=[0, 1]),
                                      legend_title_text="")
                    st.plotly_chart(fig, width="stretch")
                    st.caption("The grey band is the background: how similar dogs that never received FMT are to "
                               "the donor stool by chance. Lines well above it = donor microbes present. "
                               "● = Active, ★ = Remission, ▼ at the top = visit when that dog received the FMT. "
                               "'Donor pool' lines compare against the average of all donor samples, "
                               "because no specific donor sample is recorded for those dogs.")
                    if summ:
                        sm = pd.DataFrame(summ)
                        sm["Change"] = sm["Similarity after"] - sm["Similarity before"]
                        st.dataframe(sm, hide_index=True, width="stretch",
                                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                    for c in ["Similarity before", "Similarity after", "Change"]})

# =============================================================================
# 3. Metabolome
# =============================================================================
with tabs[2]:
    st.header("Metabolome")
    kinds = [k for k in ("polar", "lipid") if f"{k}_raw" in D]
    if not kinds:
        st.info("No metabolomics tables found.")
    else:
        c1, c2, c3 = st.columns(3)
        kind = c1.radio("Dataset", kinds, horizontal=True,
                        format_func=lambda k: {"polar": "Polar metabolites", "lipid": "Lipids"}[k])
        norm = c2.selectbox("Normalise by", ["Dry weight", "Wet weight", "Total signal", "None"],
                            help="Dry weight = extraction weight × mg_dry/mg_wet. Recommended: stool water "
                                 "content differs a lot between dogs.")
        max_missing = c3.slider("Drop features missing in more than (fraction of samples)", 0.0, 1.0, 0.5, 0.05)
        X, dropped, wnote = metab_matrix(kind, norm, max_missing, True)
        meta = D[f"{kind}_meta"].copy()
        meta = meta[meta.type_ce.isin(ce_sel) & ~meta.index.isin(excl_keys)]
        X = X.loc[X.index.intersection(meta.index)]
        feat = D[f"{kind}_feat"]
        st.caption(f"{X.shape[0]} samples × {X.shape[1]} features ({dropped} dropped for missingness). "
                   f"Values: log2, half-minimum imputation. {wnote}")
        sub = st.tabs(["PCA", "Active vs Remission", "Feature explorer"] +
                      (["Bile acids & SCFAs"] if kind == "polar" else ["Lipid classes"]))

        with sub[0]:
            colour = st.selectbox("Colour by", ["stage", "type_ce", "dog"], key="pca_col")
            Z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
            u, s, vt = np.linalg.svd(Z.to_numpy(), full_matrices=False)
            expl = s ** 2 / (s ** 2).sum()
            pc = pd.DataFrame(u[:, :2] * s[:2], index=X.index, columns=["PC1", "PC2"]).join(meta)
            pc["dog"] = "D" + pc.dog.astype(int).astype(str)
            fig = px.scatter(pc.reset_index(), x="PC1", y="PC2", color=colour, hover_data=["sample_key", "visit"],
                             color_discrete_map={**STAGE_COLORS, **CE_COLORS})
            fig.update_traces(marker_size=11)
            fig.update_layout(height=520, xaxis_title=f"PC1 ({expl[0]:.0%})", yaxis_title=f"PC2 ({expl[1]:.0%})")
            st.plotly_chart(fig, width="stretch")
            load_ = pd.Series(vt[0], index=X.columns).sort_values()
            st.caption("Features driving PC1: " + ", ".join(load_.index[:5]) + " (−) · " +
                       ", ".join(load_.index[-5:]) + " (+)")

        with sub[1]:
            paired = st.toggle("Paired by dog (recommended)", True,
                               help="Averages each dog's Active and Remission samples, then compares within dog "
                                    "(Wilcoxon signed-rank). Unpaired treats every sample as independent "
                                    "(Mann–Whitney), which overstates evidence.")
            res, n = stage_test(X, meta, paired)
            if res is None:
                st.warning(f"Only {n} dogs have both Active and Remission samples — need at least 3.")
            else:
                st.caption(f"{'Dogs with both stages: ' + str(n) if paired else f'Active n={n[0]}, Remission n={n[1]}'}"
                           f". log2FC > 0 = higher in Remission. q = Benjamini–Hochberg FDR.")
                qcut = st.select_slider("FDR threshold", [0.01, 0.05, 0.1, 0.2], 0.1)
                res["result"] = np.where(res.q < qcut, np.where(res.log2FC > 0, "Up in Remission",
                                                                "Up in Active"), "n.s.")
                fig = px.scatter(res, x="log2FC", y="-log10 p", color="result", hover_name="feature",
                                 hover_data={"q": ":.3f", "p": ":.2e"},
                                 color_discrete_map={"Up in Remission": STAGE_COLORS["Remission"],
                                                     "Up in Active": STAGE_COLORS["Active"], "n.s.": "#c8c8c8"})
                fig.add_vline(0, line_color="#999", line_dash="dot")
                fig.update_layout(height=500, legend_title_text="")
                st.plotly_chart(fig, width="stretch")
                st.dataframe(res.head(30)[["feature", "log2FC", "p", "q", "result"]], hide_index=True,
                             width="stretch",
                             column_config={"p": st.column_config.NumberColumn(format="%.2e"),
                                            "q": st.column_config.NumberColumn(format="%.3f"),
                                            "log2FC": st.column_config.NumberColumn(format="%.2f")})

        with sub[2]:
            f = st.selectbox("Feature", list(X.columns), key=f"fx_{kind}")
            fe = meta.join(X[[f]].rename(columns={f: "value"}), how="inner").reset_index()
            a, b = st.columns(2)
            a.plotly_chart(stage_box(fe, "value", f"{f} (log2)"), width="stretch")
            b.plotly_chart(dog_lines(fe, "value", "Over visits"), width="stretch")

        with sub[3]:
            if kind == "polar":
                pba = find_compounds(feat.loc[feat.index.intersection(X.columns)], PRIMARY_BA)
                sba = find_compounds(feat.loc[feat.index.intersection(X.columns)], SECONDARY_BA)
                sc = find_compounds(feat.loc[feat.index.intersection(X.columns)], SCFA)
                st.caption("Primary bile acids are made by the host; gut bacteria (notably *Peptacetobacter "
                           "hiranonis*) convert them to secondary bile acids. A low secondary:primary ratio "
                           "is a hallmark of bile-acid dysmetabolism.")
                if pba and sba:
                    lin = 2 ** X
                    ratio = np.log2(lin[sba].sum(axis=1) / lin[pba].sum(axis=1))
                    rd = meta.join(ratio.rename("log2 secondary:primary"), how="inner").reset_index()
                    a, b = st.columns(2)
                    a.plotly_chart(stage_box(rd, "log2 secondary:primary", "Secondary : primary bile acids"),
                                   width="stretch")
                    b.plotly_chart(dog_lines(rd, "log2 secondary:primary", "Over visits"),
                                   width="stretch")
                    st.caption(f"Primary: {', '.join(pba)} · Secondary: {', '.join(sba)}")
                groups = [("Bile acids", pba + sba), ("Short-chain fatty acids", sc)]
                for name, cols in groups:
                    if not cols:
                        continue
                    hm = X[cols].join(meta[["stage", "dog", "visit"]]).sort_values(["stage", "dog", "visit"])
                    z = (hm[cols] - hm[cols].mean()) / hm[cols].std(ddof=0)
                    fig = px.imshow(z.T, aspect="auto", color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5,
                                    labels=dict(color="z-score"), title=f"{name} (z-scored log2)")
                    fig.update_xaxes(ticktext=[f"{i} · {s[0]}" for i, s in zip(hm.index, hm.stage)],
                                     tickvals=list(range(len(hm))), tickangle=-90)
                    fig.update_layout(height=120 + 28 * len(cols))
                    st.plotly_chart(fig, width="stretch")
            else:
                cls = feat.reindex(X.columns)["lipid_class"]
                lin = 2 ** X
                tot = lin.T.groupby(cls.values).sum().T
                share = tot.div(tot.sum(axis=1), axis=0)
                long = share.join(meta[["stage"]]).melt(id_vars="stage", var_name="class", value_name="share")
                agg = long.groupby(["stage", "class"], as_index=False).share.mean()
                fig = px.bar(agg, x="stage", y="share", color="class", title="Lipid class composition",
                             color_discrete_sequence=px.colors.qualitative.Alphabet)
                fig.update_layout(height=480, yaxis_tickformat=".0%")
                st.plotly_chart(fig, width="stretch")
                c = st.selectbox("Class", sorted(tot.columns))
                cd = meta.join(np.log2(tot[[c]]).rename(columns={c: "value"}), how="inner").reset_index()
                a, b = st.columns(2)
                a.plotly_chart(stage_box(cd, "value", f"Total {c} (log2)"), width="stretch")
                b.plotly_chart(dog_lines(cd, "value", "Over visits"), width="stretch")

# =============================================================================
# 4. Integration
# =============================================================================
with tabs[3]:
    st.header("Microbes ↔ metabolites")
    kinds = [k for k in ("polar", "lipid") if f"{k}_raw" in D]
    smap = D["map"]
    if not kinds or "has_lipid" not in smap:
        st.info("Needs metabolomics linked to 16S.")
    else:
        link = smap[smap.has_16s & smap.id_16s.notna()].copy()
        link = link[~link.sample_key.isin(excl_keys)]
        c1, c2, c3 = st.columns(3)
        kind = c1.radio("Metabolites", kinds, horizontal=True, key="int_kind",
                        format_func=lambda k: {"polar": "Polar", "lipid": "Lipids"}[k])
        n_gen = c2.slider("Top genera (by mean abundance)", 5, 40, 20)
        met_set = c3.selectbox("Metabolite set", ["Bile acids + SCFAs", "Most variable 30", "Top 30 by stage test"]
                               if kind == "polar" else ["Most variable 30", "Top 30 by stage test"])
        X, _, _ = metab_matrix(kind, "Dry weight", 0.5, True)
        meta = D[f"{kind}_meta"]
        link = link[link.sample_key.isin(X.index) & link.id_16s.isin(D["asv"].columns)]
        link = link[link.sample_key.map(meta.type_ce).isin(ce_sel)]
        link = link[link.id_16s.map(D["s16"].read_depth) >= min_reads]
        if len(link) < 8:
            st.warning(f"Only {len(link)} linked samples — too few.")
        else:
            gt = taxa_table("Genus")[link.id_16s]
            rel = gt / gt.sum()
            prev = (rel > 0).mean(axis=1)
            gsel = rel[prev >= 0.2].mean(axis=1).nlargest(n_gen).index
            for g in HIRANONIS:
                if g in rel.index and g not in gsel and prev.get(g, 0) >= 0.1:
                    gsel = gsel.append(pd.Index([g]))
            G = clr(gt).loc[gsel].T
            G.index = link.sample_key.values
            Xl = X.loc[link.sample_key]
            feat = D[f"{kind}_feat"]
            if met_set == "Bile acids + SCFAs":
                cols = find_compounds(feat.loc[feat.index.intersection(Xl.columns)], PRIMARY_BA + SECONDARY_BA + SCFA)
            elif met_set == "Most variable 30":
                cols = list(Xl.var().nlargest(30).index)
            else:
                res, _ = stage_test(X, meta, True)
                cols = list(res.feature.head(30)) if res is not None else list(Xl.var().nlargest(30).index)
            if not cols:
                cols = list(Xl.var().nlargest(30).index)
            M = Xl[cols]
            rho, p = stats.spearmanr(G.to_numpy(), M.to_numpy())
            k = G.shape[1]
            R = pd.DataFrame(rho[:k, k:], index=G.columns, columns=M.columns)
            P = pd.DataFrame(p[:k, k:], index=G.columns, columns=M.columns)
            Q = pd.DataFrame(bh(P.to_numpy().ravel()).reshape(P.shape), index=P.index, columns=P.columns)
            if R.shape[0] > 2 and R.shape[1] > 2:
                R = R.iloc[leaves_list(linkage(R.fillna(0), "average")),
                           leaves_list(linkage(R.T.fillna(0), "average"))]
                Q = Q.loc[R.index, R.columns]
            st.caption(f"Spearman correlation across {len(link)} faecal samples with both 16S and "
                       f"{'polar' if kind == 'polar' else 'lipid'} data (genera: CLR; metabolites: log2, dry-weight "
                       f"normalised). • marks FDR < 0.1. Repeated samples per dog inflate significance — "
                       f"treat as hypothesis-generating.")
            text = np.where(Q.to_numpy() < 0.1, "•", "")
            fig = go.Figure(go.Heatmap(z=R.to_numpy(), x=list(R.columns), y=list(R.index), text=text,
                                       texttemplate="%{text}", colorscale="RdBu_r", zmin=-1, zmax=1,
                                       colorbar=dict(title="ρ"),
                                       hovertemplate="%{y} × %{x}<br>ρ=%{z:.2f}<extra></extra>"))
            fig.update_layout(height=max(450, 22 * len(R)), xaxis_tickangle=-60, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")

            st.subheader("Look at one pair")
            top_pairs = (R.stack().rename("rho").reset_index().assign(q=Q.stack().values)
                         .sort_values("rho", key=np.abs, ascending=False))
            top_pairs.columns = ["genus", "metabolite", "rho", "q"]
            a, b = st.columns(2)
            gdef = next((h for h in HIRANONIS if h in G.columns), top_pairs.genus.iat[0])
            g_pick = a.selectbox("Genus", list(G.columns), index=list(G.columns).index(gdef))
            m_pick = b.selectbox("Metabolite", list(M.columns),
                                 index=list(M.columns).index(top_pairs[top_pairs.genus == g_pick].metabolite.iat[0]))
            pr = pd.DataFrame({"genus (CLR)": G[g_pick], "metabolite (log2)": M[m_pick]})
            pr = pr.join(meta[["stage", "dog", "visit", "type_ce"]]).reset_index(names="sample_key")
            r_, p_ = stats.spearmanr(pr["genus (CLR)"], pr["metabolite (log2)"])
            fig = px.scatter(pr, x="genus (CLR)", y="metabolite (log2)", color="stage",
                             color_discrete_map=STAGE_COLORS, hover_data=["sample_key", "type_ce"],
                             title=f"{g_pick} vs {m_pick}: ρ = {r_:.2f} (p = {p_:.1e})")
            fig.update_traces(marker_size=11)
            fig.update_layout(height=450)
            st.plotly_chart(fig, width="stretch")
            with st.expander("Strongest pairs (table)"):
                st.dataframe(top_pairs.head(40), hide_index=True, width="stretch",
                             column_config={"rho": st.column_config.NumberColumn(format="%.2f"),
                                            "q": st.column_config.NumberColumn(format="%.3f")})

# =============================================================================
# 5. Data & QC
# =============================================================================
with tabs[4]:
    st.header("Data quality")
    s16 = D["s16"].copy()
    st.subheader("16S read depth")
    fig = px.strip(s16.reset_index(), x="sample_type", y="read_depth", color="sample_type", log_y=True,
                   color_discrete_map=TYPE_COLORS, hover_data=["sample_id", "sample_key"])
    fig.add_hline(min_reads, line_dash="dot", line_color="#d62728", annotation_text=f"min reads = {min_reads:,}")
    fig.update_layout(showlegend=False, height=420, xaxis_title="", yaxis_title="reads")
    st.plotly_chart(fig, width="stretch")
    st.caption("Negative controls (blanks) should sit far below real samples. Low-biomass samples "
               "(biopsies, brushes) close to the negative controls may be dominated by contamination.")
    ctl = s16[s16.sample_class == "control"]
    if len(ctl):
        with st.expander(f"{len(ctl)} sequencing/extraction controls: top genera"):
            gt = taxa_table("Genus")[ctl.index]
            r = gt / gt.sum()
            top = r.mean(axis=1).nlargest(10).index
            st.dataframe((r.loc[top].T * 100).round(1).join(ctl[["tissue", "read_depth"]]),
                         width="stretch")

    st.subheader("Are ASV IDs consistent between samples?")
    sh = asv_sharing()
    st.caption("The same dog sampled at different visits should share many exact sequences (ASVs), far more "
               "than two unrelated dogs do. If both groups look the same, ASV IDs were probably assigned "
               "separately per batch (e.g. different denoising runs or trim lengths), so only taxonomy-level "
               "comparisons (genus, family…) are valid across samples.")
    fig = px.box(sh, x="pair", y="shared ASVs", points="all", color="pair",
                 color_discrete_sequence=["#0072B2", "#999999"])
    fig.update_layout(showlegend=False, height=340, xaxis_title="", margin=dict(t=10))
    a, b = st.columns([2, 1])
    a.plotly_chart(fig, width="stretch")
    same0 = (sh[sh.pair == "Same dog, different visits"]["shared ASVs"] == 0).mean()
    diff0 = (sh[sh.pair == "Different dogs"]["shared ASVs"] == 0).mean()
    b.metric("Same-dog pairs sharing 0 ASVs", f"{same0:.0%}")
    b.metric("Different-dog pairs sharing 0 ASVs", f"{diff0:.0%}")
    if same0 > 0.3:
        st.warning("Samples from the same dog share no more ASVs than unrelated dogs. ASV-level comparisons "
                   "between samples are not reliable in this table; the dashboard uses genus level for "
                   "between-sample comparisons. Worth asking how the ASV table was generated.")

    kinds = [k for k in ("polar", "lipid") if f"{k}_raw" in D]
    for k in kinds:
        std = D[f"{k}_std"]
        if std is not None and not std.empty:
            st.subheader(f"{'Polar' if k == 'polar' else 'Lipid'} internal standards")
            st.caption("Spiked at the same amount in every sample, so they should be flat. "
                       "Drift or outliers point to extraction/injection problems.")
            sd = std.reindex(sort_key(std.index)).reset_index(names="sample_key").melt(
                id_vars="sample_key", var_name="standard", value_name="signal")
            fig = px.line(sd, x="sample_key", y="signal", color="standard", markers=True, log_y=True)
            fig.update_layout(height=380, xaxis_tickangle=-90, xaxis_title="")
            st.plotly_chart(fig, width="stretch")
    if kinds:
        st.subheader("Missing values per feature")
        mf = pd.concat([D[f"{k}_feat"].assign(dataset=k) for k in kinds])
        mf = mf[~mf.is_standard.astype(bool)]
        fig = px.histogram(mf, x="pct_missing", color="dataset", nbins=20, barmode="overlay")
        fig.update_layout(height=320, xaxis_tickformat=".0%", xaxis_title="fraction of samples missing")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Sample map")
    st.dataframe(D["map"], width="stretch", hide_index=True)
    with st.expander("Validation report (from clean.py)"):
        st.markdown(D["report"] or "_validation_report.md not found_")
