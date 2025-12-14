
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Survival libs (required for the genome-wide scan)
try:
    from lifelines import KaplanMeierFitter, CoxPHFitter
    from lifelines.statistics import logrank_test
    LIFELINES_OK = True
except Exception:
    LIFELINES_OK = False

st.set_page_config(page_title="Gene Expression Matrix Analyzer", layout="wide")

st.title("Gene Expression Matrix Analyzer")
st.caption("Upload a CSV in the specified format (clinical rows on top, gene rows below).")

# ----------------------------- Parsing helpers -----------------------------
def detect_sep(file_bytes: bytes) -> str:
    sample = file_bytes[:8000].decode("utf-8", errors="ignore")
    if sample.count("\t") > sample.count(","):
        return "\t"
    if sample.count(",") > 0:
        return ","
    return r"\s+"

@st.cache_data(show_spinner=False)
def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    file_bytes = uploaded_file.getvalue()
    sep = detect_sep(file_bytes)
    return pd.read_csv(io.BytesIO(file_bytes), sep=sep, header=0, low_memory=False)

def parse_matrix(df_raw: pd.DataFrame):
    """
    Expected columns:
      - Column 1: ID_REF
      - Column 2: Gene
      - Column 3..: Patient IDs (expression values for genes, metadata values for clinical rows)

    Expected rows:
      - A row with ID_REF == 'Survival_time' (values per patient)
      - A row with ID_REF == 'Survival_event' (0/1 per patient)
      - Next 2 rows: binary/categorical filters (any names)
      - Sixth row onwards: gene probes (ID_REF = probe id), with Gene name and expression values
    """
    if df_raw.shape[1] < 4:
        raise ValueError("File must have at least 4 columns: ID_REF, Gene, and >=2 patient columns.")

    col_id = df_raw.columns[0]
    col_gene = df_raw.columns[1]
    patient_cols = list(df_raw.columns[2:])

    id_ref = df_raw[col_id].astype(str).str.strip()

    def find_row(label: str):
        hits = df_raw.index[id_ref.str.lower() == label.lower()].tolist()
        return hits[0] if hits else None

    r_time = find_row("Survival_time")
    r_event = find_row("Survival_event")
    if r_time is None or r_event is None:
        raise ValueError("Could not find required rows 'Survival_time' and 'Survival_event' in the ID_REF column.")

    anchor = max(r_time, r_event)
    filter_rows = [r for r in [anchor + 1, anchor + 2] if r < len(df_raw)]
    gene_start = anchor + 3
    if gene_start >= len(df_raw):
        raise ValueError("No gene rows detected after clinical/filter rows.")

    # Clinical table (patients x variables)
    clinical_rows = [r_time, r_event] + filter_rows
    clinical_df = df_raw.loc[clinical_rows, [col_id] + patient_cols].copy().set_index(col_id)
    clinical_df.index = clinical_df.index.astype(str)

    # Coerce survival vars numeric
    if "Survival_time" in clinical_df.index:
        clinical_df.loc["Survival_time"] = pd.to_numeric(clinical_df.loc["Survival_time"], errors="coerce")
    if "Survival_event" in clinical_df.index:
        clinical_df.loc["Survival_event"] = pd.to_numeric(clinical_df.loc["Survival_event"], errors="coerce")

    clinical_patients = clinical_df.T
    clinical_patients.index.name = "Patient"

    # Expression matrix (genes x patients) + annotation
    genes_df = df_raw.iloc[gene_start:, :].copy().dropna(how="all")
    genes_df[col_id] = genes_df[col_id].astype(str).str.strip()
    genes_df[col_gene] = genes_df[col_gene].astype(str).replace({"nan": ""}).str.strip()

    expr = genes_df[patient_cols].apply(pd.to_numeric, errors="coerce")
    expr.index = genes_df[col_id].values

    annot = genes_df[[col_id, col_gene]].rename(columns={col_id: "ID_REF", col_gene: "Gene"}).set_index("ID_REF")

    return {
        "patient_cols": patient_cols,
        "clinical_patients": clinical_patients,
        "expr": expr,
        "annot": annot
    }

# ----------------------------- UI -----------------------------
uploaded = st.file_uploader("Upload your .csv file", type=["csv"])
if not uploaded:
    st.info("Upload a CSV to begin.")
    st.stop()

with st.spinner("Reading file..."):
    df_raw = read_uploaded_csv(uploaded)

st.subheader("Raw file preview")
st.write(f"Rows: {df_raw.shape[0]:,} | Columns: {df_raw.shape[1]:,}")
st.dataframe(df_raw.head(12), use_container_width=True)

try:
    parsed = parse_matrix(df_raw)
except Exception as e:
    st.error(f"Parsing failed: {e}")
    st.stop()

clinical = parsed["clinical_patients"]
expr = parsed["expr"]
annot = parsed["annot"]


# ----------------------------- Patient filtering (binary filters) -----------------------------
st.subheader("Patient filtering (binary filters)")
st.write("Optionally filter patients using the binary/categorical filter rows that appear before genes in your file.")

# Candidate filter variables: anything in clinical table excluding survival vars
filter_vars = [c for c in clinical.columns if c not in ["Survival_time", "Survival_event"]]

selected_patients = list(expr.columns)

if len(filter_vars) == 0:
    st.info("No filter rows detected (beyond Survival_time and Survival_event).")
else:
    with st.expander("Filter patients", expanded=True):
        st.caption("For each filter, choose which values to *keep*. Patients missing filter values are removed.")
        keep_mask = pd.Series(True, index=expr.columns)

        for var in filter_vars:
            vals = clinical[var].reindex(expr.columns)
            levels = sorted(vals.dropna().astype(str).unique().tolist())
            if len(levels) == 0:
                continue

            chosen = st.multiselect(
                f"Keep patients where **{var}** is one of:",
                options=levels,
                default=levels,
                key=f"flt_{var}"
            )

            if len(chosen) == 0:
                keep_mask[:] = False
                continue

            keep_mask &= vals.astype(str).isin(chosen)

        selected_patients = keep_mask[keep_mask].index.tolist()
        st.write(f"Patients kept: **{len(selected_patients):,} / {expr.shape[1]:,}**")

        if len(selected_patients) == 0:
            st.error("No patients left after filtering. Relax filter selections.")
            st.stop()

# Apply patient filtering globally (affects all downstream QC/plots/analyses)
expr = expr[selected_patients]
clinical = clinical.reindex(selected_patients)

st.subheader("Parsed content")
c1, c2, c3 = st.columns(3)
c1.metric("Patients", clinical.shape[0])
c2.metric("Clinical variables", clinical.shape[1])
c3.metric("Genes / probes", expr.shape[0])

with st.expander("Clinical table (patients × variables)", expanded=False):
    st.dataframe(clinical.head(30), use_container_width=True)

with st.expander("Expression matrix preview (genes × patients)", expanded=False):
    st.dataframe(expr.iloc[:20, : min(12, expr.shape[1])], use_container_width=True)

# ----------------------------- Downloads -----------------------------
st.subheader("Download parsed tables")
colA, colB = st.columns(2)

clinical_csv = clinical.reset_index().to_csv(index=False).encode("utf-8")
expr_csv = (
    expr.reset_index()
       .rename(columns={"index": "ID_REF"})
       .merge(annot.reset_index(), on="ID_REF", how="left")
       .to_csv(index=False)
       .encode("utf-8")
)

colA.download_button("Download clinical table (CSV)", clinical_csv, "clinical_table.csv", "text/csv")
colB.download_button("Download expression matrix + annotation (CSV)", expr_csv, "expression_matrix.csv", "text/csv")

# ----------------------------- Quick QC -----------------------------
st.subheader("Quick QC")

missing_per_patient = (expr.isna().mean(axis=0) * 100).sort_values(ascending=False)
missing_per_gene = (expr.isna().mean(axis=1) * 100).sort_values(ascending=False)

qc1, qc2 = st.columns(2)
with qc1:
    st.markdown("**Missingness per patient (% genes missing)**")
    st.dataframe(missing_per_patient.head(15).to_frame("missing_%").round(2), use_container_width=True)
with qc2:
    st.markdown("**Missingness per gene (% patients missing)**")
    st.dataframe(missing_per_gene.head(15).to_frame("missing_%").round(2), use_container_width=True)

vals = expr.to_numpy().ravel()
vals = vals[~np.isnan(vals)]
fig, ax = plt.subplots()
ax.hist(vals, bins=60)
ax.set_xlabel("Expression value")
ax.set_ylabel("Count")
ax.set_title("Histogram of all expression values")
st.pyplot(fig, clear_figure=True)

# ----------------------------- PCA (samples) -----------------------------
st.subheader("PCA (samples)")
with st.expander("PCA settings", expanded=False):
    do_log = st.checkbox("Log2(x+1) transform before PCA", value=False)
    n_pcs = st.slider("Number of PCs", min_value=2, max_value=10, value=2)

x = expr.copy().fillna(0.0).astype(float)
if do_log:
    x = np.log2(x + 1.0)

X = x.T.values  # samples x genes
X = StandardScaler(with_mean=True, with_std=True).fit_transform(X)
pca = PCA(n_components=int(n_pcs), random_state=0)
pcs = pca.fit_transform(X)
pcs_df = pd.DataFrame(pcs, index=expr.columns, columns=[f"PC{i+1}" for i in range(int(n_pcs))])

fig, ax = plt.subplots()
ax.scatter(pcs_df["PC1"], pcs_df["PC2"])
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
ax.set_title("PCA of samples (PC1 vs PC2)")
st.pyplot(fig, clear_figure=True)

# ----------------------------- Survival analysis (basic) -----------------------------
st.subheader("Survival analysis (basic)")
if not LIFELINES_OK:
    st.warning("Install lifelines to enable survival analysis: `pip install lifelines`")
else:
    if "Survival_time" not in clinical.columns or "Survival_event" not in clinical.columns:
        st.warning("Survival_time / Survival_event not found in parsed clinical variables.")
    else:
        time_all = clinical["Survival_time"]
        event_all = clinical["Survival_event"]

        valid = time_all.notna() & event_all.notna()
        time = time_all[valid].astype(float)
        event = event_all[valid].astype(int)

        st.write(f"Using {valid.sum():,} patients with non-missing survival_time and survival_event.")
        kmf = KaplanMeierFitter()

        tabs = st.tabs(["KM by filter", "KM by gene"])

        with tabs[0]:
            possible_filters = [c for c in clinical.columns if c not in ["Survival_time", "Survival_event"]]
            if len(possible_filters) == 0:
                st.info("No filter rows detected beyond Survival_time and Survival_event.")
            else:
                filter_var = st.selectbox("Choose a filter variable", possible_filters)
                group = clinical.loc[valid, filter_var].astype(str)
                levels = sorted(group.dropna().unique().tolist())
                if len(levels) < 2:
                    st.warning("Selected filter has <2 groups.")
                else:
                    chosen = st.multiselect("Pick 2 groups to compare", levels, default=levels[:2], max_selections=2)
                    if len(chosen) == 2:
                        g1, g2 = chosen
                        mask1 = (clinical.loc[valid, filter_var].astype(str) == g1)
                        mask2 = (clinical.loc[valid, filter_var].astype(str) == g2)
                        fig, ax = plt.subplots()
                        for label, m in [(str(g1), mask1), (str(g2), mask2)]:
                            if m.sum() < 5:
                                continue
                            kmf.fit(time[m], event_observed=event[m], label=label)
                            kmf.plot(ax=ax)
                        ax.set_title(f"Kaplan–Meier by {filter_var}: {g1} vs {g2}")
                        ax.set_xlabel("Time")
                        ax.set_ylabel("Survival probability")
                        st.pyplot(fig, clear_figure=True)

        with tabs[1]:
            query = st.text_input("Search gene name contains (e.g., ESR1)", value="")
            if query.strip():
                hits = annot["Gene"].fillna("").str.contains(query, case=False, na=False)
                options = annot.index[hits].tolist()[:500]
            else:
                options = annot.index.tolist()[:500]
            gene_probe = st.selectbox("Pick probe ID (ID_REF)", options)
            split_method = st.selectbox("Split method", ["Median", "Upper vs Lower tertile"], index=0)

            xg = expr.loc[gene_probe].copy()
            xg = xg.reindex(expr.columns).astype(float)

            vmask = valid.reindex(expr.columns).fillna(False)
            xg = xg[vmask]
            t = time_all.reindex(xg.index).astype(float)
            e = event_all.reindex(xg.index).astype(int)

            if split_method == "Median":
                thr = np.nanmedian(xg.values)
                hi = xg >= thr
                lo = xg < thr
                labels = [f"High (>= median {thr:.3g})", "Low (< median)"]
                masks = [hi, lo]
            else:
                q1 = np.nanquantile(xg.values, 1/3)
                q2 = np.nanquantile(xg.values, 2/3)
                lo = xg <= q1
                hi = xg >= q2
                labels = [f"Upper tertile (>= {q2:.3g})", f"Lower tertile (<= {q1:.3g})"]
                masks = [hi, lo]

            fig, ax = plt.subplots()
            for label, m in zip(labels, masks):
                if int(m.sum()) < 5:
                    continue
                kmf.fit(t[m], event_observed=e[m], label=label)
                kmf.plot(ax=ax)
            gene_name = annot.loc[gene_probe, "Gene"] if gene_probe in annot.index else ""
            ax.set_title(f"Kaplan–Meier by gene: {gene_name} ({gene_probe})")
            ax.set_xlabel("Time")
            ax.set_ylabel("Survival probability")
            st.pyplot(fig, clear_figure=True)



# ----------------------------- Genome-wide survival scan (per-gene q-values) -----------------------------
st.subheader("Genome-wide survival scan: HR + log-rank across percentiles (25–75)")
st.write(
    "For each gene/probe, the app evaluates percentile thresholds (25–75 by default) and computes a **log-rank p-value** "
    "for High vs Low groups at each threshold. "
    "Then, **for each gene separately**, it applies Benjamini–Hochberg correction across that gene’s percentile tests only, "
    "and reports the cutoff with the smallest p-value together with its **within-gene q-value**."
)
st.warning(
    "Note: These q-values control FDR **within each gene across percentiles**, not across genes. "
    "If you want genome-wide FDR across genes, use a global adjustment across all gene×percentile tests."
)

def bh_qvals_1d(pvals: np.ndarray) -> np.ndarray:
    """
    Benjamini–Hochberg adjustment for a 1D numpy array of p-values.
    Returns q-values in the original order. NaNs are preserved.
    """
    p = pvals.astype(float)
    q = np.full_like(p, np.nan, dtype=float)
    mask = np.isfinite(p)
    p0 = p[mask]
    m = p0.size
    if m == 0:
        return q
    order = np.argsort(p0)
    ranked = p0[order]
    q0 = ranked * m / (np.arange(1, m + 1))
    q0 = np.minimum.accumulate(q0[::-1])[::-1]
    q0 = np.clip(q0, 0, 1)
    out0 = np.empty_like(p0)
    out0[order] = q0
    q[mask] = out0
    return q

def scan_gene_best_within_gene_q(expr_row: pd.Series, time: pd.Series, event: pd.Series, percentiles, min_group_n: int):
    """
    For one gene:
      - compute logrank p for each percentile cutoff
      - BH-adjust those p-values within this gene only
      - return the cutoff with min p and its corresponding q
    """
    x = expr_row.reindex(time.index).astype(float)
    valid = x.notna() & time.notna() & event.notna()
    if valid.sum() < 2 * min_group_n:
        return None

    x = x[valid]
    t = time[valid].astype(float)
    e = event[valid].astype(int)

    p_list = []
    thr_list = []
    nhi_list = []
    nlo_list = []
    pct_list = []

    x_vals = x.values
    for pct in percentiles:
        thr = np.nanpercentile(x_vals, pct)
        hi = x >= thr
        lo = ~hi
        nhi, nlo = int(hi.sum()), int(lo.sum())
        if nhi < min_group_n or nlo < min_group_n:
            continue
        lr = logrank_test(t[hi], t[lo], event_observed_A=e[hi], event_observed_B=e[lo])
        p = float(lr.p_value)

        pct_list.append(int(pct))
        p_list.append(p)
        thr_list.append(float(thr))
        nhi_list.append(nhi)
        nlo_list.append(nlo)

    if len(p_list) == 0:
        return None

    p_arr = np.array(p_list, dtype=float)
    q_arr = bh_qvals_1d(p_arr)

    best_idx = int(np.nanargmin(p_arr))
    return {
        "p": float(p_arr[best_idx]),
        "q": float(q_arr[best_idx]),
        "pct": int(pct_list[best_idx]),
        "thr": float(thr_list[best_idx]),
        "n_hi": int(nhi_list[best_idx]),
        "n_lo": int(nlo_list[best_idx]),
    }

def hr_continuous_cox(expr_row: pd.Series, time: pd.Series, event: pd.Series) -> float:
    """
    Univariate CoxPH HR for continuous (z-scored) expression; 1 fit per gene.
    HR is per +1 SD expression.
    """
    x = expr_row.reindex(time.index).astype(float)
    valid = x.notna() & time.notna() & event.notna()
    if valid.sum() < 20:
        return float("nan")

    x = x[valid]
    t = time[valid].astype(float)
    e = event[valid].astype(int)

    sd = float(np.nanstd(x.values))
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    xz = (x - float(np.nanmean(x.values))) / sd

    cox_df = pd.DataFrame({"Survival_time": t, "Survival_event": e, "GeneZ": xz.values})
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="Survival_time", event_col="Survival_event", show_progress=False)
    return float(np.exp(cph.params_["GeneZ"]))

def hr_binary_cox(expr_row: pd.Series, time: pd.Series, event: pd.Series, thr: float, min_group_n: int) -> float:
    """
    Univariate CoxPH HR for binary High (>=thr) vs Low; 1 fit per gene once the best thr is chosen.
    """
    x = expr_row.reindex(time.index).astype(float)
    valid = x.notna() & time.notna() & event.notna()
    if valid.sum() < 2 * min_group_n:
        return float("nan")

    x = x[valid]
    t = time[valid].astype(float)
    e = event[valid].astype(int)

    hi = (x >= thr).astype(int)
    if int(hi.sum()) < min_group_n or int((1 - hi).sum()) < min_group_n:
        return float("nan")

    cox_df = pd.DataFrame({"Survival_time": t, "Survival_event": e, "High": hi.values})
    cph = CoxPHFitter()
    cph.fit(cox_df, duration_col="Survival_time", event_col="Survival_event", show_progress=False)
    return float(np.exp(cph.params_["High"]))

if not LIFELINES_OK:
    st.warning("Install lifelines to enable the genome-wide scan: `pip install lifelines`")
else:
    if "Survival_time" in clinical.columns and "Survival_event" in clinical.columns:
        time_all = clinical["Survival_time"]
        event_all = clinical["Survival_event"]

        with st.expander("Scan settings", expanded=True):
            pct_low, pct_high = st.slider("Percentile range (inclusive)", 0, 100, (25, 75))
            step = st.selectbox("Percentile step", [1, 2, 5, 10], index=2)
            use_log1p_scan = st.checkbox("Apply log2(x+1) to expression before scanning", value=False)

            st.markdown("**Gene filtering**")
            enable_filtering = st.checkbox("Enable filtering (recommended)", value=True)
            min_nonzero_frac = st.slider("Min fraction non-zero", 0.0, 1.0, 0.30, 0.05)
            min_var = st.number_input("Min variance", min_value=0.0, value=0.10, step=0.05)
            top_var = st.number_input("Keep top-N variable genes (0 = all after filters)", min_value=0, value=5000, step=500)

            min_group_n = st.number_input("Minimum patients per group", min_value=3, max_value=500, value=10, step=1)

            hr_mode = st.selectbox(
                "Hazard ratio definition",
                ["Continuous Cox (per +1 SD)", "Binary Cox at best percentile"],
                index=0
            )

            use_parallel = st.checkbox("Parallelize (joblib threads - Cloud-safe)", value=True)
            st.caption("Tip: On Streamlit Cloud, process-based parallelism can crash apps. This app uses threaded parallelism for stability.")
            max_genes = st.number_input("Max genes to scan (0 = all after filtering)", min_value=0, value=0, step=1000)

        if st.button("Run genome-wide scan", type="primary"):
            percentiles = list(range(int(pct_low), int(pct_high) + 1, int(step)))
            expr_scan = expr.copy().astype(float)

            if use_log1p_scan:
                expr_scan = np.log2(expr_scan + 1.0)

            if enable_filtering:
                x0 = expr_scan.fillna(0.0)
                nz = (x0 > 0).mean(axis=1)
                var = x0.var(axis=1)
                expr_scan = expr_scan.loc[(nz >= float(min_nonzero_frac)) & (var >= float(min_var))]
                if top_var and top_var > 0 and expr_scan.shape[0] > int(top_var):
                    v = expr_scan.fillna(0.0).var(axis=1).sort_values(ascending=False)
                    expr_scan = expr_scan.loc[v.index[:int(top_var)]]

            gene_ids = expr_scan.index.tolist()
            if max_genes and max_genes > 0:
                gene_ids = gene_ids[:int(max_genes)]
                expr_scan = expr_scan.loc[gene_ids]

            patients = expr_scan.columns
            time_vec = time_all.reindex(patients)
            event_vec = event_all.reindex(patients)

            st.write(f"Scanning {len(gene_ids):,} genes × {len(percentiles)} percentiles (log-rank tests).")
            st.write("q-values are computed **within each gene** across its scanned percentiles.")

            def worker(gid: str):
                row = expr_scan.loc[gid]
                best = scan_gene_best_within_gene_q(row, time_vec, event_vec, percentiles, int(min_group_n))
                if best is None:
                    return None
                try:
                    if hr_mode.startswith("Continuous"):
                        hr = hr_continuous_cox(row, time_vec, event_vec)
                    else:
                        hr = hr_binary_cox(row, time_vec, event_vec, best["thr"], int(min_group_n))
                except Exception:
                    hr = float("nan")
                return {
                    "ID_REF": gid,
                    "Gene": annot.loc[gid, "Gene"] if gid in annot.index else "",
                    "Hazard_ratio": hr,
                    "logrank_p": best["p"],
                    "q_value": best["q"],
                }

            results = []
            if use_parallel:
                try:
                    from joblib import Parallel, delayed
                    out_list = Parallel(n_jobs=min(4, (os.cpu_count() or 2)), backend="threading")(
                        [delayed(worker)(gid) for gid in gene_ids]
                    )
                    results = [r for r in out_list if r is not None]
                except Exception as ex:
                    st.warning(f"Parallel failed ({ex}); running single-thread.")
                    use_parallel = False

            if not use_parallel:
                prog = st.progress(0.0)
                status = st.empty()
                for i, gid in enumerate(gene_ids, start=1):
                    r = worker(gid)
                    if r is not None:
                        results.append(r)
                    if i % 200 == 0 or i == len(gene_ids):
                        prog.progress(i / len(gene_ids))
                        status.write(f"{i:,}/{len(gene_ids):,} genes processed")

            if len(results) == 0:
                st.warning("No valid gene results. Try lowering min_group_n or relaxing filters.")
                st.stop()

            out = pd.DataFrame(results).sort_values(["logrank_p", "q_value"], ascending=True)
            st.success(f"Done. Results for {out.shape[0]:,} genes.")
            st.dataframe(out.head(50), use_container_width=True)

            csv_bytes = out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results CSV (ID_REF, Gene, HR, log-rank p, q)",
                data=csv_bytes,
                file_name="gene_survival_scan_results.csv",
                mime="text/csv"
            )
    else:
        st.warning("Survival_time and Survival_event were not found; cannot run genome-wide scan.")
