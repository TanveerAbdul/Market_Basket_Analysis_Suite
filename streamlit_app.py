import streamlit as st
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Market Basket Analysis", layout="wide")

st.title("Market Basket Analysis Suite — Streamlit App")
st.write("Upload a CSV of transactions or a basket-style file and run Apriori / Association Rules.")

# Import mlxtend with a helpful error message if dependencies are missing
try:
    from mlxtend.frequent_patterns import apriori, association_rules
except Exception as e:
    st.error(
        "Required package mlxtend (and its dependencies scikit-learn/scipy) is not installed in the environment. "
        "Please add 'mlxtend', 'scikit-learn', and 'scipy' to requirements.txt and redeploy.\n"
        f"Import error: {e}"
    )
    st.stop()


def detect_format(df):
    cols = [str(c).lower() for c in df.columns]
    if "invoiceno" in cols or "invoice" in cols:
        if "description" in cols or "item" in cols or "product" in cols:
            return "invoice_description"
    if "items" in cols or "transaction" in cols:
        return "transaction_rows"
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols and all(set(df[c].dropna().unique()).issubset({0,1}) for c in numeric_cols) and len(numeric_cols) == len(df.columns):
        return "onehot"
    if len(df.columns) == 1 and pd.api.types.is_string_dtype(df.iloc[:,0]):
        return "transaction_rows_single_col"
    return "unknown"


def invoice_to_onehot(df, invoice_col=None, item_col=None):
    if invoice_col is None or item_col is None:
        lc = {str(c).lower():c for c in df.columns}
        invoice_col = lc.get("invoiceno") or lc.get("invoice") or invoice_col
        item_col = lc.get("description") or lc.get("item") or lc.get("product") or item_col
    df_grouped = df.groupby([invoice_col, item_col]).size().unstack(fill_value=0)
    df_onehot = df_grouped.applymap(lambda x: 1 if x>0 else 0)
    return df_onehot


def transactions_to_onehot(list_of_txns):
    items = sorted({it for txn in list_of_txns for it in txn})
    onehot = []
    for txn in list_of_txns:
        row = {it: (1 if it in txn else 0) for it in items}
        onehot.append(row)
    return pd.DataFrame(onehot)


def parse_transactions_column(series):
    txns = []
    for val in series.fillna("").astype(str):
        for delim in [";", "|", ",", ";;", "::"]:
            if delim in val:
                parts = [p.strip() for p in val.split(delim) if p.strip()]
                txns.append(parts)
                break
        else:
            parts = [p.strip() for p in val.split() if p.strip()]
            txns.append(parts)
    return txns


uploaded = st.file_uploader("Upload transactions CSV", type=["csv","txt"], accept_multiple_files=False)
sample_data = st.checkbox("Use example sample dataset (toy)")

if sample_data:
    toy = [
        ["milk","bread","butter"],
        ["bread","butter"],
        ["milk","diaper","beer","bread"],
        ["milk","diaper","bread","cola"],
        ["bread","butter","cola"]
    ]
    df_onehot = transactions_to_onehot(toy)
    st.info("Using toy dataset with 5 transactions.")
else:
    df_onehot = None
    if uploaded:
        content = uploaded.read()
        try:
            df = pd.read_csv(io.BytesIO(content))
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            st.stop()
        fmt = detect_format(df)
        st.write(f"Detected format: {fmt}")
        if fmt == "invoice_description":
            st.write("Converting invoice-description format to basket (one-hot).")
            try:
                df_onehot = invoice_to_onehot(df)
            except Exception as e:
                st.error(f"Failed to convert invoice-description format: {e}")
                st.stop()
        elif fmt == "transaction_rows":
            col = [c for c in df.columns if str(c).lower() in ("items","transaction","items_list","basket")]
            col = col[0] if col else df.columns[0]
            txns = parse_transactions_column(df[col])
            df_onehot = transactions_to_onehot(txns)
        elif fmt == "transaction_rows_single_col":
            txns = parse_transactions_column(df.iloc[:,0])
            df_onehot = transactions_to_onehot(txns)
        elif fmt == "onehot":
            df_onehot = df.copy()
        else:
            st.warning("Unrecognized format. You can (1) provide InvoiceNo+Description columns, (2) a single column with items per transaction (delimiter separated), or (3) one-hot encoded columns. Try selecting the appropriate columns or reformat your CSV.")
            st.subheader("CSV preview")
            st.dataframe(df.head(10))
            st.stop()

if df_onehot is not None:
    st.subheader("One-hot encoded transaction sample")
    st.dataframe(df_onehot.head(10))

    st.sidebar.header("Apriori parameters")
    min_support = st.sidebar.slider("min_support", 0.01, 0.5, 0.05, 0.01)
    use_colnames = True
    min_len = st.sidebar.slider("min_len (min items in itemset)", 1, 5, 1)
    max_len = st.sidebar.slider("max_len (max items in itemset)", 1, 10, 3)
    run_apriori = st.sidebar.button("Run Apriori")

    if run_apriori:
        # Basic guard for very large datasets which can cause memory/time issues
        n_txns, n_items = df_onehot.shape[0], df_onehot.shape[1]
        if n_items > 400 or n_txns > 100000:
            st.warning(
                f"Dataset appears large (transactions={n_txns}, items={n_items}). Apriori may be very slow or run out of memory. "
                "Consider increasing min_support, sampling transactions, or pre-aggregating item counts."
            )
            proceed = st.sidebar.checkbox("Proceed with Apriori on large dataset (may be slow)", value=False)
            if not proceed:
                st.info("Adjust parameters or sample your data, then run Apriori.")
                st.stop()

        with st.spinner("Running Apriori..."):
            try:
                frequent_itemsets = apriori(df_onehot, min_support=min_support, use_colnames=use_colnames)
                frequent_itemsets["length"] = frequent_itemsets["itemsets"].apply(lambda x: len(x))
                frequent_itemsets = frequent_itemsets[(frequent_itemsets["length"] >= min_len) & (frequent_itemsets["length"] <= max_len)]
                frequent_itemsets = frequent_itemsets.sort_values("support", ascending=False).reset_index(drop=True)
                st.success(f"Apriori finished. Found {len(frequent_itemsets)} frequent itemsets.")
                st.dataframe(frequent_itemsets.head(50))
                st.download_button("Download frequent itemsets (CSV)", frequent_itemsets.to_csv(index=False).encode('utf-8'), file_name="frequent_itemsets.csv")
            except MemoryError:
                st.error("Apriori ran out of memory. Try increasing min_support or reducing the number of unique items/transactions.")
            except Exception as e:
                st.error(f"Apriori failed: {e}")

        st.sidebar.header("Association rules")
        metric = st.sidebar.selectbox("metric", ["confidence","lift","leverage","conviction"], index=0)
        min_threshold = st.sidebar.slider("min threshold for metric", 0.01, 1.0, 0.5, 0.01)
        run_rules = st.sidebar.button("Generate rules")

        if run_rules:
            with st.spinner("Computing association rules..."):
                try:
                    rules = association_rules(frequent_itemsets, metric=metric, min_threshold=min_threshold)
                    rules = rules.sort_values(by="confidence", ascending=False).reset_index(drop=True)
                    st.success(f"Generated {len(rules)} rules.")
                    st.dataframe(rules[["antecedents","consequents","support","confidence","lift"]].head(100))
                    st.download_button("Download rules (CSV)", rules.to_csv(index=False).encode("utf-8"), file_name="association_rules.csv")
                except Exception as e:
                    st.error(f"Association rules failed: {e}")

        # plotting (wrapped in try/except in case plotting libs or data cause issues)
        try:
            st.subheader("Support distribution of frequent itemsets")
            fig, ax = plt.subplots(figsize=(6,3))
            sns.histplot(frequent_itemsets["support"], bins=20, ax=ax)
            ax.set_xlabel("Support")
            st.pyplot(fig)

            st.subheader("Top itemsets by support")
            top_n = st.slider("Top N itemsets to plot", 3, 30, 10)
            top_itemsets = frequent_itemsets.head(top_n)
            if not top_itemsets.empty:
                names = [" , ".join(sorted(list(x))) for x in top_itemsets["itemsets"]]
                fig2, ax2 = plt.subplots(figsize=(8, 0.4*len(names)+1))
                sns.barplot(x=top_itemsets["support"], y=names, ax=ax2)
                ax2.set_xlabel("Support")
                st.pyplot(fig2)
        except Exception as e:
            st.warning(f"Plotting failed or no results to plot: {e}")

    st.markdown("---")
    st.caption("If your repository already has Market Basket analysis modules you'd like integrated, tell me which file(s) to import and I can modify this app to call them directly.")
