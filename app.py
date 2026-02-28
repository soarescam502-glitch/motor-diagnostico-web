import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Motor Diagnóstico", layout="wide")
st.title("Motor Diagnóstico — CSV (Airtable)")
st.caption("Upload: Diagnósticos, Pesos, Respostas do caso. Resultado: Top 10 + Probabilidade relativa (softmax com temperatura).")

diag_file = st.file_uploader("1) Diagnósticos (CSV)", type=["csv"])
pes_file  = st.file_uploader("2) Pesos (CSV)", type=["csv"])
resp_file = st.file_uploader("3) Respostas do caso (CSV)", type=["csv"])

def clean_text(x):
    if pd.isna(x):
        return None
    return str(x).strip().lower()

def norm_cols(df):
    return df.rename(columns={c: c.strip() for c in df.columns})

def ensure_rename(df, want, keywords):
    if want in df.columns:
        return df
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in keywords):
            return df.rename(columns={c: want})
    return df

def prep(diag, pes, resp):
    diag = norm_cols(diag)
    pes  = norm_cols(pes)
    resp = norm_cols(resp)

    # Diagnósticos
    if "Diagnósticos" not in diag.columns:
        cand = [c for c in diag.columns if "diag" in c.lower()]
        if cand: diag = diag.rename(columns={cand[0]: "Diagnósticos"})
    if "Prior" not in diag.columns:
        cand = [c for c in diag.columns if "prior" in c.lower()]
        if cand: diag = diag.rename(columns={cand[0]: "Prior"})

    # Pesos
    pes = ensure_rename(pes, "Diagnóstico", ["diagn"])
    pes = ensure_rename(pes, "Variáveis",   ["vari"])
    pes = ensure_rename(pes, "Quando",      ["quando", "cond", "resposta"])
    pes = ensure_rename(pes, "Peso",        ["peso", "weight"])

    # Respostas
    resp = ensure_rename(resp, "Caso",     ["caso"])
    resp = ensure_rename(resp, "Variável", ["vari"])
    resp = ensure_rename(resp, "Resposta", ["resposta", "answer"])

    # Checagem mínima
    need_diag = {"Diagnósticos","Prior"}
    need_pes  = {"Diagnóstico","Variáveis","Quando","Peso"}
    need_resp = {"Caso","Variável","Resposta"}

    miss = []
    miss += [f"Diagnósticos.{c}" for c in need_diag if c not in diag.columns]
    miss += [f"Pesos.{c}" for c in need_pes if c not in pes.columns]
    miss += [f"Respostas.{c}" for c in need_resp if c not in resp.columns]
    if miss:
        raise ValueError("Colunas faltando: " + ", ".join(miss))

    # Prior num
    diag["Prior_num"] = pd.to_numeric(diag["Prior"], errors="coerce").fillna(0.0)

    # Filtra ativos se existir
    if "Ativo?" in diag.columns:
        active_mask = diag["Ativo?"].astype(str).str.contains("checked", case=False, na=False)
        diag_use = diag[active_mask].copy()
    else:
        diag_use = diag.copy()

    diag_list = diag_use[["Diagnósticos","Prior_num"]].dropna(subset=["Diagnósticos"]).copy()

    pes_use = pes.dropna(subset=["Diagnóstico","Variáveis","Quando"]).copy()
    pes_use["d"] = pes_use["Diagnóstico"].astype(str)
    pes_use["v"] = pes_use["Variáveis"].astype(str)
    pes_use["cond"] = pes_use["Quando"].apply(clean_text)
    pes_use["peso_num"] = pd.to_numeric(pes_use["Peso"], errors="coerce").fillna(0.0)

    resp_use = resp.dropna(subset=["Caso","Variável","Resposta"]).copy()
    resp_use["case"] = resp_use["Caso"].astype(str)
    resp_use["var"]  = resp_use["Variável"].astype(str)
    resp_use["ans"]  = resp_use["Resposta"].apply(clean_text)

    return diag_list, pes_use, resp_use

def rank_case(case_id, diag_list, pes_use, resp_use):
    r = resp_use[resp_use["case"] == str(case_id)]
    if r.empty:
        return pd.DataFrame(columns=["Diagnóstico","Score","Prior","Regras_acionadas"])

    rmap = dict(zip(r["var"], r["ans"]))
    rows = []

    for _, drow in diag_list.iterrows():
        dname = drow["Diagnósticos"]
        prior = float(drow["Prior_num"])
        score = prior
        hits = 0

        w = pes_use[pes_use["d"] == str(dname)]
        for _, wr in w.iterrows():
            vname = wr["v"]
            cond  = wr["cond"]
            wgt   = float(wr["peso_num"])

            ans = rmap.get(vname)
            if ans is None:
                continue
            if ans == cond:
                score += wgt
                hits += 1

        rows.append((dname, score, prior, hits))

    out = pd.DataFrame(rows, columns=["Diagnóstico","Score","Prior","Regras_acionadas"])
    out = out.sort_values(["Score","Regras_acionadas"], ascending=[False, False]).reset_index(drop=True)
    return out

def add_prob_soft(out, temperature=3.0):
    out = out.copy()
    s = out["Score"].astype(float).values
    s_shift = (s - s.max()) / float(temperature)
    p = np.exp(s_shift)
    p = p / p.sum()
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    out.insert(3, "Prob_%", (p * 100).round(1))
    return out

if diag_file and pes_file and resp_file:
    try:
        diag = pd.read_csv(diag_file)
        pes  = pd.read_csv(pes_file)
        resp = pd.read_csv(resp_file)

        diag_list, pes_use, resp_use = prep(diag, pes, resp)

        cases = sorted(resp_use["case"].unique().tolist())
        st.success(f"Casos encontrados: {len(cases)}")

        col1, col2 = st.columns([2,1])
        with col1:
            case_id = st.selectbox("Selecione o caso", cases)
        with col2:
            temperature = st.number_input("Temperatura (suavidade)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)

        out = rank_case(case_id, diag_list, pes_use, resp_use).head(10)
        out = add_prob_soft(out, temperature=temperature)

        st.subheader(f"Top 10 — Caso {case_id}")
        st.dataframe(out, use_container_width=True)

        csv = out.to_csv(index=False).encode("utf-8")
        st.download_button("Baixar Top 10 (CSV)", csv, file_name=f"top10_{case_id}.csv", mime="text/csv")

    except Exception as e:
        st.error(str(e))
else:
    st.info("Faça upload dos 3 CSVs para iniciar.")