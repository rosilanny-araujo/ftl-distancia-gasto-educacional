# -*- coding: utf-8 -*-
# Seção FTL do notebook do Colab (FTL 1 a FTL 10).
# As entradas vêm do modelo final da dissertação e não estão neste repositório.

"""# Projeto Future Tech Leaders Brasil (Space Tech Bootcamp 2026)

## Dispersão territorial e eficiência de gasto

Este projeto verifica se a fronteira de gasto classifica como ineficientes municípios que gastam mais por aluno devido à dispersão da população pelo território.

O LISA da fronteira de gasto (R10.2) mostra um agrupamento de municípios com gasto acima do esperado no Pontal do Paranapanema, região extensa e rural. Nenhuma variável do modelo mede como a população se distribui no território. O eixo Campinas-Jundiaí entra como contraste, pois também tem gasto acima do esperado, mas é denso.
"""

# FTL 1: Base do teste de dispersão (eficiência de gasto x densidade)
import numpy as np
import pandas as pd
import geopandas as gpd
from google.colab import drive

drive.mount("/content/drive", force_remount=True)
PASTA = "/content/drive/MyDrive/dissertacao_resultados"

# 1) Eficiência de gasto do modelo final (R10.1) e LISA (R10.2)
ef = pd.read_csv(f"{PASTA}/faixas_custo_pib_final.csv")
lisa = pd.read_csv(f"{PASTA}/lisa_custo_final.csv")[["codigo_municipio", "lisa_quadrante", "lisa_sig"]]

# 2) População (base enviada ao Colab)
base = pd.read_csv("base_unica_consolidada_v6.csv")[["codigo_municipio", "populacao"]]

# 3) Área de cada município, em km², pela malha do IBGE (API de malhas) em projeção métrica
URL_MALHA = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/35"
             "?formato=application/vnd.geo+json&intrarregiao=municipio&qualidade=intermediaria")
malha = gpd.read_file(URL_MALHA)
malha["codigo_municipio"] = malha["codarea"].astype(int)
malha["area_km2"] = malha.to_crs(5880).area / 1e6
print(f"Malha: {len(malha)} municípios")

# 4) Junção e densidade
ftl = (ef.merge(lisa, on="codigo_municipio", how="left")
         .merge(base, on="codigo_municipio", how="left")
         .merge(malha[["codigo_municipio", "area_km2"]], on="codigo_municipio", how="left"))
ftl["densidade"] = ftl["populacao"] / ftl["area_km2"]
ftl["log_densidade"] = np.log(ftl["densidade"])

# 5) Conferência
print(f"Municípios: {len(ftl)} | sem densidade: {ftl['densidade'].isna().sum()}")
print(f"Área total: {ftl['area_km2'].sum():,.0f} km²")
print(ftl[["eficiencia_custo", "populacao", "area_km2", "densidade"]].describe().round(2))

"""**FTL 1: resultado**

A base tem 606 municípios, todos com densidade. A área vem da malha do IBGE (API de malhas), pois o `geobr` deu erro com a versão atual do `duckdb`. A densidade vai de 3,5 a 14.422 hab/km² e tem forte assimetria, por isso os testes usam o log da densidade.
"""

# FTL 2: Eficiência de gasto x densidade
from scipy.stats import spearmanr

# 1) Correlação
rho, p = spearmanr(ftl["log_densidade"], ftl["eficiencia_custo"])
print(f"Spearman eficiência de gasto x densidade: rho = {rho:.3f} | p = {p:.4f}")

# 2) Quartis de densidade
ftl["quartil_densidade"] = pd.qcut(ftl["densidade"], 4, labels=["Q1 (menos denso)", "Q2", "Q3", "Q4 (mais denso)"])
tab_q = (ftl.groupby("quartil_densidade", observed=True)
           .agg(n=("eficiencia_custo", "size"),
                densidade_mediana=("densidade", "median"),
                eficiencia_media=("eficiencia_custo", "mean"),
                pct_faixa_baixa=("faixa_custo", lambda s: 100 * (s == "Baixa").mean()),
                pct_faixa_alta=("faixa_custo", lambda s: 100 * (s == "Alta").mean())))
print("\n--- Eficiência de gasto por quartil de densidade ---")
print(tab_q.round(2).to_string())

# 3) Os dois núcleos do LISA
PONTAL = ["Emilianópolis", "Euclides da Cunha Paulista", "Marabá Paulista",
          "Mirante do Paranapanema", "Rosana", "Teodoro Sampaio"]
CAMPINAS_JUNDIAI = ["Itatiba", "Itupeva", "Louveira", "Valinhos", "Vinhedo"]
ftl["pct_densidade"] = ftl["densidade"].rank(pct=True) * 100

for nome, grupo in [("Pontal do Paranapanema", PONTAL), ("Eixo Campinas-Jundiaí", CAMPINAS_JUNDIAI)]:
    sub = ftl[ftl["nome_municipio"].isin(grupo)]
    print(f"\n--- {nome} ({len(sub)} de {len(grupo)} encontrados) ---")
    print(sub[["nome_municipio", "densidade", "pct_densidade", "eficiencia_custo", "faixa_custo", "lisa_quadrante"]]
          .sort_values("densidade").round(2).to_string(index=False))

"""**FTL 2: resultado**

O Spearman entre a eficiência de gasto e o log da densidade é 0,029 (p = 0,478), sem relação monotônica.

Por quartil, a relação tem forma de U. Q1 e Q4 têm mais municípios na faixa Baixa (19,1% e 16,5%) do que Q2 e Q3 (9,3% e 11,9%).

O Pontal fica na ponta menos densa (5 de 6 municípios abaixo do percentil 12,4) e o eixo Campinas-Jundiaí na ponta mais densa (percentis 89 a 94). Na ponta rural, o padrão é compatível com custo de dispersão. Na ponta urbana, a dispersão não explica o gasto.
"""

# FTL 3: Teste formal do U e gráfico para a apresentação
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, mannwhitneyu

centro = ftl["quartil_densidade"].isin(["Q2", "Q3"])

# 1) Pontas contra o meio
print("--- Pontas contra o meio (Q2 e Q3 juntos) ---")
for q in ["Q1 (menos denso)", "Q4 (mais denso)"]:
    ponta = ftl["quartil_densidade"] == q
    baixa_p, baixa_c = (ftl.loc[ponta, "faixa_custo"] == "Baixa"), (ftl.loc[centro, "faixa_custo"] == "Baixa")
    tabela = [[baixa_p.sum(), (~baixa_p).sum()], [baixa_c.sum(), (~baixa_c).sum()]]
    odds, p_f = fisher_exact(tabela)
    _, p_mw = mannwhitneyu(ftl.loc[ponta, "eficiencia_custo"], ftl.loc[centro, "eficiencia_custo"])
    print(f"{q}: faixa Baixa {100*baixa_p.mean():.1f}% x {100*baixa_c.mean():.1f}% "
          f"(Fisher p = {p_f:.4f}, razão de chances = {odds:.2f}) | "
          f"eficiência {ftl.loc[ponta, 'eficiencia_custo'].mean():.3f} x {ftl.loc[centro, 'eficiencia_custo'].mean():.3f} "
          f"(Mann-Whitney p = {p_mw:.4f})")

# 2) Termo quadrático (log da densidade centrado)
media_log = ftl["log_densidade"].mean()
ftl["z"] = ftl["log_densidade"] - media_log
mod = smf.ols("eficiencia_custo ~ z + I(z**2)", data=ftl).fit(cov_type="HC3")
b1, b2 = mod.params["z"], mod.params["I(z ** 2)"]
pico = np.exp(media_log - b1 / (2 * b2))
print("\n--- Modelo quadrático (erros robustos HC3) ---")
print(mod.summary().tables[1])
print(f"R² = {mod.rsquared:.3f} | densidade no pico da eficiência: {pico:.0f} hab/km²")

# 3) Gráfico
AZUL, LARANJA, CINZA, TINTA = "#257de0", "#f47230", "#b8b8b8", "#2b2b2b"
ftl["decil"] = pd.qcut(ftl["densidade"], 10, labels=False)
decis = ftl.groupby("decil").agg(dens=("densidade", "median"), ef=("eficiencia_custo", "mean"))

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
ax.scatter(ftl["densidade"], ftl["eficiencia_custo"], s=10, color=CINZA, alpha=0.6, linewidths=0,
           label="Municípios (606)")
ax.plot(decis["dens"], decis["ef"], color=TINTA, lw=2, marker="o", ms=5, label="Média por decil de densidade")

POS_ROTULO = {"Pontal do Paranapanema": (4.2, 0.33), "Eixo Campinas-Jundiaí": (300, 0.475)}
for grupo, cor, rotulo in [(PONTAL, AZUL, "Pontal do Paranapanema"), (CAMPINAS_JUNDIAI, LARANJA, "Eixo Campinas-Jundiaí")]:
    sub = ftl[ftl["nome_municipio"].isin(grupo)]
    ax.scatter(sub["densidade"], sub["eficiencia_custo"], s=60, color=cor, edgecolors="white", linewidths=1.5,
               zorder=3, label=rotulo)
    ax.text(*POS_ROTULO[rotulo], rotulo, fontsize=10, color=TINTA, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))

ax.set_xscale("log")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", ".")))
ax.set_xlabel("Densidade demográfica (hab/km², escala log)")
ax.set_ylabel("Eficiência de gasto (modelo final)")
ax.set_title("A eficiência de gasto cai nas duas pontas da densidade", loc="left", fontsize=13, fontweight="bold")
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.32))
plt.tight_layout()
plt.savefig(f"{PASTA}/ftl_fig_u_densidade.png", dpi=300, bbox_inches="tight")
plt.show()

"""**FTL 3: resultado**

O Q1 tem 19,1% dos municípios na faixa Baixa, contra 10,6% no Q2 e Q3 (Fisher p = 0,019). No Q4 a diferença é menor e não chega a 5% de significância (p = 0,098).

O termo quadrático é negativo e significativo (p = 0,001), com pico de eficiência em torno de 113 hab/km². O R² é baixo (0,024), mas o teste não busca explicar a eficiência. Ele verifica se existe um padrão ligado ao território.
"""

# FTL 4: Imagens Sentinel-2 dos casos extremos (STAC, Planetary Computer)
# Colab: !pip install pystac-client planetary-computer odc-stac -q

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import pystac_client
import planetary_computer
from odc.stac import load as stac_load

catalogo = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

PERIODO = "2026-06-01/2026-08-31"   # estação seca em SP
MAX_NUVENS = 10                      # % de cobertura de nuvens por cena

def realce(rgb, p_baixo=2, p_alto=98, gama=1.2):
    """Contraste com os mesmos limites nas três bandas, para preservar o equilíbrio de cor."""
    lo, hi = np.nanpercentile(rgb, [p_baixo, p_alto])
    return np.clip((rgb - lo) / (hi - lo), 0, 1) ** (1 / gama)

def imagem_municipio(nome, resolucao=20):
    cod = ftl.loc[ftl["nome_municipio"] == nome, "codigo_municipio"].iloc[0]
    geom = malha.loc[malha["codigo_municipio"] == cod]
    bbox = geom.to_crs(4326).total_bounds.tolist()

    busca = catalogo.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=PERIODO,
                            query={"eo:cloud_cover": {"lt": MAX_NUVENS}})
    itens = list(busca.items())
    assert itens, f"Nenhuma cena com menos de {MAX_NUVENS}% de nuvens para {nome}."

    ds = stac_load(itens, bands=["B04", "B03", "B02"], bbox=bbox, resolution=resolucao,
                   groupby="solar_day", chunks={})
    composto = ds.median(dim="time").compute()

    rgb = np.dstack([composto[b].values for b in ["B04", "B03", "B02"]]).astype(float)
    datas = sorted({i.datetime.date() for i in itens})
    return realce(rgb), composto, geom.to_crs(composto.odc.crs), datas

def barra_escala(ax, x, y, km=5):
    """Barra de escala em metros, com contorno escuro para ler sobre qualquer fundo."""
    contorno = [pe.withStroke(linewidth=3, foreground="black")]
    x0 = x.min() + 0.05 * (x.max() - x.min())
    y0 = y.min() + 0.05 * (y.max() - y.min())
    ax.plot([x0, x0 + km * 1000], [y0, y0], color="white", lw=4, solid_capstyle="butt",
            path_effects=[pe.withStroke(linewidth=6, foreground="black")])
    ax.text(x0 + km * 500, y0 + 0.025 * (y.max() - y.min()), f"{km} km", color="white",
            ha="center", fontsize=10, fontweight="bold", path_effects=contorno)

def br(v, casas=2):
    return f"{v:.{casas}f}".replace(".", ",")

fig, axes = plt.subplots(1, 2, figsize=(13, 6.8), dpi=150)
for ax, nome in zip(axes, ["Marabá Paulista", "Vinhedo"]):
    rgb, comp, contorno, datas = imagem_municipio(nome)
    x, y = comp.x.values, comp.y.values
    ax.imshow(rgb, extent=[x.min(), x.max(), y.min(), y.max()])
    contorno.boundary.plot(ax=ax, color="white", linewidth=1.5)
    barra_escala(ax, x, y, km=5)
    linha = ftl.loc[ftl["nome_municipio"] == nome].iloc[0]
    ax.set_title(f"{nome}\n{linha['area_km2']:.0f} km² | {linha['densidade']:.0f} hab/km² | "
                 f"eficiência de gasto {br(linha['eficiencia_custo'])}", fontsize=11, loc="left")
    ax.axis("off")
    print(f"{nome}: {len(datas)} datas combinadas, de {datas[0]} a {datas[-1]}")

fig.text(0.01, 0.01, "Imagem: Copernicus Sentinel-2 L2A, mediana das cenas de jun. a ago. de 2026 com menos de 10% "
         "de nuvens, cor natural (B04, B03, B02). Contorno: malha municipal do IBGE. "
         "As escalas dos dois painéis são diferentes.", fontsize=8, color="#555555")
plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig(f"{PASTA}/ftl_fig_satelite_casos.png", dpi=300, bbox_inches="tight")
plt.show()

"""**FTL 4: resultado**

Imagens Sentinel-2 em cor natural, com a mediana das cenas de junho a agosto de 2026 com menos de 10% de nuvens. Marabá Paulista tem área grande e pouca ocupação. Vinhedo tem ocupação urbana contínua.
"""

# FTL 5: Mesorregiões, U dentro das regiões e tamanho da penalização
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

# 1) Retrato por mesorregião
meso = (ftl.groupby("mesorregiao")
          .agg(n=("eficiencia_custo", "size"),
               densidade_mediana=("densidade", "median"),
               eficiencia_media=("eficiencia_custo", "mean"),
               pct_faixa_baixa=("faixa_custo", lambda s: 100 * (s == "Baixa").mean()),
               pct_q1=("quartil_densidade", lambda s: 100 * (s == "Q1 (menos denso)").mean()))
          .sort_values("pct_faixa_baixa", ascending=False))
pct_estado = 100 * (ftl["faixa_custo"] == "Baixa").mean()
print(f"--- 1) Mesorregiões (estado: {pct_estado:.1f}% na faixa Baixa) ---")
print(meso.round(2).to_string())

# 2) O U dentro das mesorregiões (efeito fixo de mesorregião)
m_sem = smf.ols("eficiencia_custo ~ z + I(z**2)", data=ftl).fit(cov_type="HC3")
m_com = smf.ols("eficiencia_custo ~ z + I(z**2) + C(mesorregiao)", data=ftl).fit(cov_type="HC3")
print("\n--- 2) Termo quadrático com e sem controle de mesorregião ---")
for rot, m in [("Sem mesorregião (FTL 3)", m_sem), ("Com mesorregião", m_com)]:
    b2, p2 = m.params["I(z ** 2)"], m.pvalues["I(z ** 2)"]
    pico = np.exp(media_log - m.params["z"] / (2 * b2))
    print(f"{rot}: z² = {b2:.4f} (p = {p2:.4f}) | pico em {pico:.0f} hab/km² | R² = {m.rsquared:.3f}")

# 3) Tamanho da penalização (aproximação em duas etapas, só na ponta rural)
ftl["u_hat"] = -np.log(ftl["eficiencia_custo"])
m_u = smf.ols("u_hat ~ z + I(z**2) + C(mesorregiao)", data=ftl).fit(cov_type="HC3")
c1, c2 = m_u.params["z"], m_u.params["I(z ** 2)"]
z_pico = -c1 / (2 * c2)                                   # densidade de menor ineficiência
efeito = lambda zz: c1 * zz + c2 * zz**2
ftl["penalizacao_u"] = np.where(ftl["z"] < z_pico, efeito(ftl["z"]) - efeito(z_pico), 0.0)
ftl["eficiencia_ajustada"] = np.exp(-(ftl["u_hat"] - ftl["penalizacao_u"]))
ftl["ganho"] = ftl["eficiencia_ajustada"] - ftl["eficiencia_custo"]

# Ranking (1 = mais eficiente) e os 20% piores pela estimativa pontual
ftl["rank_antes"] = ftl["eficiencia_custo"].rank(ascending=False).astype(int)
ftl["rank_depois"] = ftl["eficiencia_ajustada"].rank(ascending=False).astype(int)
corte_antes = ftl["eficiencia_custo"].quantile(0.2)
corte_depois = ftl["eficiencia_ajustada"].quantile(0.2)
ftl["pior20_antes"] = ftl["eficiencia_custo"] <= corte_antes
ftl["pior20_depois"] = ftl["eficiencia_ajustada"] <= corte_depois

print(f"\n--- 3) Tamanho da penalização (ponta rural, abaixo de {np.exp(media_log + z_pico):.0f} hab/km²) ---")
print(f"Municípios ajustados: {(ftl['penalizacao_u'] > 0).sum()} de {len(ftl)}")
print(ftl.groupby("quartil_densidade", observed=True)["ganho"]
         .agg(ganho_medio="mean", ganho_maximo="max").round(3).to_string())
saem = (ftl["pior20_antes"] & ~ftl["pior20_depois"]).sum()
entram = (~ftl["pior20_antes"] & ftl["pior20_depois"]).sum()
print(f"\nEntre os 20% piores: {saem} municípios saem e {entram} entram depois do ajuste")
print(f"Spearman entre a eficiência antes e depois: {spearmanr(ftl['eficiencia_custo'], ftl['eficiencia_ajustada'])[0]:.3f}")

cols = ["nome_municipio", "densidade", "eficiencia_custo", "eficiencia_ajustada", "rank_antes", "rank_depois"]
for nome, grupo in [("Pontal do Paranapanema", PONTAL), ("Eixo Campinas-Jundiaí", CAMPINAS_JUNDIAI)]:
    print(f"\n--- {nome} ---")
    print(ftl.loc[ftl["nome_municipio"].isin(grupo), cols].sort_values("densidade").round(3).to_string(index=False))

"""**FTL 5: resultado**

Litoral Sul Paulista (43,8%) e Presidente Prudente (19,6%) têm mais municípios na faixa Baixa que o estado (14,2%). Outras regiões rurais, como Assis e Itapetininga, ficam abaixo de 3%. A densidade sozinha não explica a diferença entre regiões.

O U se mantém com efeito fixo de mesorregião (z² = -0,0076, p = 0,002). A penalização vem de municípios mais dispersos que os vizinhos da própria região.

O ajuste em duas etapas aumenta a eficiência do Q1 em 3,4 pontos, em média, e em até 11,2 pontos. Marabá Paulista sobe 47 posições. Rosana e Mirante do Paranapanema quase não mudam, pois a densidade não explica a eficiência baixa dos dois.
"""

# FTL 6: Densidade nas faixas do painel e na matriz resultado x gasto
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, kruskal

# Matriz final da dissertação (produção v2 x custo com PIB), salva pela célula da matriz final
mf = pd.read_csv(f"{PASTA}/matriz_final.csv")
d6 = mf.merge(ftl[["codigo_municipio", "densidade", "log_densidade", "z", "quartil_densidade"]],
              on="codigo_municipio", how="inner")
print(f"Municípios na matriz com densidade: {len(d6)}")
p_cols = [c for c in d6.columns if c.startswith(("p_top20", "p_bottom20"))]
print(f"Colunas de probabilidade encontradas: {p_cols}")

ordem_q = ["Q1 (menos denso)", "Q2", "Q3", "Q4 (mais denso)"]
centro = d6["quartil_densidade"].isin(["Q2", "Q3"])
q1 = d6["quartil_densidade"] == "Q1 (menos denso)"

# 1) Probabilidades posteriores por quartil de densidade
print("\n--- 1) Probabilidade posterior mediana por quartil ---")
print(d6.groupby("quartil_densidade", observed=True)[p_cols].median().reindex(ordem_q).round(3).to_string())
for c in p_cols:
    grupos = [g[c].dropna() for _, g in d6.groupby("quartil_densidade", observed=True)]
    print(f"Kruskal-Wallis {c}: p = {kruskal(*grupos).pvalue:.4f}")

# Faixa Alta de gasto: Q1 contra o centro
alta = d6["faixa_custo"] == "Alta"
tab = [[(alta & q1).sum(), (~alta & q1).sum()], [(alta & centro).sum(), (~alta & centro).sum()]]
odds, p_f = fisher_exact(tab)
print(f"\nFaixa Alta de gasto: Q1 {100*alta[q1].mean():.1f}% x centro {100*alta[centro].mean():.1f}% "
      f"(Fisher p = {p_f:.4f}, razão de chances = {odds:.2f})")

# 2) Dimensão de Ideb (produção): a densidade também pesa?
print("\n--- 2) Eficiência de produção (Ideb) x densidade ---")
print(pd.crosstab(d6["quartil_densidade"], d6["faixa_prod"], normalize="index")
        .reindex(index=ordem_q).mul(100).round(1).to_string())
m_prod = smf.ols("eficiencia_prod ~ z + I(z**2) + C(mesorregiao)", data=d6).fit(cov_type="HC3")
print(f"Quadrático com mesorregião: z = {m_prod.params['z']:.4f} (p = {m_prod.pvalues['z']:.4f}) | "
      f"z² = {m_prod.params['I(z ** 2)']:.4f} (p = {m_prod.pvalues['I(z ** 2)']:.4f})")

# 3) Quadrantes da matriz por quartil de densidade
d6["quadrante"] = d6["quadrante"].fillna("").replace("", "Demais")
print("\n--- 3) Quadrantes x quartil de densidade (contagens) ---")
print(pd.crosstab(d6["quadrante"], d6["quartil_densidade"]).reindex(columns=ordem_q, fill_value=0).to_string())
for q in ["Referência", "Prioridade", "Bom resultado, gasto alto", "Gasto enxuto, resultado fraco"]:
    sub = d6[d6["quadrante"] == q].sort_values("densidade")
    print(f"\n{q} ({len(sub)}):")
    print(sub[["nome_municipio", "mesorregiao", "densidade", "quartil_densidade"]].round(1).to_string(index=False))

"""**FTL 6: resultado**

As probabilidades posteriores de gasto variam com a densidade e repetem o U (Kruskal-Wallis p = 0,0005 nos 20% piores). No Q1, 11,8% dos municípios estão na faixa Alta, contra 21,5% no Q2 e Q3 (Fisher p = 0,014).

A eficiência de Ideb não varia com a densidade (p = 0,13). A dispersão aumenta o gasto, mas não piora o resultado.

Na matriz resultado x gasto, 9 dos 11 municípios de Referência estão no Q2 ou Q3.
"""

# FTL 7: Robustez com a densidade de alunos
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, fisher_exact

mat = pd.read_csv("base_unica_consolidada_v6.csv")[["codigo_municipio", "matricula_municipal_anos_iniciais_2024"]]
r = ftl.merge(mat, on="codigo_municipio", how="left")
r["dens_alunos"] = r["matricula_municipal_anos_iniciais_2024"] / r["area_km2"]
r = r[r["dens_alunos"] > 0].copy()
print(f"Municípios com densidade de alunos: {len(r)} de {len(ftl)}")

rho, _ = spearmanr(r["densidade"], r["dens_alunos"])
print(f"Spearman entre densidade populacional e densidade de alunos: {rho:.3f}")

ordem_q = ["Q1 (menos denso)", "Q2", "Q3", "Q4 (mais denso)"]

def testes(df, col, rotulo):
    d = df.copy()
    d["lz"] = np.log(d[col]) - np.log(d[col]).mean()
    d["q"] = pd.qcut(d[col], 4, labels=ordem_q)
    tab = (d.groupby("q", observed=True)
             .agg(eficiencia_media=("eficiencia_custo", "mean"),
                  pct_baixa=("faixa_custo", lambda s: 100 * (s == "Baixa").mean()),
                  pct_alta=("faixa_custo", lambda s: 100 * (s == "Alta").mean())))
    q1, centro = d["q"] == ordem_q[0], d["q"].isin(ordem_q[1:3])
    baixa = d["faixa_custo"] == "Baixa"
    _, p_f = fisher_exact([[(baixa & q1).sum(), (~baixa & q1).sum()],
                           [(baixa & centro).sum(), (~baixa & centro).sum()]])
    m = smf.ols("eficiencia_custo ~ lz + I(lz**2) + C(mesorregiao)", data=d).fit(cov_type="HC3")
    print(f"\n===== {rotulo} =====")
    print(tab.round(2).to_string())
    print(f"Faixa Baixa, Q1 x centro: Fisher p = {p_f:.4f}")
    print(f"Quadrático com mesorregião: z² = {m.params['I(lz ** 2)']:.4f} (p = {m.pvalues['I(lz ** 2)']:.4f})")

testes(r, "densidade", "Densidade populacional (hab/km²)")
testes(r, "dens_alunos", "Densidade de alunos (matrículas/km²)")

"""**FTL 7: resultado**

A densidade de alunos tem Spearman de 0,976 com a densidade populacional e repete o U (z² = -0,0084, p = 0,002). A densidade populacional continua como medida principal, pois a matrícula municipal depende da municipalização da rede e o modelo já inclui o log da matrícula.
"""

# FTL 8a: Pares de municípios parecidos em densidade e área, com classificação oposta
import numpy as np
import pandas as pd

GRUPOS = {
    "Rural (Q1)": ["Q1 (menos denso)"],
    "Intermediário (Q2 e Q3)": ["Q2", "Q3"],
    "Denso (Q4)": ["Q4 (mais denso)"],
}

def candidatos(grupo, n=3):
    d = ftl[ftl["quartil_densidade"].isin(grupo)]
    alta = d[d["faixa_custo"] == "Alta"]
    baixa = d[d["faixa_custo"] == "Baixa"]
    pares = alta.assign(k=1).merge(baixa.assign(k=1), on="k", suffixes=("_alta", "_baixa"))
    # distância: diferença no log da densidade + diferença no log da área (pesos iguais)
    pares["distancia"] = (np.abs(np.log(pares["densidade_alta"]) - np.log(pares["densidade_baixa"]))
                          + np.abs(np.log(pares["area_km2_alta"]) - np.log(pares["area_km2_baixa"])))
    cols = ["nome_municipio_alta", "densidade_alta", "area_km2_alta", "eficiencia_custo_alta",
            "nome_municipio_baixa", "densidade_baixa", "area_km2_baixa", "eficiencia_custo_baixa", "distancia"]
    return pares.sort_values("distancia")[cols].head(n)

for rotulo, grupo in GRUPOS.items():
    print(f"\n===== {rotulo} =====")
    print(candidatos(grupo).round(2).to_string(index=False))

print(candidatos(["Q3"], n=5).round(2).to_string(index=False))

# FTL 4b: versão final de imagem_municipio, sem pixels vazios (usada no FTL 8b)
def imagem_municipio(nome, resolucao=20):
    cod = ftl.loc[ftl["nome_municipio"] == nome, "codigo_municipio"].iloc[0]
    geom = malha.loc[malha["codigo_municipio"] == cod]
    bbox = geom.to_crs(4326).total_bounds.tolist()

    busca = catalogo.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=PERIODO,
                            query={"eo:cloud_cover": {"lt": MAX_NUVENS}})
    itens = list(busca.items())
    assert itens, f"Nenhuma cena com menos de {MAX_NUVENS}% de nuvens para {nome}."

    ds = stac_load(itens, bands=["B04", "B03", "B02"], bbox=bbox, resolution=resolucao,
                   groupby="solar_day", chunks={})
    ds = ds.where(ds > 0)                                  # 0 = sem dado, fora da mediana
    composto = ds.median(dim="time", skipna=True).compute()

    rgb = np.dstack([composto[b].values for b in ["B04", "B03", "B02"]]).astype(float)
    cobertura = np.isfinite(rgb).all(axis=2).mean()
    rgb = np.nan_to_num(realce(rgb), nan=1.0)              # pixel sem nenhuma cena: branco
    datas = sorted({i.datetime.date() for i in itens})
    print(f"{nome}: {100 * cobertura:.1f}% dos pixels com dado")
    return rgb, composto, geom.to_crs(composto.odc.crs), datas

# FTL 8b: Matriz de pares por satélite (mesma densidade e área, classificação oposta)
# Pré-requisito: FTL 1 (ftl, malha, PASTA) e FTL 4 (imagem_municipio, barra_escala, br)
import matplotlib.pyplot as plt

MATRIZ_PARES = [
    ("Rural", "Guatapará", "Águas de Santa Bárbara"),
    ("Intermediário", "Potirendaba", "Nazaré Paulista"),
    ("Denso", "Campo Limpo Paulista", "Vinhedo"),
]

fig, axes = plt.subplots(3, 2, figsize=(12, 17), dpi=150)
for lin, (rotulo, alta, baixa) in enumerate(MATRIZ_PARES):
    for col, nome in enumerate([alta, baixa]):
        ax = axes[lin, col]
        rgb, comp, contorno, datas = imagem_municipio(nome)
        x, y = comp.x.values, comp.y.values
        ax.imshow(rgb, extent=[x.min(), x.max(), y.min(), y.max()])
        contorno.boundary.plot(ax=ax, color="white", linewidth=1.5)
        barra_escala(ax, x, y, km=5)
        linha = ftl.loc[ftl["nome_municipio"] == nome].iloc[0]
        ax.set_title(f"{nome}\n{linha['area_km2']:.0f} km² | {linha['densidade']:.0f} hab/km² | "
                     f"eficiência de gasto {br(linha['eficiencia_custo'])}", fontsize=10, loc="left")
        ax.axis("off")
        print(f"{nome}: {len(datas)} datas combinadas")
    axes[lin, 0].text(-0.04, 0.5, rotulo, transform=axes[lin, 0].transAxes, rotation=90,
                      ha="right", va="center", fontsize=13, fontweight="bold")

axes[0, 0].text(0.0, 1.22, "Gasta abaixo do esperado", transform=axes[0, 0].transAxes,
                fontsize=12, fontweight="bold", color="#257de0")
axes[0, 1].text(0.0, 1.22, "Gasta acima do esperado", transform=axes[0, 1].transAxes,
                fontsize=12, fontweight="bold", color="#f47230")

fig.text(0.01, 0.005, "Pares com densidade e área semelhantes e classificação de gasto oposta (faixa Alta x faixa Baixa). "
         "Imagem: Copernicus Sentinel-2 L2A, mediana das cenas de jun. a ago. de 2026 com menos de 10% de nuvens, "
         "cor natural. Contorno: malha municipal do IBGE. As escalas variam entre as linhas.",
         fontsize=8, color="#555555", wrap=True)
plt.tight_layout(rect=[0.03, 0.02, 1, 0.97])
plt.savefig(f"{PASTA}/ftl_fig_matriz_pares_satelite.png", dpi=300, bbox_inches="tight")
plt.show()

"""**FTL 8: resultado**

Os pares têm densidade e área parecidas e classificação de gasto oposta. Potirendaba (0,94) concentra a população na sede, e Nazaré Paulista (0,51) tem ocupação espalhada. A densidade média não mostra essa diferença, e a imagem de satélite mostra.
"""

# FTL 9: Largura do HDI 89% da eficiência de gasto por densidade
# Lê o modelo final salvo (nada reestima)
import numpy as np
import pandas as pd
import arviz as az
import statsmodels.formula.api as smf
from scipy.stats import kruskal

idata = az.from_netcdf(f"{PASTA}/idata_custo_pib.nc")
mun = pd.read_csv(f"{PASTA}/mun_custo_pib.csv")          # mesma ordem dos u (R10.1)
ef = np.exp(-idata.posterior["u"])
hdi = az.hdi(ef, hdi_prob=0.89)["u"].values               # (municípios, 2): inferior, superior
assert hdi.shape[0] == len(mun), "A ordem dos municípios não bate com o modelo."

h = pd.DataFrame({"codigo_municipio": mun["codigo_municipio"].values,
                  "hdi_inf": hdi[:, 0], "hdi_sup": hdi[:, 1]})
h["largura_hdi"] = h["hdi_sup"] - h["hdi_inf"]
h = h.merge(ftl[["codigo_municipio", "eficiencia_custo", "quartil_densidade", "z", "mesorregiao"]],
            on="codigo_municipio")

ordem_q = ["Q1 (menos denso)", "Q2", "Q3", "Q4 (mais denso)"]
print("--- Largura do HDI 89% por quartil de densidade ---")
print(h.groupby("quartil_densidade", observed=True)["largura_hdi"]
        .agg(["median", "mean"]).reindex(ordem_q).round(3).to_string())
print(f"Kruskal-Wallis: p = {kruskal(*[g['largura_hdi'] for _, g in h.groupby('quartil_densidade', observed=True)]).pvalue:.4f}")

# A largura depende da própria eficiência? Separar esse efeito da densidade
m = smf.ols("largura_hdi ~ eficiencia_custo + I(eficiencia_custo**2) + z + I(z**2) + C(mesorregiao)",
            data=h).fit(cov_type="HC3")
print("\n--- Largura do HDI controlando o nível de eficiência e a mesorregião ---")
print(m.summary().tables[1].as_text().split("\n")[0:2][0])
for t in ["eficiencia_custo", "z", "I(z ** 2)"]:
    print(f"{t}: coef = {m.params[t]:.4f} | p = {m.pvalues[t]:.4f}")

"""**FTL 9: resultado**

A largura do HDI de 89% não muda entre os quartis de densidade (Kruskal-Wallis p = 0,46). A classificação dos municípios rurais tem a mesma precisão dos demais.
"""

# FTL 10: Parcela da ineficiência atribuída à dispersão (aproximação do FTL 5)
total = ftl["u_hat"].sum()
print(f"Estado: {100 * ftl['penalizacao_u'].sum() / total:.1f}% da ineficiência total vem da dispersão")

parcela = (ftl.groupby("quartil_densidade", observed=True)
              .apply(lambda g: 100 * g["penalizacao_u"].sum() / g["u_hat"].sum())
              .rename("% da ineficiência atribuída à dispersão"))
print(parcela.round(1).to_string())

pontal = ftl[ftl["nome_municipio"].isin(PONTAL)]
print(f"\nPontal: {100 * pontal['penalizacao_u'].sum() / pontal['u_hat'].sum():.1f}%")
print((pontal.assign(pct=100 * pontal["penalizacao_u"] / pontal["u_hat"])
       [["nome_municipio", "u_hat", "penalizacao_u", "pct"]].round(3).to_string(index=False)))

"""**FTL 10: resultado**

A dispersão responde por cerca de 5% da ineficiência estimada no estado e 13% no Q1. O ajuste em duas etapas tende a subestimar esse efeito (Wang e Schmidt, 2002). A reestimação com a dispersão dentro do modelo fica como próximo passo.
"""
