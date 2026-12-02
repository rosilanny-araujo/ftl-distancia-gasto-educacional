# A distância que parece ineficiência

**Dados de satélite na avaliação do gasto educacional paulista**

Projeto final do Future Tech Leaders Brasil, Space Tech Bootcamp 2026.
Autora: Rosilanny Carvalho Araujo.

<p align="center">
  <a href="https://rosilanny-araujo.github.io/ftl-distancia-gasto-educacional/">
    <img src="capa.jpg" alt="Imagem Sentinel-2 de Marabá Paulista. Clique para abrir a página do projeto" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://rosilanny-araujo.github.io/ftl-distancia-gasto-educacional/"><img src="https://img.shields.io/badge/P%C3%A1gina%20do%20projeto-abrir-4617DE?style=for-the-badge" alt="Página do projeto"></a>
  <a href="proposta.pdf"><img src="https://img.shields.io/badge/Proposta-PDF-0F4761?style=for-the-badge" alt="Proposta"></a>
  <a href="apresentacao.pdf"><img src="https://img.shields.io/badge/Apresenta%C3%A7%C3%A3o-PDF-0F4761?style=for-the-badge" alt="Apresentação"></a>
</p>

> **Página do projeto:** https://rosilanny-araujo.github.io/ftl-distancia-gasto-educacional/

## Pergunta

A fronteira de gasto confunde dispersão territorial com ineficiência?

A avaliação de eficiência do gasto por aluno na rede municipal de Ensino Fundamental I (anos iniciais, 1º ao 5º ano) de 606 municípios paulistas usa uma fronteira estocástica bayesiana hierárquica, com os ciclos de 2023 e 2025. O diagnóstico espacial dessa fronteira mostra um agrupamento de municípios com gasto acima do esperado no Pontal do Paranapanema, uma região extensa e rural. Nenhuma variável de contexto do modelo mede como a população se distribui no território. Assim, o modelo pode registrar como ineficiência o custo de transporte escolar e de escolas pequenas.

## Resultados preliminares

A densidade demográfica já indica esse efeito:

- Municípios do quartil menos denso apresentam o dobro da chance de ter gasto acima do esperado (19,1% contra 10,6%; Fisher p = 0,019) e metade da chance de ter gasto abaixo do esperado (11,8% contra 21,5%; p = 0,014).
- O padrão se mantém dentro das mesorregiões (p = 0,002) e não aparece na eficiência de Ideb (p = 0,13): a dispersão aumenta o gasto, mas não piora o resultado.
- A precisão da classificação não muda com a densidade (largura do HDI de 89%: Kruskal-Wallis p = 0,46).
- Nos municípios menos densos, cerca de 13% da ineficiência estimada corresponde ao custo da dispersão (5% no estado). A estimativa vem de um ajuste em duas etapas, que tende a subestimar o efeito.

![Eficiência de gasto por densidade demográfica](eficiencia_por_densidade.png)

As imagens de satélite mostram essa diferença. Potirendaba e Nazaré Paulista têm a mesma densidade e a mesma área, mas a ocupação concentrada na sede do primeiro contrasta com a ocupação espalhada do segundo, e as eficiências de gasto são 0,94 e 0,51.

![Pares de municípios por satélite](satelite_pares.jpg)

## Próximos passos

1. Métrica de fragmentação urbana por município (fração urbanizada e número de manchas urbanas), a partir do MapBiomas.
2. Localização das escolas (rural ou urbana, do Censo Escolar) como variável de contexto.
3. Reestimação da fronteira de gasto com essas medidas e comparação das classificações.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `proposta.pdf` | Proposta do projeto |
| `apresentacao.pdf` | Apresentação |
| `index.html`, `capa.jpg` | Página do projeto (GitHub Pages) |
| `ftl_colab.py` | Seção FTL do notebook do Colab (etapas FTL 1 a FTL 10) |
| `eficiencia_por_densidade.png` | Gráfico da eficiência de gasto por quartil de densidade |
| `lisa_fronteiras.png` | Mapa LISA da fronteira de gasto |
| `satelite_marabapaulista_vinhedo.jpg`, `satelite_pares.jpg` | Imagens Sentinel-2 |

## Como reproduzir

O código roda no Google Colab, na ordem das etapas FTL 1 a FTL 10 de `ftl_colab.py`.

1. Instale os pacotes extras: `pip install pystac-client planetary-computer odc-stac`.
2. Monte o Google Drive e ajuste a variável `PASTA` para a pasta com os resultados do modelo de gasto.
3. Envie a base `base_unica_consolidada_v6.csv` para a sessão do Colab.

As entradas do código são resultados do modelo final da dissertação de mestrado da autora (MECAI, ICMC/USP) e não estão publicadas neste repositório. A malha municipal vem da API de malhas do IBGE, e as imagens Sentinel-2 L2A vêm do catálogo STAC do Microsoft Planetary Computer, ambos de acesso aberto.

## Dados

| Dado | Fonte |
|---|---|
| Eficiência de gasto, faixas e LISA | Modelo final da dissertação (INEP, Finbra/Tesouro Nacional, IBGE) |
| População e malha municipal | IBGE |
| Imagens Sentinel-2 L2A | Copernicus, pelo catálogo STAC do Microsoft Planetary Computer |
| Cobertura e uso do solo | MapBiomas (próximo passo) |

## Referências

- GREENE, W. Reconsidering heterogeneity in panel data estimators of the stochastic frontier model. *Journal of Econometrics*, v. 126, n. 2, p. 269–303, 2005.
- HENDERSON, J. V.; STOREYGARD, A.; WEIL, D. N. Measuring economic growth from outer space. *American Economic Review*, v. 102, n. 2, p. 994–1028, 2012.
- JEAN, N. et al. Combining satellite imagery and machine learning to predict poverty. *Science*, v. 353, n. 6301, p. 790–794, 2016.
- SOUZA, C. M. et al. Reconstructing three decades of land use and land cover changes in Brazilian biomes with Landsat archive and Earth Engine. *Remote Sensing*, v. 12, n. 17, 2735, 2020.
