import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# EDA -- Manutenção Prescritiva (banner.csv)

Processo Seletivo 02198/2026 -- Desenvolvedor Full Stack Pleno (IA e Python) -- SENAI/SC

Objetivo desta notebook: entender os dados antes de desenhar o pipeline (motor de
similaridade + RAG). Três perguntas guiam a análise:

1. O que realmente tem na coluna `fault` (o enunciado descreve 5 estados
   operacionais + "os demais rótulos são problemas" -- os dados reais são mais
   confusos que isso)?
2. As features de sensor têm redundância que precise ser tratada antes de
   calcular distância (k-NN)?
3. O quão bem um evento "novo" consegue ser reconhecido pelo seu vizinho mais
   próximo -- e onde isso falha?
""")

code("""import sys, os
sys.path.insert(0, os.getcwd())
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.data_processing import load_dataset, get_fault_events, get_operational_events, FEATURE_COLUMNS
from src.fault_taxonomy import classify_fault, DOCUMENTED_FAULT_FAMILIES, UNDOCUMENTED_FAULT_FAMILIES

pd.set_option("display.max_rows", 60)
plt.rcParams["figure.figsize"] = (9, 4)

df = load_dataset("data/banner.csv")
print(df.shape)
df.head(3)
""")

md("""## 1. Visão geral

166.796 linhas, 26 colunas brutas. Sem nulos em nenhuma coluna (checado abaixo).""")

code("""print(df.isnull().sum().sum(), "valores nulos no total")
df.dtypes
""")

md("""## 2. A coluna `fault` bruta tem 151 valores distintos

O enunciado descreve 5 estados operacionais ("normal", "baseline", "teste",
"acelerando", "motor_desligado") e diz que "os demais rótulos devem ser
identificados como problemas". Na prática, cada evento carrega metadados de
bancada colados no nome: posição do sensor (`_pos_2`), tipo de acelerômetro
(`_adxl_0/1`), condição de carga (`_carga`), lote do experimento (`_novo`,
`_antigo`, `_2`, `_3`...), além de erros de digitação
(`dedesbalanceado_adxl_1`, `cockecocked_adxl_0`, `mortor_desligado_novo`).

`src/fault_taxonomy.py` normaliza isso em duas colunas: `fault_category`
(estado_operacional | falha) e `fault_family` (tipo canônico). Validado
abaixo: 100% dos 151 rótulos brutos caem em uma família conhecida.""")

code("""print("valores distintos brutos:", df["fault"].nunique())
print()
print("cobertura da taxonomia:")
print(df["fault_category"].value_counts())
print()
n_nao_mapeado = (df["fault_category"] == "NAO_MAPEADO").sum()
print(f"registros NAO_MAPEADO: {n_nao_mapeado} (deve ser 0)")
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4))

df["fault_category"].value_counts().plot(kind="bar", ax=axes[0], color=["#1F4E5F", "#C0504D"])
axes[0].set_title("Estado operacional x Falha real")
axes[0].tick_params(axis="x", rotation=0)

fam_counts = df[df.fault_category == "falha"]["fault_family"].value_counts()
colors = ["#1F4E5F" if f in DOCUMENTED_FAULT_FAMILIES else "#C0504D" for f in fam_counts.index]
fam_counts.plot(kind="bar", ax=axes[1], color=colors)
axes[1].set_title("Famílias de falha (azul = tem documento, vermelho = NÃO tem)")
axes[1].tick_params(axis="x", rotation=75)

plt.tight_layout()
plt.savefig("eda_fault_families.png", dpi=110)
plt.show()
""")

md("""**Achado central para o RAG**: três famílias de falha real, nada pequenas,
não têm nenhum documento entre os 6 fornecidos -- `eccentric_rotor` (~16,5 mil
linhas), `ventoinha` (~12,3 mil) e `falta_fase` (~800, provavelmente uma falha
elétrica de fase, não mecânica). São exatamente os casos que o sistema
**precisa recusar** em vez de inventar uma instrução -- não é um cenário raro
de teste, é ~18% do dataset de falhas.""")

code("""falhas = get_fault_events(df)
cobertura = falhas["fault_family"].isin(DOCUMENTED_FAULT_FAMILIES).mean()
print(f"{cobertura:.1%} das linhas de falha têm família documentada")
print()
print("sem documento:")
print(falhas[~falhas.fault_family.isin(DOCUMENTED_FAULT_FAMILIES)]["fault_family"].value_counts())
""")

md("""## 3. Redundância de unidades nas features de sensor

Várias colunas são a mesma medida em duas unidades (`*_in_s` vs `*_mm_s`,
`temperature_f` vs `temperature_c`). Se as duas entrarem juntas no cálculo de
distância do k-NN, esse sinal pesa em dobro por acidente. Checando a
correlação:""")

code("""pares = [
    ("z_rms_velocity_in_s", "z_rms_velocity_mm_s"),
    ("temperature_f", "temperature_c"),
    ("z_peak_velocity_in_s", "z_peak_velocity_mm_s"),
]
for a, b in pares:
    print(f"corr({a}, {b}) = {df[a].corr(df[b]):.6f}")
print()
print("Decisão: manter só a unidade SI (mm/s, °C) como feature -- ver FEATURE_COLUMNS em src/data_processing.py")
print(FEATURE_COLUMNS)
""")

md("""## 4. Duas "campanhas" de coleta com separabilidade diferente

Ao testar o motor de similaridade (Seção 5), um evento real de `cocked_rotor`
(id 36491, ids baixos, ~abril/2026) foi classificado pelo k-NN como
`desalinhado` -- não por bug, mas porque a vizinhança dele realmente é mista
mesmo variando k de 3 a 31 (ver `tests/test_scenarios.py`, "CASO EXTRA"). Já
eventos de `cocked_rotor` em ids mais altos (>100000, ~junho/2026) são
classificados corretamente com confiança de até 0.8.

Isso sugere pelo menos duas campanhas de coleta com qualidade/separabilidade
diferente -- coerente com os sufixos `_novo`/`_antigo` encontrados nos rótulos
brutos (Seção 2). Registrado aqui como limitação conhecida: o ideal seria
investigar se a campanha antiga tem uma condição de teste (ex. rpm, tipo de
acelerômetro) que degrada a separação entre cocked_rotor e desalinhado, e
decidir se ela deve continuar no treino do motor de similaridade.""")

code("""amostra_antiga = df[(df.fault == "cocked_rotor") & (df.id < 40000)]
amostra_nova = df[(df.fault == "cocked_rotor") & (df.id > 100000)]
print("lote antigo: rpm únicos =", sorted(amostra_antiga['rpm'].unique())[:5], " n =", len(amostra_antiga))
print("lote novo:   rpm únicos =", sorted(amostra_nova['rpm'].unique())[:5], " n =", len(amostra_nova))
""")

md("""## 5. Teste rápido do motor de similaridade

Validação end-to-end fica em `tests/test_scenarios.py` (3 cenários obrigatórios
+ 1 caso extra). Aqui só um teste pontual pra fechar a EDA com o pipeline
"tocando" nos dados de verdade.""")

code("""from src.similarity_engine import SimilarityEngine

engine = SimilarityEngine().fit(falhas)
evento_teste = df[df["fault"] == "cocked_rotor"].iloc[-1].to_dict()
resultado = engine.analyze_event(evento_teste)
print("tipo_defeito:", resultado["tipo_defeito"], "| confiança:", resultado["confianca_vizinhanca"])
print("ocorrências no histórico:", resultado["quantidade_ocorrencias_historico_total"])
""")

md("""## 6. Conclusões pra o resto do pipeline

- Motor de similaridade treina só em `get_fault_events(df)` -- estados
  operacionais nunca entram como "caso histórico de defeito" (Seção 2).
- Features usam só a unidade SI, sem duplicidade (Seção 3).
- RAG precisa recusar explicitamente `eccentric_rotor`, `ventoinha` e
  `falta_fase` -- não é edge case, é ~18% das falhas reais (Seção 2).
- k-NN não é perfeito: existe pelo menos 1 região do dataset (lote antigo,
  ids baixos) onde a confiança cai bastante -- ver Seção 4. Próximo passo
  natural, se sobrar tempo: ponderar o voto dos vizinhos pelo inverso da
  distância em vez de voto majoritário simples, e investigar a causa da
  diferença entre lotes.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}

with open("notebooks/01_eda.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("notebook escrito")
