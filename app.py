import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


st.set_page_config(
    page_title="Dashboard de Eficiência Energética",
    page_icon="⚡",
    layout="wide"
)


st.title("⚡ Dashboard de Eficiência Energética")

st.markdown(
    """
    Este dashboard utiliza técnicas de **Machine Learning**
    para analisar características de edifícios e prever a
    **Cooling Load (carga de resfriamento)**.
    """
)


@st.cache_data
def carregar_dados():

    dataset = fetch_ucirepo(id=242)

    X = dataset.data.features
    y = dataset.data.targets

    df = pd.concat([X, y], axis=1)

    return df


df = carregar_dados()


nomes_variaveis = {
    "X1": "Compacidade relativa",
    "X2": "Área da superfície",
    "X3": "Área das paredes",
    "X4": "Área do telhado",
    "X5": "Altura total",
    "X6": "Orientação",
    "X7": "Área envidraçada",
    "X8": "Distribuição da área envidraçada"
}


st.header("📋 Visão geral da base de dados")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Registros",
        df.shape[0]
    )

with col2:
    st.metric(
        "Variáveis",
        df.shape[1]
    )

with col3:
    st.metric(
        "Entradas",
        8
    )

with col4:
    st.metric(
        "Dados ausentes",
        int(df.isnull().sum().sum())
    )


st.subheader("🔍 Primeiros registros")

st.dataframe(
    df.head(10),
    use_container_width=True
)


with st.expander("📊 Visualizar estatísticas descritivas"):

    st.dataframe(
        df.describe(),
        use_container_width=True
    )


st.header("📈 Análise exploratória")


st.subheader("Distribuição da Cooling Load")

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    df["Y2"],
    bins=25,
    kde=True,
    ax=ax
)

ax.set_xlabel("Cooling Load")
ax.set_ylabel("Frequência")
ax.set_title("Distribuição da carga de resfriamento")

st.pyplot(fig)

plt.close(fig)


st.subheader("🔥 Correlação entre as variáveis")

fig, ax = plt.subplots(figsize=(11, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    fmt=".2f",
    cmap="viridis",
    ax=ax
)

ax.set_title("Matriz de correlação")

st.pyplot(fig)

plt.close(fig)


X = df.drop(
    columns=["Y1", "Y2"]
)

y = df["Y2"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


modelos = {

    "Regressão Linear":
        Pipeline([
            ("padronizacao", StandardScaler()),
            ("modelo", LinearRegression())
        ]),

    "Árvore de Decisão":
        DecisionTreeRegressor(
            max_depth=6,
            random_state=42
        ),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )
}


@st.cache_resource
def treinar_modelos(X_train, X_test, y_train, y_test):

    modelos_treinados = {}

    resultados = []

    for nome, modelo in modelos.items():

        modelo.fit(
            X_train,
            y_train
        )

        previsoes = modelo.predict(
            X_test
        )

        r2 = r2_score(
            y_test,
            previsoes
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                previsoes
            )
        )

        mae = mean_absolute_error(
            y_test,
            previsoes
        )

        resultados.append({
            "Modelo": nome,
            "R²": r2,
            "RMSE": rmse,
            "MAE": mae
        })

        modelos_treinados[nome] = modelo

    resultado_df = pd.DataFrame(
        resultados
    )

    return modelos_treinados, resultado_df


modelos_treinados, resultados = treinar_modelos(
    X_train,
    X_test,
    y_train,
    y_test
)


st.header("🤖 Avaliação dos modelos")

resultados = resultados.sort_values(
    by="R²",
    ascending=False
)

st.dataframe(
    resultados.style.format({
        "R²": "{:.4f}",
        "RMSE": "{:.4f}",
        "MAE": "{:.4f}"
    }),
    use_container_width=True
)


melhor_nome = resultados.iloc[0]["Modelo"]

melhor_modelo = modelos_treinados[
    melhor_nome
]

melhor_r2 = resultados.iloc[0]["R²"]

st.success(
    f"🏆 Melhor modelo: **{melhor_nome}** | R² = {melhor_r2:.4f}"
)


with st.expander("❓ O que significam as métricas?"):

    st.markdown(
        """
        **R²:** indica o quanto o modelo consegue explicar
        a variação dos dados. Quanto mais próximo de 1,
        melhor.

        **MAE:** representa o erro médio absoluto das previsões.
        Quanto menor, melhor.

        **RMSE:** mede o tamanho médio dos erros, dando maior
        importância para erros grandes. Quanto menor, melhor.
        """
    )


st.subheader("🎯 Valores reais x valores previstos")

previsoes_teste = melhor_modelo.predict(
    X_test
)

fig, ax = plt.subplots(figsize=(7, 6))

ax.scatter(
    y_test,
    previsoes_teste,
    alpha=0.7
)

valor_minimo = min(
    y_test.min(),
    previsoes_teste.min()
)

valor_maximo = max(
    y_test.max(),
    previsoes_teste.max()
)

ax.plot(
    [valor_minimo, valor_maximo],
    [valor_minimo, valor_maximo],
    linestyle="--"
)

ax.set_xlabel(
    "Cooling Load real"
)

ax.set_ylabel(
    "Cooling Load prevista"
)

ax.set_title(
    f"Desempenho do modelo {melhor_nome}"
)

st.pyplot(fig)

plt.close(fig)


if hasattr(
    melhor_modelo,
    "feature_importances_"
):

    st.subheader(
        "🌳 Importância das características"
    )

    importancia = pd.Series(
        melhor_modelo.feature_importances_,
        index=[
            nomes_variaveis.get(
                coluna,
                coluna
            )
            for coluna in X.columns
        ]
    )

    importancia = importancia.sort_values()

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    importancia.plot.barh(
        ax=ax
    )

    ax.set_xlabel(
        "Importância"
    )

    ax.set_title(
        f"Características mais importantes - {melhor_nome}"
    )

    st.pyplot(fig)

    plt.close(fig)


st.sidebar.header(
    "🔮 Realizar nova previsão"
)

st.sidebar.markdown(
    """
    Informe as características do edifício
    para estimar sua carga de resfriamento.
    """
)


entrada = {}


for coluna in X.columns:

    nome_exibicao = nomes_variaveis.get(
        coluna,
        coluna
    )

    entrada[coluna] = st.sidebar.number_input(
        nome_exibicao,
        min_value=float(
            X[coluna].min()
        ),
        max_value=float(
            X[coluna].max()
        ),
        value=float(
            X[coluna].median()
        ),
        step=0.01
    )


if st.sidebar.button(
    "⚡ Calcular previsão",
    type="primary",
    use_container_width=True
):

    entrada_df = pd.DataFrame(
        [entrada]
    )

    previsao = melhor_modelo.predict(
        entrada_df
    )

    st.sidebar.success(
        f"Cooling Load prevista: {previsao[0]:.2f}"
    )


st.divider()

st.caption(
    "Dashboard desenvolvido utilizando Python, Streamlit e Scikit-learn."
)