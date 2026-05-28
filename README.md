# Aplicação de Redes Neurais Artificiais na Detecção de Transações Fraudulentas com Cartão de Crédito

Este projeto implementa uma aplicação em Python com Rede Neural Artificial do tipo MLP para detectar transações fraudulentas com cartão de crédito.

## Objetivo

Desenvolver uma aplicação baseada em Rede Neural Artificial capaz de identificar possíveis transações fraudulentas utilizando dados históricos de operações financeiras.

## Dataset

Use o dataset `creditcard.csv`, normalmente obtido no Kaggle.

Após baixar o arquivo, coloque-o na pasta:

```text
data/creditcard.csv
```

## Estrutura do projeto

```text
projeto_fraude_cartao_rna/
│
├── data/
│   └── coloque_aqui_o_creditcard.csv
│
├── outputs/
│   └── resultados serão salvos aqui
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── evaluation.py
│   └── experiments.py
│
├── main.py
├── notebook_fraude_cartao.ipynb
├── requirements.txt
└── README.md
```

## Instalação

No terminal, dentro da pasta do projeto:

```bash
pip install -r requirements.txt
```

## Execução pelo terminal

```bash
python main.py
```

## Execução pelo Jupyter

Abra o arquivo:

```text
notebook_fraude_cartao.ipynb
```

Execute as células em sequência.

## O que o programa faz

- carrega o dataset;
- analisa valores ausentes;
- verifica o desbalanceamento das classes;
- normaliza os atributos;
- separa treino e teste;
- aplica SMOTE;
- cria diferentes arquiteturas de Rede Neural MLP;
- treina os modelos;
- usa EarlyStopping;
- calcula acurácia, precisão, recall e F1-score;
- gera matriz de confusão;
- salva gráficos e resultados na pasta `outputs`.

## Métricas avaliadas

- Acurácia;
- Precisão;
- Recall;
- F1-score;
- Matriz de Confusão;
- Erro mínimo de validação.

## Observação importante

Em problemas de fraude, a acurácia sozinha pode enganar, pois o dataset é muito desbalanceado. Por isso, o Recall e o F1-score são métricas muito importantes.
