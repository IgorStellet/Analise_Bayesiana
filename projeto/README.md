# A persistência da não Gaussianidade - Fisher e DALI

---------------------------------------------------
Tema do Projeto: Higher-Order Fisher Matrix (DALI)
Autor: Igor Stellet 
Matéria: Estatística Bayesiana, CBPF, 2026/2
---------------------------------------------------

Neste projeto, estudamos como DALI estende a aproximação de Fisher, quais não gaussianidades consegue descrever e quando aumentar a ordem melhora a inferência ou deixa de compensar pelo custo computacional. O título é inspirado em *A Persistência da Memória*, de Salvador Dalí.

O [notebook principal](projeto_dali.ipynb) reúne as hipóteses, deduções, aplicações, resultados e referências. Este README apresenta a organização dos arquivos e como executar o projeto.

![Capa do projeto](figuras/bloco_05/capa_oficina_dali.png)

Figura desenvolvida ao longo do projeto! 


## Instalação e execução

A partir da raiz do repositório, em Linux, macOS ou WSL, com Python 3.10 ou superior:

```bash
bash projeto/instalar.sh
source .venv/bin/activate
python -m jupyterlab
```

Abra `projeto/projeto_dali.ipynb` e selecione **Análise Bayesiana (.venv)**. O instalador cria ou reaproveita a `.venv` da raiz, instala os requisitos do projeto e confere seus imports. Para instalar também listas, slides e práticas, use `bash instalar.sh` na raiz. Para Windows sem WSL, siga o [README central](../README.md#windows-sem-wsl).

Mantenha as pastas `src/` e `data/` junto do notebook. Os blocos observacionais usam as cópias locais dos dados e documentam sua procedência. As cadeias, malhas e medições de tempo são executadas no próprio notebook; o tempo necessário depende da configuração e da máquina.

## Percurso do notebook

| Bloco | Conteúdo |
|---|---|
| **0** | Método de Fisher, exemplo e aplicação. Introdução a modelos aproximativos. |
| **1** | Método de DALI, teoria, exemplos e falhas do método. |
| **2** | Aplicação: Método de DALI com dados de supernovas, reproduzindo artigo. |
| **3** | Aplicação: Juntando dados de supernovas com BAO. |
| **4** | Custos computacionais do método. |
| **5** | Oficinal visual (inspirado nos quadros de DALI). |
| **--** | Referências. |

## Arquivos e pastas

| Caminho | Função |
|---|---|
| [`projeto_dali.ipynb`](projeto_dali.ipynb) | Documento científico principal. |
| [`src/`](src/) | Funções reutilizáveis, documentadas no código e explicadas no notebook. |
| [`tests/`](tests/) | Testes matemáticos e numéricos dos módulos. |
| [`data/union21/`](data/union21/README.md) | Dados de supernovas, covariâncias e procedência. |
| [`data/boss_dr12/`](data/boss_dr12/README.md) | Medidas BAO, covariância e procedência. |
| [`figuras/`](figuras/) | Figuras, versões vetoriais e oficina visual em HTML. |
| [`tabelas/`](tabelas/) | Resultados, amostras e registros de configuração das análises. |
| [`requirements.txt`](requirements.txt), [`instalar.sh`](instalar.sh) e [`verificar_ambiente.py`](verificar_ambiente.py) | Instalação e conferência do ambiente. |

Os módulos de `src/` estão divididos por finalidade:

| Módulo | Conteúdo |
|---|---|
| [`dali.py`](src/dali.py) | Expansões, informação de Fisher, malhas, marginais e métricas básicas. |
| [`lista3.py`](src/lista3.py) | Modelo e comparações da questão da Lista 3. |
| [`supernovas.py`](src/supernovas.py) | Distâncias cosmológicas, calibração e análise de supernovas. |
| [`bao.py`](src/bao.py) | Observáveis BAO e combinação com supernovas. |
| [`amostragem.py`](src/amostragem.py) | Amostragem e diagnósticos das cadeias. |
| [`oficina.py`](src/oficina.py) | Modelos e expansões da oficina visual. |
| [`eficiencia.py`](src/eficiencia.py) | Precisão, cronômetros e MCMC com aceitação em duas etapas. |

## Verificação e testes

Para repetir a conferência dos imports ou executar os testes científicos, a partir da raiz:

```bash
.venv/bin/python projeto/verificar_ambiente.py
.venv/bin/python -m unittest discover -s projeto/tests -v
```

A [oficina visual em HTML](figuras/bloco_05/oficina_visual.html) pode ser abertamente direta do nevagador ao baixar o projeto. As referências utilizadas estão todas ao final do notebook principal.

Caso ainda tenha dúvidas sobre como escolher uma prior, siga essa ideia:
![Tirinha](figuras/referencias/good_science.png)
