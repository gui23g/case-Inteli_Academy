# 🚀 VC & Startup Research Pipeline

Pipeline automatizado para pesquisa de Venture Capitals e suas startups investidas usando inteligência artificial.

## 📋 Sobre o Projeto

Sistema que utiliza CrewAI e Perplexity API para automatizar a coleta de dados sobre:
- Top Venture Capitals do mercado
- Startups investidas por cada VC
- Informações detalhadas (investimento, fundadores, rodadas, etc.)

O pipeline evita duplicatas automaticamente e mantém uma base de dados incremental.

## 📊 Dados Coletados

| Campo | Descrição |
|-------|-----------|
| `Name` | Nome da startup |
| `Website` | Site oficial |
| `Industry` | Setor/indústria |
| `Year_Founded` | Ano de fundação |
| `Investment_Amount` | Valor investido |
| `Funding_Round` | Rodada (Seed, Series A, etc.) |
| `Investment_Date` | Data do investimento |
| `Investing_VC` | Nome do VC investidor |
| `Description` | Descrição da empresa |
| `Founder_LinkedIn` | LinkedIn do fundador |

## 🛠️ Instalação

```bash
# Instalar dependências
pip install -U langchain_openai
pip install crewai
pip install 'crewai[tools]'
pip install pandas openai
```

## 🚀 Como Executar

### 1. Configure a API Key
```bash
export PERPLEXITY_API_KEY='sua_chave_aqui'
```

### 2. Execute o pipeline
```bash
python pipeline.py
```

### Alternativa: Usar como módulo
```python
from pipeline import VCStartupPipeline

pipeline = VCStartupPipeline(api_key='sua_chave')
df = pipeline.run()
```

### No Google Colab
```python
from google.colab import userdata
from pipeline import VCStartupPipeline

api_key = userdata.get('key')
pipeline = VCStartupPipeline(api_key=api_key)
df = pipeline.run()
```

## 📂 Arquivos Gerados

- `startups_dataset.csv` - Base de dados com todas as startups
- `pipeline.log` - Logs detalhados da execução

---

**Desenvolvido para o Case Nvidia - Inteli Academy**