# RAG Local com DeepSeek e Ollama

Aplicação web em [Streamlit](https://streamlit.io/) que permite fazer perguntas sobre o conteúdo de **qualquer documento PDF** usando a técnica de **RAG (Retrieval-Augmented Generation)**, rodando **100% localmente**: o modelo de linguagem é executado via [Ollama](https://ollama.com/) e os embeddings são gerados na própria máquina. Nenhum dado do documento é enviado para serviços externos.

## Como funciona

```
PDF ──► Extração de texto ──► Chunking semântico ──► Embeddings ──► FAISS (em memória)
                                                                         │
Pergunta do usuário ──────────────────────────────► Busca por similaridade (top 2)
                                                                         │
                                         Prompt (contexto + pergunta) ──► DeepSeek-R1 (Ollama) ──► Resposta
```

1. **Upload** – o usuário envia um arquivo PDF pela interface.
2. **Extração** – o texto é lido com `PDFPlumberLoader`.
3. **Chunking semântico** – o `SemanticChunker` divide o texto em trechos com base na similaridade de significado entre as frases (em vez de cortar por número fixo de caracteres).
4. **Embeddings** – cada trecho é convertido em vetor com `HuggingFaceEmbeddings` (modelo padrão `sentence-transformers/all-mpnet-base-v2`).
5. **Banco vetorial** – os vetores são indexados no **FAISS**, em memória.
6. **Recuperação** – a cada pergunta, os 2 trechos mais similares são recuperados.
7. **Geração** – os trechos e a pergunta são enviados ao modelo **`deepseek-r1:1.5b`** via Ollama, com instruções para responder em português do Brasil, de forma concisa e dizendo "Eu não sei" quando a resposta não estiver no contexto.

## Tecnologias

- Python 3.12
- Streamlit (interface)
- LangChain (orquestração do pipeline de RAG)
- Hugging Face / sentence-transformers (embeddings)
- FAISS (banco de dados vetorial)
- Ollama + DeepSeek-R1 1.5B (LLM local)
- pdfplumber (leitura de PDF)

## Pré-requisitos

- **Python 3.12** (com o módulo `venv` para o ambiente virtual)
- **Ollama** instalado e em execução — veja as instruções em <https://ollama.com/download>
- Conexão com a internet **apenas na primeira execução**, para baixar o modelo do Ollama e o modelo de embeddings do Hugging Face (depois ficam em cache local)

## Instalação

### 1. Clone o repositório

```bash
git clone <url-do-repositorio>
cd <pasta-do-repositorio>
```

### 2. Baixe o modelo no Ollama

```bash
ollama pull deepseek-r1:1.5b
```

Confirme que o servidor do Ollama está rodando (por padrão em `http://localhost:11434`):

```bash
ollama list
```

### 3. Crie e ative o ambiente virtual

O ambiente virtual é criado com o **venv**, nativo do Python:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Linux/macOS
.venv\Scripts\activate           # Windows
```

### 4. Instale as dependências

```bash
pip install -r requirements.txt
```

> A instalação inclui o PyTorch, então pode demorar alguns minutos.

## Execução

```bash
streamlit run rag-local.py
```

O Streamlit abrirá a aplicação no navegador (normalmente em <http://localhost:8501>). Então:

1. Faça o upload de um arquivo PDF qualquer.
2. Aguarde o processamento (chunking + embeddings). Na primeira vez, o modelo de embeddings será baixado.
3. Digite sua pergunta sobre o conteúdo do documento e aguarde a resposta.

> **Observação:** o PDF enviado é salvo temporariamente como `arquivo.pdf` na pasta do projeto e é sobrescrito a cada novo upload. Recomenda-se manter `*.pdf` no `.gitignore`.

Para fins de estudo, o script também imprime no terminal os chunks gerados, seus embeddings e a dimensão de cada vetor, além dos logs detalhados (`verbose`) das chains do LangChain.

## Personalização

Alguns pontos fáceis de ajustar em `rag-local.py`:

| O quê | Onde | Padrão |
|---|---|---|
| Modelo de linguagem | `OllamaLLM(model=...)` | `deepseek-r1:1.5b` |
| Quantidade de trechos recuperados | `search_kwargs={"k": ...}` | `2` |
| Modelo de embeddings | `HuggingFaceEmbeddings(model_name=...)` | `all-mpnet-base-v2` |
| Instruções da resposta | variável `prompt` | PT-BR, concisa, 3–4 parágrafos |

Para usar outro modelo do Ollama (ex.: `deepseek-r1:7b`, `llama3.1`), baixe-o com `ollama pull <modelo>` e altere o nome no código.

## Limitações

- O índice vetorial é mantido **em memória** e reconstruído a cada interação; não há persistência entre sessões.
- Um documento por vez.
- O modelo `deepseek-r1:1.5b` é leve, mas pode gerar respostas menos precisas que modelos maiores. Por ser um modelo de raciocínio, a resposta pode incluir o bloco `<think>...</think>`.

## Desativando o ambiente (opcional)

```bash
deactivate
```

Para remover o ambiente virtual por completo, basta apagar a pasta `.venv`:

```bash
rm -rf .venv                     # Linux/macOS
rmdir /s /q .venv                # Windows
```
