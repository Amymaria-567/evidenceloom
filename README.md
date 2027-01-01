# EvidenceLoom

Verified multi-agent research. To change the name, edit `app_name`
in `research_platform/config.py`.

A multi-agent research platform that answers a question with a cited report. Every sentence can be
traced to the exact sentence, table row or figure caption behind it. It runs on your own computer with a free local
language model. Free online models can be added with a key, and nothing paid is used.

## Start it

Double-click `Start platform.bat`. The page opens in your browser. Or, in PowerShell from this folder:

```powershell
.\.venv\Scripts\python.exe -m research_platform.server
```

Then open http://127.0.0.1:8000. For a single question in the terminal:

```powershell
.\.venv\Scripts\python.exe -m research_platform.orchestrator "Does coffee reduce the risk of type 2 diabetes?"
```

Add `--no-llm` to run without the language model. Reports then quote sources word for word.

## How it works

**Quick** (the default) gives a short answer in about a minute. **Deep** writes a full report and takes
10 minutes or more.

1. **Planning agent** picks the subject area and, in Deep mode, splits the question into sub-questions.
2. **Search agents** query journals, Wikipedia and web pages in parallel, with IEEE, ACM, arXiv, Europe PMC
   or news where the subject calls for them. They pick the most relevant sentences and table rows. Each claim
   keeps the exact sentence, or the table, row and columns, that it came from.
3. **Verification agent** pairs similar claims from independent sources using BERT-type sentence
   embeddings, then uses a natural language inference (NLI) model to decide whether each pair
   agrees or conflicts. Embeddings alone are not enough, because opposite statements about the
   same thing also score as similar. For a question that can be answered with yes or no, a conflict means
   that one source says yes and another says no, so each claim is also compared with the question itself.
4. **Orchestrator** searches once more for any sub-question with too little evidence, no
   agreement between sources, or a conflict.
5. **Synthesis agent** writes the report from the claims.
6. **Citation agent** removes sentences with no valid citation. A sentence that its evidence does not support is
   reworded once, and left out if it still fails. If nothing is left, the answer quotes the closest source.
   Then the agent numbers the references.

All agents share one research graph (`research_platform/graph.py`), which the web page draws.

## Free online language models (optional)

EvidenceLoom picks a model for each question from its wording:

| Question | First choice |
| --- | --- |
| Might be personal: uses a word such as I or my, or holds an email address or a long number | The local model, and nothing goes to an online model |
| Programming or mathematics | Qwen on Groq |
| Short factual question, such as who, when or how many (Quick mode) | The small gpt-oss model on Groq |
| Everything else, and every other Deep report | The large gpt-oss model on Groq |

If the first choice is busy or at its limit, the other online models follow in the order below, and then the local model.
Each report says which model wrote it and why it was picked. These are fixed rules that were not measured, and they can
miss a personal question, for example one that names another person. To keep every question on the local model, remove the
key files.

To use online models, create a free key and paste it, alone, into its file in the
`evidenceloom-keys` folder of your user folder. Refresh the page afterwards.

| Service | Where to get a key | File |
| --- | --- | --- |
| Groq | https://console.groq.com/keys | `groq.txt` |
| Google Gemini | https://aistudio.google.com/apikey | `gemini.txt` |
| OpenRouter | https://openrouter.ai/settings/keys | `openrouter.txt` |

- An online model receives your question and the quoted source text. Don't include private details. When a free limit is reached, the local model writes the answer.
- Groq says it does not normally keep what you send. On the free tier, Google may use what you send to improve its
  products, and people may read it. OpenRouter passes it to other companies, and some of those may train on it.
- Stay on the free plans and add no payment card. With a card on the account, the same key can cost money.
- Free limits are small and change. The model names are in `research_platform/online.py`.
- Each report names the model that wrote it. The evaluation always uses the local model.

## Set up on another computer

1. Install Python 3.13, then run `py -3.13 -m venv .venv` and
   `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.
2. Create `research-platform-models` in your user folder. Put
   [Qwen3-4B-Q4_K_M.gguf](https://huggingface.co/Qwen/Qwen3-4B-GGUF) in it, and unpack a Windows CPU
   build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) into a `llama` folder inside it.
3. The two BERT-type models download from Hugging Face the first time they are used.

Settings are in `research_platform/config.py` and can be changed through a `.env` file.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest tests
```

```powershell
.\.venv\Scripts\python.exe -m evaluation.verification
```

```powershell
.\.venv\Scripts\python.exe -m evaluation.end_to_end --n 20
```

The second comparison uses 40 other questions, and also switches off one part of the platform at a time:

```powershell
.\.venv\Scripts\python.exe -m evaluation.improved
```

A person labels pairs of statements at `http://127.0.0.1:8000/label` while the platform runs. Afterwards this
compares the contradiction check with the labels:

```powershell
.\.venv\Scripts\python.exe -m evaluation.labelled_pairs score
```

Results are written to `evaluation/results`. The comparison and verification scripts need the SciFact, PubMedQA and
BoolQ test sets in `evaluation/datasets`. Download them once with:

```powershell
.\.venv\Scripts\python.exe -m evaluation.get_datasets
```

## Limits

- It reads the abstracts of papers, not their full text. Deep mode also reads the tables and figure captions of
  a few open-access papers. Publisher sites are never opened, and references link to them.
- Charts are not read, only their captions. Tables published as pictures are not read either.
- Without a key, OpenAlex allows about 100 searches a day. After that, papers come from Crossref, which often has
  no abstract. A free OpenAlex key, saved in `data/openalex_key.txt`, raises the limit.
- The web search is small and free, so it can miss good pages, and the answer is then weak. Look for "weak support".
- One question runs at a time. A waiting question shows what is running, and either can be stopped.
- 0 contradictions means that none were found among the claims of that report, not that all sources agree.
- Agreement between sources is not proof. Two sources can repeat the same mistake.
