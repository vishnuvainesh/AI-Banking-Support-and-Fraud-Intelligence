# AI Banking Support & Fraud Intelligence

An AI-powered academic banking support prototype that combines natural language processing, hybrid retrieval-augmented generation (RAG), transaction fraud detection and a local language model in a Streamlit dashboard.

> **Academic demonstration · Local deployment · Fictional data only**  
> This system provides assistance and recommendations. It cannot access live bank accounts, confirm financial outcomes or perform banking operations.

## Features

- **Banking assistant:** Classifies customer queries, identifies more specific banking problems and provides action-oriented guidance.
- **Policy-grounded answers:** Uses semantic and lexical retrieval to locate relevant demonstration policy evidence and display source citations.
- **Transaction fraud assessment:** Evaluates fictional transactions with a trained Gradient Boosting classifier and a configurable decision threshold.
- **Risk and emotion analysis:** Identifies urgency, customer emotions and recommended customer/staff actions.
- **Conversational context:** Retains relevant details within a temporary conversation, including transaction amount and currency, while distinguishing hypothetical concerns from reported incidents.
- **Local AI:** Uses Qwen for optional evidence selection and response processing; direct extraction and controlled fallback remain available when the LLM is offline.
- **Dashboard and analytics:** Provides an AI assistant, fraud assessment, conversation history and operational statistics through Streamlit.

## System architecture

```mermaid
flowchart TD
    U[Customer query] --> UI[Streamlit dashboard]
    UI --> C[Banking chatbot]
    C --> I[MPNet + Linear SVM intent classification]
    C --> E[RoBERTa emotion analysis]
    C --> R[Risk and urgency assessment]
    C --> M[Temporary conversational memory]
    I --> H[Hybrid knowledge routing]
    M --> H
    R --> H
    H --> A[Action knowledge]
    H --> P[FAISS + BM25 policy retrieval]
    P --> Q[Optional Qwen evidence selection]
    P --> X[Direct policy extraction]
    Q --> V[Evidence and response validation]
    X --> V
    A --> V
    E --> O[Integrated response and recommendations]
    R --> O
    V --> O
    UI --> T[Optional fictional transaction input]
    T --> F[Gradient Boosting fraud model]
    F --> O
    O --> DB[(SQLite)]
    O --> UI
    DB --> D[History and analytics]
```

The shared MPNet embedding instance reduces duplicate model loading. Security-related requests can receive immediate guidance without requiring a generative model. Missing or uncertain evidence triggers a controlled response instead of a guaranteed answer.

## Technology stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Intent classification | all-mpnet-base-v2 + Linear SVM |
| Emotion analysis | RoBERTa GoEmotions (SamLowe/roberta-base-go_emotions) |
| Fraud detection | Scikit-learn Gradient Boosting Classifier |
| Semantic search | FAISS IndexFlatIP, normalized 768-dimensional embeddings |
| Hybrid retrieval | Semantic similarity + BM25 lexical scoring |
| Local LLM | Qwen 2.5 1.5B Instruct, Q4_K_M GGUF |
| Inference server | llama.cpp |
| Database | SQLite |
| Dashboard | Streamlit |
| Data processing | Pandas, NumPy |
| Development | Jupyter Notebook, VS Code |

## Dataset and knowledge base

| Resource | Size / scope |
|---|---|
| Synthetic customer support tickets | 200 records |
| Synthetic transaction data | 2,000 records |
| Banking intent categories | Fraud/Unauthorized, Account Access, KYC and Loan |
| Problem sub-intents | 50 |
| Expanded semantic query references | 115 |
| Demonstration policy documents | Fraud handling, KYC, loan processing and refund/dispute |
| Original policy chunks | 32 |
| Historical case vectors | 66 |
| Reviewed customer-facing semantic policy vectors | 89 |

The original and subsection-level FAISS indexes are retained separately. Policy documents are fictional demonstration resources, not verified current banking regulations.

## Project structure

```text
AI-Banking-Support-and-Fraud-Intelligence/
├── .streamlit/
├── dashboard/
│   └── app.py
├── data/
│   └── before/
├── data_processed/
├── database/
│   ├── schema.sql
│   └── indexes.sql
├── models/
│   ├── fraud_detection/
│   ├── intent_classification/
│   ├── sentiment_analysis/
│   ├── response_generation/
│   └── risk_assessment/
├── notebooks/
├── reports/
│   └── model_evaluation/
├── scripts/
│   └── final_chatbot_evaluation.py
├── src/
│   ├── chatbot/
│   ├── database/
│   ├── intent_classification/
│   ├── rag/
│   ├── response_generation/
│   ├── risk_assessment/
│   └── sentiment_analysis/
├── vector_store/
│   ├── faiss_index/
│   └── semantic_policy_index/
└── README.md
```

## Installation and local execution

The verified development environment was Windows, Python 3.13.15, an NVIDIA RTX 2050 (4 GB VRAM) and approximately 8 GB RAM. Use the original trained artifacts and a compatible Python environment for reproducibility.

### 1. Clone the repository

The current intent-classifier module uses the original Windows project path. Clone to that location if it is empty, or use the existing working installation. For another directory, update the hardcoded project path in `src/intent_classification/intent_predictor.py` and any other environment-specific paths before running.

```powershell
git clone https://github.com/vishnuvainesh/AI-Banking-Support-and-Fraud-Intelligence.git D:\Project5_GUVI
cd D:\Project5_GUVI
```

### 2. Prepare dependencies

Install compatible versions of the application dependencies in your chosen environment:

```powershell
python -m pip install streamlit pandas numpy scikit-learn joblib torch transformers sentence-transformers faiss-cpu requests
```

The saved fraud classifier records scikit-learn 1.9.1 in its metadata. Match the original model serialization environment when loading the trained artifacts. CUDA-enabled PyTorch is required to reproduce the original GPU configuration; CPU operation may be slower. A fully pinned dependency lockfile has not yet been verified on a fresh machine.

### 3. Restore large model weights

The following weights are intentionally excluded from normal Git uploads. Restore the original compatible model files at these paths:

| Required file | Purpose |
|---|---|
| `models/intent_classification/mpnet_embedding_model/model.safetensors` | MPNet shared encoder |
| `models/sentiment_analysis/model.safetensors` | RoBERTa GoEmotions |
| `models/response_generation/qwen2.5-1.5b-instruct-q4_k_m.gguf` | Optional local LLM |

Lightweight trained classifiers, tokenizers, configuration files and FAISS indexes are included in the repository. The llama.cpp server executable is also excluded and must be installed separately if LLM inference is required.

### 4. Initialize the SQLite database

For a new installation without an existing database, run from the project root:

```powershell
python -c "import sqlite3; from pathlib import Path; c=sqlite3.connect('database/banking_intelligence.db'); c.executescript(Path('database/schema.sql').read_text(encoding='utf-8-sig')); c.executescript(Path('database/indexes.sql').read_text(encoding='utf-8-sig')); c.close()"
```

The SQLite database and its journal files are excluded from Git. The schema contains six relational tables for sessions, interactions, transaction assessments, recommendations, sources and feedback.

### 5. Start the local LLM (optional)

In a separate PowerShell terminal, with the compatible llama.cpp binary installed at the original location:

```powershell
cd D:\Project5_GUVI\tools\llama_cpp

.\llama-server.exe `
    -m "D:\Project5_GUVI\models\response_generation\qwen2.5-1.5b-instruct-q4_k_m.gguf" `
    --n-gpu-layers 99 `
    --ctx-size 4096 `
    --batch-size 128 `
    --ubatch-size 128 `
    --threads 6 `
    --parallel 1 `
    --host 127.0.0.1 `
    --port 8080
```

Keep the inference server bound to localhost. The tested dashboard can operate without the server, although some policy queries may receive fallback responses.

### 6. Launch Streamlit

Open another terminal in the project root:

```powershell
cd D:\Project5_GUVI
python -m streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501) when prompted.

## Evaluation results

### Individual models

The transaction classifier was evaluated on a 400-record held-out split of the synthetic transaction dataset.

| Gradient Boosting metric | Result |
|---|---:|
| Accuracy | 96.50% |
| Precision | 97.30% |
| Recall | 73.47% |
| F1-score | 83.72% |
| ROC-AUC | 0.9502 |

Decision threshold: **0.95**. The input features are transaction amount (INR), hour of day and day of week. The separate amount-based reference rule uses ₹15,000; neither rule nor model score establishes actual fraud. The synthetic amount rule outperformed the trained classifier in its evaluation.

The MPNet + Linear SVM intent classifier achieved **96.36% five-fold cross-validation accuracy** and **100% accuracy on a small 14-query independent test set**. These results do not establish real-world generalization. Emotion analysis used a pretrained model with preliminary functional testing rather than a newly trained classifier.

### Integrated chatbot: LLM OFF vs LLM ON

The same 50 development evaluation questions and identical chatbot code were used in both modes.

| Metric | LLM OFF | LLM ON |
|---|---:|---:|
| Execution success | 100% | 100% |
| Strict response accuracy (AI-assisted review) | 34% | 38% |
| Weighted correctness (AI-assisted review) | 40% | 44% |
| Fallback rate | 18% | 14% |
| Expected source retrieval hit rate | 54.84% | 54.84% |
| Expected source citation hit rate | 19.35% | 25.81% |
| Context-state checks | 4/4 | 4/4 |
| Mean response time | 0.4477 s | 0.2139 s |

Qwen enabled correct policy extraction for two additional questions. The lower measured latency with the server online partly reflects avoided connection failures in offline mode, not inherently faster language-model inference.

The test questions use fresh wording against known demonstration topics and are not an independent external benchmark. The response accuracy scores above are AI-assisted assessments against expected answers, not independent human ratings; the raw automatic metrics in the repository do not themselves measure factual accuracy.

See the [evaluation reports](reports/model_evaluation/) and [evaluation script](scripts/final_chatbot_evaluation.py).

To repeat the automatic comparison, stop Streamlit to conserve memory and run each command with its corresponding local server state:

```powershell
python scripts/final_chatbot_evaluation.py --mode off
python scripts/final_chatbot_evaluation.py --mode on
```

## Limitations and responsible use

- The system uses synthetic data, fictional policies and limited evaluation datasets.
- Unfamiliar phrasing and weak evidence routing can produce irrelevant or incomplete responses.
- Fraud scores are not calibrated probabilities and cannot confirm transaction legitimacy.
- Customer-reported unauthorized activity requires appropriate protective guidance independently of the amount or model score.
- No access to real banking records, no automatic transactions, refunds, card blocking or complaint submissions.
- Human review is required. Do not enter account numbers, card numbers, passwords, OTPs or other sensitive information.
- Fresh-machine installation and independent real-world performance have not been validated.

Future work includes improved semantic routing, broader verified policy coverage, independent human evaluation, fraud model calibration and stronger privacy and security testing.

## Author

**Vishnupriyan V**  
Academic AI & Machine Learning Project

[GitHub profile](https://github.com/vishnuvainesh)

---

*Developed as an academic demonstration of intelligent banking support, retrieval-augmented generation and machine learning-based fraud intelligence.*

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![RAG](https://img.shields.io/badge/Hybrid-RAG-059669)
![FAISS](https://img.shields.io/badge/Vector_Search-FAISS-2563EB)
![Qwen](https://img.shields.io/badge/Qwen-2.5-7C3AED)
![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white)
![Local AI](https://img.shields.io/badge/Deployment-Local_AI-111827)