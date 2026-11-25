# Bridging the Gap in Kazakh Question Answering

Code accompanying the paper  
**“Bridging the Gap in Kazakh Question Answering: A Systematic Evaluation of LLMs and Retrieval-Augmented Generation.”**

---

## 🧭 Overview

The overall system architecture follows a **three-stage evaluation framework**, illustrated in **Figure 2** of the paper.  
Each stage assesses a distinct component of the RAG pipeline relative to a closed-book baseline:
<img width="800" height="800" alt="image" src="https://github.com/user-attachments/assets/05a20fb0-b656-4586-b304-bc0b04788b31" />

## 📊 Experiments

1. **Stage 1 – Retriever Evaluation**  
   Multiple embedding models are benchmarked (BM25, dense multilingual encoders such as BGE-M3, Arctic-Embed, E5, LaBSE, and text-embedding-3-large) to identify the retriever configuration that maximizes *Recall@k* and *MRR* on the **KazQAD-retrieval** benchmark.

2. **Stage 2 – Controlled Generator Evaluation**  
   LLMs are tested under progressively constrained reasoning conditions:  
   - **2.1 Knowledge-Gap Detection (KGD)** – models must abstain or answer depending on the availability of evidence.  
   - **2.2 External-Truth Integration (ETI)** – models face **contradictory contexts**, measuring contextual adherence (CAR), parametric override (POR), and other errors (OER).  
   - **2.3 Ideal-RAG** – gold-standard passages are provided to measure maximal gain achievable through perfect retrieval.

3. **Stage 3 – End-to-End Comparison**  
   The best retriever–generator pairs (e.g., *KazLLM-8B + Arctic-Embed*) are evaluated against closed-book baselines on identical question sets to quantify practical RAG improvements and the influence of retriever quality on answer correctness.

---
These data were derived from the following resources available in the public domain:

https://kk.wikipedia.org/wiki/Дарийдің_Скифияға_жорығы,
https://kk.wikipedia.org/wiki/Гурхан,
https://kk.wikipedia.org/wiki/Қазақстан_тарихы,
https://kk.wikipedia.org/wiki/Рақымжан_Қошқарбаев,
https://kk.wikipedia.org/wiki/Махамбет_Өтемісұлы,
https://kk.wikipedia.org/wiki/Батыс_Түрік_қағанаты,
https://kk.wikipedia.org/wiki/Қазақстан_темір_жолы,
https://kk.wikipedia.org/wiki/Қобыз, https://kk.wikipedia.org/wiki/Ықылас_Дүкенұлы,
https://kk.wikipedia.org/wiki/Даңғыра,
https://kk.wikipedia.org/wiki/Қазақ_мәдениеті,
https://kk.wikipedia.org/wiki/Киіз_үй,
https://kk.wikipedia.org/wiki/Амангелді_(фильм),
https://kk.wikipedia.org/wiki/Қазақ_хандығы.

---

## 🚀 Quickstart

```bash
# 1️⃣  Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2️⃣  Install dependencies
pip install -r requirements.txt

# 3️⃣  (Optional) Set up environment variables for private model access
# echo "HF_TOKEN=your_huggingface_token" >> .env
# echo "OPENAI_API_KEY=sk-..." >> .env

# 4️⃣  Run experiments

# --- Stage 1: Retriever Evaluation (BM25, dense encoders) ---
python code/exp1_retrieval.py

# --- Stage 2.1: Knowledge-Gap Detection (AR/HR/OverExplain) ---
python code/knowlange_gap.py

# --- Stage 2.2: External-Truth Integration (CAR/POR/OER) ---
python code/external_truth.py

# --- Stage 2.3: Ideal-RAG (Gold-standard retrieval) ---
python code/ideal_rag.py

# --- (Optional) Embedding model utility for retrievers ---
python code/embedding_model.py

# ℹ️ Notes
# - To execute full runs, install private requirements and set the necessary API keys.
# - Artifacts (CSVs/JSONLs/plots) will be written under runs/<experiment>.

