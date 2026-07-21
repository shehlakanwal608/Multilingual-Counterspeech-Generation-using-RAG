# Multilingual Counterspeech Generation using RAG

An AI system that generates factual, respectful counter-narratives to online hate speech in **English, Spanish, Italian, and Basque** — built for the COLING 2025 Shared Task on Multilingual Counterspeech Generation.

Most hate speech response systems only work in English, leaving speakers of other languages largely unprotected. This project builds a Retrieval-Augmented Generation (RAG) pipeline that retrieves real, factual knowledge before generating a response, reducing hallucination and improving the quality of counter-narratives across languages.

## Overview

Given a hate speech input, the system follows two possible paths:

**Baseline path:** Hate speech → Fine-tuned Zephyr-7B → Counter-narrative output

**RAG-enhanced path:** Hate speech → Multilingual sentence encoder → FAISS vector search over Wikipedia (top-5 passages) → Prompt (knowledge + hate speech) → Fine-tuned Zephyr-7B → Fact-grounded counter-narrative output

## Tech Stack

- **Base model:** Zephyr-7B-Beta (`HuggingFaceH4/zephyr-7b-beta`)
- **Fine-tuning:** QLoRA (4-bit quantization) via `peft` and `trl` (SFTTrainer)
- **Retrieval:** FAISS vector search over Wikipedia passages
- **Embeddings:** `intfloat/multilingual-e5-large` (retrieval), `intfloat/multilingual-e5-small` (similarity scoring)
- **Translation (for evaluation display):** Helsinki-NLP `opus-mt-mul-en`
- **Evaluation:** BLEU, ROUGE, BERTScore, semantic similarity, and LLM-as-a-Judge (Llama-3.3-70B via Groq API)
- **Dataset:** [`LanD-FBK/ML_MTCONAN_KN`](https://huggingface.co/datasets/LanD-FBK/ML_MTCONAN_KN) (COLING 2025 Shared Task)

## Dataset

| Detail | Value |
|---|---|
| Size | 2,384 instances (396 train + 100 dev + 100 test per language) |
| Languages | English, Spanish, Italian, Basque |
| Content | Hate speech + counter-narrative pairs with Wikipedia knowledge snippets |

## Results

| Metric | Baseline | RAG | Winner |
|---|---|---|---|
| BLEU | 0.51 | 0.26 | Baseline |
| ROUGE-1 | 7.48 | 7.72 | RAG |
| ROUGE-2 | 0.82 | 0.71 | Baseline |
| ROUGE-L | 5.49 | 4.89 | Baseline |
| Semantic Similarity (avg) | 0.8027 | 0.8068 | RAG |
| BERTScore F1 | 64.65 | 65.37 | RAG |
| LLM Judge Score (/5) | 3.73 | 4.40 | RAG |
| LLM Judge Wins (out of 30) | 6 | 23 | RAG |

The LLM judge (Llama-3.3 via Groq) preferred RAG-generated responses in 23 out of 30 comparisons. RAG scores lower on BLEU/ROUGE because its longer, more detailed responses don't match short reference texts word-for-word — but it wins consistently on every metric that captures actual meaning.

## Limitations

- BLEU/ROUGE are lower for RAG mainly due to response length differences, not quality — a known metric limitation.
- The FAISS knowledge base is mostly English Wikipedia, so non-English queries sometimes retrieve English passages.
- Basque has very limited Wikipedia coverage, weakening retrieval quality for Basque inputs.
- Fine-tuning was done on a modest sample size (1,425 examples), which limits generalization.

## Project Structure

```
├── Final_Ir_SEM.ipynb   # Full pipeline: data prep, fine-tuning, RAG, evaluation
└── README.md
```

Submitted for the Information Retrieval course, BS AI (Section IVA), Air University, Islamabad.

## Running the Notebook

1. **Open the notebook** — Upload `Final_Ir_SEM.ipynb` to Google Colab or Kaggle. A GPU runtime is required (T4 or better recommended); on Colab go to Runtime → Change runtime type → select GPU.
2. **Install dependencies** — Run the first cell. It installs `transformers`, `peft`, `trl`, `datasets`, `bitsandbytes`, `rouge-score`, `nltk`, and other required libraries. The notebook restarts the kernel after this step — this is expected, just continue running from the next cell.
3. **Load the dataset** — The notebook automatically pulls `LanD-FBK/ML_MTCONAN_KN` from Hugging Face. No manual download needed.
4. **Fine-tune the model** — Run the cells that load Zephyr-7B-Beta in 4-bit and train it with QLoRA. This step takes roughly 50–60 minutes on a T4 GPU. The fine-tuned model is saved locally once training completes.
5. **Set up RAG** — Run the cells that install `faiss-cpu`, `wikipedia-api`, and `sentence-transformers`, then build the FAISS index from the Wikipedia topics listed in the notebook. This also takes a couple of minutes to generate embeddings.
6. **Add your Groq API key** — The LLM-as-a-Judge evaluation step uses Llama-3.3-70B via the Groq API. Store your API key as a secret named `GROQ_API_KEY` (Colab: left sidebar → key icon → Secrets; Kaggle: Add-ons → Secrets).
7. **Run evaluation** — Run the remaining cells to generate BLEU, ROUGE, BERTScore, semantic similarity, and LLM-judge comparisons between the baseline and RAG outputs.
8. **Try it yourself** — The final cell opens an interactive input where you can type any hate speech example and see both the baseline and RAG-generated counter-narratives side by side.

## Acknowledgements

- Dataset and shared task by the organizers of the COLING 2025 Multilingual Counterspeech Generation Shared Task.
- Model selection guided by prior research (Zubiaga et al., 2024) identifying Zephyr-7B as a strong performer for this task.