# Bengali Medical-Admission MCQ Generator — QLoRA Fine-Tuning of Qwen3-8B

This is the AI model component of **AdmitIQ**, a team exam-practice platform for medical-admission students. It fine-tunes **Qwen3-8B** with **QLoRA** (4-bit) on a single free Google Colab **T4 GPU** so it can write Bengali multiple-choice questions for medical-admission biology, grounded in textbook passages.

Everything lives in one notebook: [`bengali_mcq_qlora_finetuning.ipynb`](bengali_mcq_qlora_finetuning.ipynb).

## What the notebook does

1. **Extracts the textbook** — reads a 499-page Bengali biology textbook PDF with `pypdf` (about 1.2M characters).
2. **Cleans the question bank** — keeps only MCQs with four options and a valid answer key, and removes duplicates (682 rows → **615 usable unique MCQs**).
3. **Builds retrieval-augmented training prompts** — splits the textbook into 2,422 overlapping chunks and uses TF-IDF (character n-grams) to attach the most relevant passage to each question.
4. **Fine-tunes the model** — QLoRA on Qwen3-8B (settings below).
5. **Parses and validates generated output** — a parser checks that each question has a stem, four distinct options and exactly one correct answer, and rejects malformed output.
6. **Saves the adapter** to Google Drive.
7. **Optional: serves the model and generates retake questions** — a FastAPI endpoint (`POST /retest`) exposed through a Cloudflare tunnel, described below.

## Retake-question endpoint (optional, bottom of the notebook)

The last cells load the saved adapter and serve it, so a separate web app (AdmitIQ) can request retake questions for questions a student answered wrongly. For each wrong question the endpoint:

- takes the original question, the student's wrong option, the options they confused and a note about the mistake;
- finds the matching textbook passage and asks the model for a harder "trap" question on the same concept, with the same correct answer;
- samples several candidates and rejects any that copy the original question, change the correct answer, or leave out the student's wrong option.

The prompt and checks are written in the notebook; the model itself is not retrained for this.

## Training setup

| Item | Value |
|---|---|
| Base model | Qwen/Qwen3-8B |
| Method | QLoRA — 4-bit NF4, double quantisation, fp16 compute |
| LoRA | rank 16, alpha 32, dropout 0.05, on all attention and MLP projections |
| Data | 615 cleaned MCQs; 442 kept after dropping examples over 1,024 tokens |
| Split | 419 train / 23 validation |
| Epochs / LR | 3 epochs, 1e-4, cosine schedule, 8 warm-up steps |
| Batch | 1 per step × 8 gradient accumulation |
| Optimiser | paged AdamW 8-bit, gradient checkpointing |
| Hardware | Google Colab T4 (about 15 GB) |

The trained adapter and checkpoints were saved to Google Drive.

## Libraries

PyTorch, Hugging Face Transformers, PEFT, TRL, bitsandbytes, Datasets, scikit-learn, pypdf, pandas.

## Not included in this repo

- The textbook PDF and the question CSV (third-party material).
- The trained adapter weights (about 175 MB) and training checkpoints.

To reproduce, put your own CSV (`question, option_a–d, answer_key, topic`) and textbook PDF in a Drive folder named `admitiq_qwen3`, then run the notebook top to bottom on a T4 runtime.

## Limitations

- The dataset is small (a few hundred examples), so generated questions can be wrong or have weak distractors and should be reviewed by a person before real use.
- There is no formal accuracy benchmark yet — only a validation split and manual checks of sample outputs.
- A large share of examples was dropped for length, so a longer context limit or shorter retrieved passages could use more of the data.

## My role

AdmitIQ was a group project. I built the whole model part shown here: data preparation, fine-tuning, the retake-question logic and the serving endpoint. The rest of the platform (the web app) was built by my teammates. I developed this with AI coding assistants (Claude) and reviewed and ran the code myself.

## Author

Fouzia Afrin — Software Engineering undergraduate, Daffodil International University.
