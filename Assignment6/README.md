# NLP Module 6: Transformer Models

Nish M Patel | UIN 01276762

This assignment uses a transformer encoder to classify AG News articles and a
causal transformer decoder to predict the next word in Wikipedia sentences.
Both models are trained from scratch in PyTorch.

## Files

| File | Purpose |
|---|---|
| `task1_encoder.py` | Encoder model, classification training, evaluation, and plots |
| `task2_decoder.py` | Decoder model, next-word training, perplexity, and plots |
| `common.py` | Shared tokenizer, random seeds, JSON saving, and device information |
| `main.py` | Runs the encoder tuning trials, selects the best setting, then trains and evaluates both final models |
| `Module6_Colab.ipynb` | Colab training workflow and recorded experiment results |
| `Report.pdf` | Preprocessing, model settings, measured results, figures, and findings |
| `outputs/` | Learning curves, confusion matrix, task summaries, and tuning comparison |
| `agnews_data/` | Complete AG News CSVs and class names |
| `wiki_data/wikisent2.txt` | The 200,000-line Wikipedia subset used for training |
| `requirements.txt` | Python dependencies |

`common.py` provides the same tokenizer and utility functions to both models.
`main.py` runs the complete experiment, including hyperparameter selection.
Each task file can also be run separately.

## Colab execution in VS Code

1. Installed the official Google Colab extension and its Jupyter dependency in VS Code.
2. Opened `Module6_Colab.ipynb` and selected **Select Kernel > Colab**.
3. Signed in, selected **New Colab Server > GPU > T4 > Latest**, accepted the
   server name, and selected **Python 3 (ipykernel)**.
4. Used **Upload to Colab** in the local Explorer to transfer a compact bundle
   containing the code, both AG News CSVs, and the Wikipedia subset. The notebook
   extracted it into `/content/NLP_Module6/Assignment6`.
5. Confirmed **Tesla T4** and **PyTorch 2.11.0+cu130** in the notebook output.
   Kept the runtime's CUDA-enabled PyTorch and installed the other dependencies.
6. Ran the model checks, four encoder tuning trials, final encoder, and decoder.
   The notebook displayed the training and validation measurements each epoch.
7. Used **File > Save** in VS Code to save the notebook with its displayed output.
8. Opened the **Colab** sidebar, expanded the server and assignment folder, and
   used **Download** to save the results archive locally. Extracted the needed
   files into `Assignment6/outputs/` and checked the metrics and figures.
9. Used **Colab: Remove Server** in the command palette after the results were
   safely saved. The temporary upload bundle and downloaded archive were removed.

## Reproducing the notebook run

1. Open `Module6_Colab.ipynb` and connect to a Colab T4 kernel as above.
2. In VS Code's local Explorer, right-click `Assignment6` and choose
   **Upload to Colab**. The notebook expects the folder at `/content/Assignment6`.
   Keep `main.py`, both task files, `common.py`, `requirements.txt`, `agnews_data`,
   and `wiki_data` together. The folder contains all required inputs.
3. Run the notebook cells in order. They check the GPU, install dependencies,
   run `main.py --require-gpu`, and display the results and figures.
4. Save the notebook with **File > Save**. In the Colab sidebar, expand
   `Assignment6/outputs`, right-click each result or plot, and select **Download**.
   Choose the matching local `outputs/encoder` or `outputs/decoder` folder.
   Save `tuning_results.csv` in the local `outputs` folder.
5. Check the local files before removing the server. Files under the remote
   `/content` folder are temporary. A rerun replaces the results in `outputs/`.

## Run locally

Open a terminal in `Assignment6`. On Windows:

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py
```

On macOS/Linux, activate the environment with `source venv/bin/activate`.
`main.py` uses CUDA when available and otherwise uses the CPU. Add `--require-gpu`
to stop if a CUDA GPU is unavailable. CPU training takes longer.

To run one task, use `python task1_encoder.py` or `python task2_decoder.py`.
These scripts save outputs beside the source file. The combined runner saves
them under `outputs/`. A full rerun also saves checkpoints, vocabularies, and JSON
histories. All required datasets are included.

## Data and settings

| Dataset | Training | Validation | Test |
|---|---|---|---|
| AG News | 107,996 | 12,004 | 7,600 |
| Wikipedia subset | 169,695 | 19,964 | 9,983 |

Both tasks use seed 42 and training-only vocabularies. Identical token sequences
stay together in the news split. Wikipedia sentences are deduplicated before
splitting. The official AG News test file stays outside model selection.

Both models have two layers, four attention heads, 128-dimensional embeddings,
a 256-dimensional feed-forward network, dropout 0.1, and Adam. The selected
encoder uses length 64, batch size 64, and learning rate 0.001. The decoder uses
25 input positions, batch size 64, and learning rate 0.001. Vocabulary limits are
20,000 and 10,000. Each tuning trial has three epochs; the final models allow ten.
Early stopping uses validation accuracy for the encoder and validation loss for
the decoder, with patience 3. Results can vary slightly across library versions
and devices; the supplied outputs record the completed T4 run.

## Recorded findings

| Measure | Test result |
|---|---|
| Encoder accuracy | 92.16% |
| Encoder macro precision | 92.18% |
| Encoder macro recall | 92.16% |
| Encoder macro F1 | 92.14% |
| Decoder cross-entropy | 3.9726 |
| Decoder perplexity | 53.12 |

Sports had the highest class F1. Most topic confusion involved Business and
Sci/Tech. Decoder perplexity improved during training, but generated text still
repeated unknown tokens. The report explains these findings alongside the plots.

