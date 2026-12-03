# MatBench Lite (prototype)

Web app that predicts material properties from a chemical formula and compares
Random Forest, XGBoost and SVR on accuracy and compute cost.

## Run it (Python 3.10 or newer)

    pip install -r requirements.txt
    python train.py     # once; trains models and measures cost
    python app.py       # then open http://127.0.0.1:5000

On macOS or Linux use `python3` if `python` is not found.
macOS only: if XGBoost fails to load, run `brew install libomp`.

## LLM evaluation (Google Colab, free T4 GPU)

1. Open https://colab.research.google.com, new notebook, Runtime > Change runtime type > T4 GPU.
2. Upload matbench-webapp.zip in the Files panel, then run:

        !unzip -o matbench-webapp.zip
        %cd matbench-webapp
        !python llm_run.py fewshot --property band_gap --limit 20
        !python llm_run.py fewshot --property band_gap
        !python llm_run.py finetune --property band_gap
        !zip -r llm_results.zip llm_results

3. Download llm_results.zip, unzip it inside the project folder on your computer,
   and refresh the Compare page.

## LLMs on the Predict page

1. On your computer: `pip install torch transformers`
2. Qwen downloads itself on first use.
3. For T5-small, run in Colab:

        !python llm_run.py finetune --property band_gap
        !zip -r t5_files.zip llm_models llm_results

   Unzip t5_files.zip into the project folder (llm_models and llm_results next to app.py).

## LLM-Prop (our version)

In Colab with a T4 GPU:

        !python llmprop_run.py --property band_gap
        !zip -r llmprop_files.zip llm_models/band_gap_llmprop llm_results/band_gap_llmprop.json

Unzip llmprop_files.zip into the project folder, then restart the app.

## Files

| File | Purpose |
|---|---|
| features.py | Formula parsing and feature calculation |
| train.py | Training, evaluation, resource measurement |
| llm_run.py | LLM evaluation on GPU |
| llmprop_run.py | LLM-Prop style training |
| llm_predict.py | LLM predictions in the web app |
| app.py | Flask web server |
| config.py | Properties, models, values quoted from the paper |
| templates/, static/ | Web pages and styling |
| data/ | Datasets |

## Data

Matbench Materials Project files and Magpie element properties, taken from the
CrabNet repository (https://github.com/anthony-wang/CrabNet, MIT licence).
This is not LLM4Mat-Bench's own data split.

## Limits

Composition only; one run with a fixed seed; no hyperparameter tuning; LLM results
appear only after you run llm_run.py. Timings depend on the computer.
