# Cross-Modal Explainable AI v2

A chest X-ray triage app. An **ensemble** of fine-tuned DenseNet121 models predicts pneumonia and **Grad-CAM** shows where the models looked. The app also:

- extracts **10 image features** and **1,024 deep features**
- runs an **18-condition screen** alongside the pneumonia prediction
- **sends uncertain cases to a radiologist**

The page shows the accuracy actually measured on the 624-image test set, next to Kermany 2018 (92.8%) and Rajaraman 2018 (96.2%).

## What's in the folder

| File | Purpose |
|---|---|
| `backend/app.py` | FastAPI server; it also serves the web page |
| `backend/static/index.html` | The frontend |
| `backend/features.py` | The 10 extracted image features |
| `backend/finetune_v2.py` | Training |
| `backend/ensemble_eval.py` | Honest evaluation of the ensemble |
| `kaggle_train_v2.ipynb` | Training notebook for Kaggle's free GPU |
| `run_mac.sh` | Starts the app on your Mac |

## 1. Train on Kaggle

This uses Kaggle's free GPU and takes about 1.5 hours. Your laptop isn't needed while it runs.

1. On kaggle.com, verify your phone number in **Settings**, so that GPU and Internet are allowed.
2. Go to **Create > New Dataset**, upload `cross-modal-xai-v2.zip`, name it `cross-modal-xai-v2` and click **Create**.
3. Go to **Create > New Notebook**, then **File > Import Notebook**, and upload `kaggle_train_v2.ipynb`.
4. In the right panel:
   - Set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
   - Under **Add Input**, add `chest-xray-pneumonia` (by paultimothymooney) and your `cross-modal-xai-v2` dataset.
   - Remove any older script datasets.
5. Click **Save Version > Save & Run All (Commit)**, with **Always save output** selected.
6. About 1.5 hours later, go to **Code > Your Work**, open the notebook and choose the latest version. The results print at the end. Download `v2_trained.zip` from **Output** into your Mac's Downloads folder.

## 2. Run on your Mac

```bash
cd ~/Downloads/cross-modal-xai-v2
conda activate xai
pip install fastapi "uvicorn[standard]" python-multipart
bash run_mac.sh
```

The first time, `run_mac.sh` unzips `~/Downloads/v2_trained.zip` into `backend/`. It then opens http://127.0.0.1:8002.

## Honest-evaluation rules

- The decision threshold and the uncertainty threshold are chosen on the validation split only.
- The test set (624 images) is used once. Don't retrain or retune to raise the test score.
- The accuracy shown in the app is read from `results/ensemble/metrics.json`, so it's what was actually measured.
