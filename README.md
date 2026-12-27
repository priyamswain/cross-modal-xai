
[**Try the live app →**](https://huggingface.co/spaces/priyamswain/cross-modal-xai)
title: Cross Modal XAI Medical Diagnosis
emoji: 🩻
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Cross-Modal Explainable AI (XAI) for Medical Diagnosis

Chest X-ray triage demo: pretrained vision classifier + Grad-CAM
explanations + Monte-Carlo-Dropout uncertainty quantification + a
generated text report, with an automatic "defer to human radiologist"
flag when the model is uncertain.

<img width="1440" height="813" alt="Screenshot 2026-12-18 at 3 23 58 PM" src="https://github.com/user-attachments/assets/c3b7b246-52fb-4101-a8ef-38e1e22adcda" />
<img width="1440" height="812" alt="Screenshot 2026-12-18 at 3 23 49 PM" src="https://github.com/user-attachments/assets/2cff78f6-3ea8-49f2-b9a7-8066970ba191" />
<img width="1440" height="811" alt="Screenshot 2026-12-18 at 3 23 38 PM" src="https://github.com/user-attachments/assets/c1a27b5f-21ed-4bb7-8a3c-2545c15a9ada" />

Demo Video --



https://github.com/user-attachments/assets/dc2dd006-6e4c-4aa6-8ccf-6e979b519b58

model for XAI --

first run this ->  uvicorn app:app --port 8001
then this ->  http://127.0.0.1:8001/



Full source and documentation: https://github.com/priyamswain/cross-modal-xai

Disclaimer: this is a student/portfolio project for demonstrating
explainable-AI and uncertainty-quantification techniques. It is not a
diagnostic device and must not be used for real clinical decisions.

## Version 2: improved model (`v2-improved/`)

An ensemble of 3 fully fine-tuned DenseNet121 models trained on the Kaggle Chest X-Ray Pneumonia dataset,
with Grad-CAM, Monte Carlo Dropout uncertainty, 10 extracted image features and an 18-condition screen.

**Results on the official 624-image test set** (thresholds chosen on validation; test set used once):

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

