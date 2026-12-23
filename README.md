---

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

| Metric | Value |
|---|---|
| Accuracy | 87.5% |
| AUROC | 0.973 |
| Sensitivity | 99.7% |
| Specificity | 67.1% |
| F1 score | 90.9% |
| Safety rule | 16% sent to a radiologist; accuracy on kept cases 94.3% |

Run it: see `v2-improved/README.md` (start with `bash run_mac.sh`).
