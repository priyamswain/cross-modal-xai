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

Demo Video --



https://github.com/user-attachments/assets/dc2dd006-6e4c-4aa6-8ccf-6e979b519b58

model for XAI --

first run this ->  uvicorn app:app --port 8001
then this ->  http://127.0.0.1:8001/



Full source and documentation: https://github.com/priyamswain/cross-modal-xai

Disclaimer: this is a student/portfolio project for demonstrating
explainable-AI and uncertainty-quantification techniques. It is not a
diagnostic device and must not be used for real clinical decisions.
