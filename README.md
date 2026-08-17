# BIODEG SCANNER
### Biodegradable vs Non-Biodegradable Image Classifier
---

## SETUP

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Organise your dataset
```
dataset/
  bio_deg/
    banana.jpg
    leaf.jpg
    ...
  non_bio/
    bottle.jpg
    can.jpg
    ...
```

### 3. Train the model (run once)
```bash
python train_model.py
```
Produces `biodeg_model.h5` in the same folder.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

---

## FILE STRUCTURE
```
biodeg_classifier/
  app.py            ← Streamlit frontend
  train_model.py    ← Training script
  biodeg_model.h5   ← Generated after training
  requirements.txt
  README.md
  dataset/
    bio_deg/
    non_bio/
```

---

## NOTES
- Model backbone: **MobileNetV2** (ImageNet pretrained)
- Input size: **224 × 224 px**
- Training uses **transfer learning** + optional fine-tuning
- Best model is auto-saved by `ModelCheckpoint`
