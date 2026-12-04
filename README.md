# DermXplain

Mobile-first clinical decision support for six Philippine-prevalent skin conditions:
MobileNetV3-Large + on-device Grad-CAM++ + four-tier NTSP-aligned triage, delivered as an offline PWA.

The day-by-day plan, design decisions and dated implementation log live in the
**DermXplain Implementation Log** doc. Keep that doc updated, since it feeds the thesis Methods and Results.

## Layout

```
training/dermxplain_pipeline.py   Kaggle notebook: corpus -> splits -> training -> calibration -> metrics -> TFLite -> Grad-CAM++ IoU -> expert packet
app/src/gradcampp.js              closed-form Grad-CAM++ for the browser (no gradients needed)
app/src/triage.js                 four-tier triage (proposal Table 10), mirrors triage() in the pipeline
app/test/parity.test.mjs          checks JS output against Python output
```

## Running the training on Kaggle

1. Phone-verify your Kaggle account (Settings > Phone verification) so GPUs unlock.
2. Create a new notebook. Set Accelerator to **GPU T4 x1** and turn **Internet on** (needed for the ImageNet weights).
3. Use **Add Input** to attach these datasets. Search each name on Kaggle and pick the copy with the most downloads:
   - ISIC 2019 training set (images + `ISIC_2019_Training_GroundTruth.csv` + metadata)
   - HAM10000 (`skin-cancer-mnist-ham10000`, for `HAM10000_metadata.csv`)
   - HAM10000 lesion segmentation masks (`*_segmentation.png`)
   - DermNet (23 class folders)
   - Fitzpatrick17k (CSV + images)
   - ScabAtlas and SkinDiseaseBD: download from Mendeley Data, then upload each as a private Kaggle dataset
4. Upload `training/dermxplain_pipeline.py` (File > Import Notebook). In the first cell, change the `CFG` paths to the
   `/kaggle/input/...` folder names Kaggle shows in the right-hand panel.
5. **Smoke test first:** set `smoke_test=True` and Run All (about 10 minutes). Check the class-count table it prints.
   The Fitzpatrick17k label matches and DermNet counts should look sensible.
6. Set `smoke_test=False` and click **Save Version > Save & Run All (Commit)**. A committed run keeps going after you close
   the tab, for up to 12 hours. Three seeds take about 5 to 8 hours on a T4.
7. Download `dermxplain_outputs.zip` from the version's Output tab.

### Outputs

| File | Used for |
| --- | --- |
| `class_split_counts.csv`, `manifest.csv` | Dataset composition table (Obj. 1), full provenance |
| `metrics_across_seeds.csv`, `metrics_seed*.json` | Accuracy, P/R/F1 (macro and weighted), AUC, ECE, mean +/- SD, 95% CI (Obj. 4) |
| `confusion_matrix.png` | Results figure |
| `quantization_comparison.csv` | fp32 vs fp16 vs INT8 accuracy, malignant recall, size (Obj. 3) |
| `tflite/dermxplain_int8.tflite`, `model_meta.json` | Model + head weights + temperature for the PWA |
| `gradcampp_iou.csv` | Grad-CAM++ IoU / pointing game vs HAM10000 masks (Obj. 6) |
| `expert_packet/` | 24 cases + rating sheet for the dermatologist review (Obj. 6) |

## Verified so far (Dec 4)

- The full pipeline ran end to end on a synthetic dataset laid out like the real ones (TF 2.22, Keras 3).
- The closed-form Grad-CAM++ matches TensorFlow autodiff Grad-CAM++ to within 1e-6 on all classes.
- JS Grad-CAM++ matches Python to within 3e-7. JS and Python triage agree on 2,000 of 2,000 random cases.

Run the parity test: `node app/test/parity.test.mjs parity.json` (the dump comes from `training` tests).
