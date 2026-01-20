# Bangla Voice Clone System (Khalid Farhan)

## 🎯 Goal

**Input**: Bangla Text  
**Output**: Audio in Khalid Farhan's voice

## ✅ Final Working Solution

We successfully used the **RVC WebUI (Pogs Cafe)** on Kaggle to train the model.

### 📁 Key Files

| File | Usage |
|------|-------|
| `KHALID_FARHAN_VOICE_CLONE.ipynb` | **Master Notebook** (Training + TTS + Inference) |
| `walkthrough.md` | Detailed step-by-step guide of what we did |
| `EASY_METHOD.md` | Simplified guide for using the notebook |
| `khalid-farhan.mp4` | Original training data |

## 🚀 How to Use (Inference)

Since you have already trained the model (`G_*.pth`), you don't need to train again!

1. **Open `KHALID_FARHAN_VOICE_CLONE.ipynb` on Kaggle**
2. **Run Cells 1-4** (Install & Start WebUI)
3. **Upload your Model**:
   - Put your `G_40.pth` (or latest `.pth`) into `rvc-webui/weights` folder.
4. **Open WebUI Link**:
   - Go to **Inference Tab**.
   - **Refresh** Model List -> Select `khalid_farhan`.
   - **Upload Audio** (Use Cell 6 to generate Bangla TTS from text).
   - **Convert** & Download!

## 🛠️ Advanced

- If you want to refine the voice, you can resume training from your checkpoints.
- Use `parler-tts` (Cell 6) to generate high-quality base Bangla audio for conversion.
