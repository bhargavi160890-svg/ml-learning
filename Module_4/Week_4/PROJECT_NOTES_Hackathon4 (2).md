# Hackathon 4 — Face Similarity, Face Recognition & Expression Recognition
## Project notes: what we built, what we changed, what went wrong, how we fixed it

> Purpose of this document: understand every change well enough to **explain it to mentors/reviewers**.
> Each section: *What* → *Why* → *How* → *Result*. A short Q&A for the review is at the end.

---

## 1. Big picture

### 1.1 The 4 stages

| Stage | Task | Model(s) | Status |
|---|---|---|---|
| 1 | Train a Siamese network on AT&T faces | Siamese CNN (contrastive loss) | Done (v2, memory-light) |
| 2 | Deploy **Face Similarity** | Siamese → Euclidean distance | Live on Render |
| 3 | **Face Recognition** on "team" data | Fine-tuned Siamese (embeddings) + SVM classifier | Live (LFW stand-in team) |
| 4 | **Expression Recognition** (7 classes) | Own CNN `facExpRec` (v2 baseline, live) or ResNet18 `facExpRec` (v3, Colab — deployment-ready) | Live (v2); v3 ready to deploy |

### 1.2 One app, three model files

| UI task | Uses | File | Size | Stored on |
|---|---|---|---|---|
| Face Similarity | Siamese | `siamese_model.t7` | ~5 MB | HuggingFace Hub `UBHT/face-siamese` |
| Face Recognition | **Same** Siamese + classifier | `siamese_model.t7` + `face_classifier.sav` | ~5 MB + few KB | HuggingFace Hub |
| Expression Recognition | Expression CNN | `expression_model.t7` | ~9.4 MB (v2) / 22.4 MB (v3 ResNet18) | HuggingFace Hub |

The Siamese model is **shared** by tasks 1 and 2 and loaded **once** → less memory.

### 1.3 Deployment architecture

```
Google Colab (T4 GPU)          HuggingFace Hub (model repo)        GitHub repo (code)
  train + save models  ----->   UBHT/face-siamese                  face-app/ (Dockerfile, app/)
                                  siamese_model.t7                        |
                                  face_classifier.sav                     | git push
                                  expression_model.t7                     v
                                        |                          Render (Docker build)
                                        +--- wget at BUILD time --->  image with models
                                                                          |
                                                                   FastAPI/Uvicorn app (port $PORT)
```

**Plan we followed (Docker is mandatory):**
1. Local Docker → verify the app works (with `--memory=512m` to simulate Render)
2. Render → main deployment (Docker from GitHub)
3. Local Docker + ngrok → demo backup
4. AWS learning account → fallback

**Why not HuggingFace Spaces?** Docker Spaces are **paid** on our account (only Gradio + ZeroGPU was free), and the instructions say Docker is mandatory. Render builds the *same* Dockerfile from GitHub for free.

---

## 2. File-by-file code changes

### 2.1 `face_recognition_model.py` (Siamese architecture)

| Change | Why |
|---|---|
| Added `SiameseNetwork` = **exact** copy of the training class (layer names `cnn1`, `fc1`) | `load_state_dict` matches weights by layer **name + position**; any difference → "missing/unexpected keys" error |
| Added `nn.MaxPool2d(2)` after conv block 2 and 3 (v2) | Image 100×100 → 50×50 → 25×25 before the big Linear layer (see §4) |
| `fc1` first layer `Linear(8*100*100, 500)` → `Linear(8*25*25, 500)` | 40M weights → 2.5M weights; model **160 MB → ~5 MB** |
| `forward(input1, input2=None)` + `forward_once(x)` | One image → embedding (Stage 3 classifier); two images → pair (similarity) |
| Alias `Siamese = SiameseNetwork` | Template uses the name `Siamese`; both names work |

### 2.2 `face_recognition.py` (similarity + recognition)

| Change | Why |
|---|---|
| `get_similarity()` returns **Euclidean distance** between the two embeddings | Same measure as the contrastive loss used in training (low = same person, high = different) |
| Face-not-found fallback checked **per image** with `isinstance(..., Image.Image)` | Template replaced **both** images if only one failed detection, and `PIL_image == 0` is an unreliable check |
| `_load_siamese()` cache → model loaded **once**, not per request | Saves memory and time (was reloading 160 MB each request) |
| Memory-light loading (meta device, mmap, assign, float(), int8 quantization) | Fixed "Ran out of memory" on Render (see §4) |
| `torch.set_num_threads(1)` | Fewer thread buffers on a small instance |
| Removed `matplotlib` import | Not used on server; saves ~20–40 MB RAM |
| `get_face_class()`: face crop → `trnscm` → `forward_once` → classifier → class name | Stage 3 recognition |
| `_load_classifier()` reads `{'classifier', 'classes'}` from `face_classifier.sav` | Class names travel **inside** the model file → swapping LFW stand-ins for real team photos needs **no code change** |

### 2.3 `exp_recognition_model.py` (expression architecture)

| Change | Why |
|---|---|
| `facExpRec(num_classes, widths, drops, head_drop)` — configurable CNN: conv blocks (2×Conv3×3+BN+ReLU, MaxPool, Dropout) + global average pooling + 1 Linear | Same class as notebook; widths/dropout are read from the model file so code and weights always match |
| `facExpRec(..., backbone='resnet18' / 'mobilenet_v2')` branch — layers `net` (backbone, built with `weights=None`) + `head` (Dropout + Linear) | Loads the **Colab v3** model (`Hackathon4b_Expression_Recognition_v3`) with the **same layer names**; no ImageNet download on the server (our weights overwrite them) |
| `to_gray3`, `SquarePad`, `make_backbone_transform(img_size, mean, std)` | Copy of the v3 Colab evaluation transform: grayscale → 3 channels → square-pad with mean colour → resize 96 → ImageNet normalisation |
| `make_transform(img_size)` = grayscale → resize → tensor | Exactly the notebook's evaluation transform; size (64) is read from the model file |
| `trnscm` default changed 48 → 64 | Template fallback only, kept consistent |
| `build_tl_model()` + `make_tl_transform()` (EfficientNet/MobileNet) | **Optional** v3 transfer learning; only used if the model file contains `'arch'`. Not deployed now |

### 2.4 `exp_recognition.py` (expression prediction)

| Change | Why |
|---|---|
| `_load_expression_model()` cache (load once) | Memory/time |
| Rebuilds network from checkpoint: `config` with `widths` (v2 CNN), `config` with `backbone` (v3 Colab ResNet18), or `arch` (experiments EfficientNet) | No hard-coded architecture → v2 and v3 files both load; switching models = only replace `expression_model.t7` |
| v3 files: backbone transform + **TTA on by default** | v3 test accuracy was measured with hflip TTA, so the server does the same |
| Transform from checkpoint `img_size` | Training and serving always use the same input size |
| Optional TTA (image + mirrored image) if checkpoint says `tta=True` | Same as Colab evaluation (off for v2) |
| Face-not-found fallback via `isinstance` | Same fix as face_recognition.py |
| Removed `matplotlib` import | RAM |

### 2.5 `main.py` (FastAPI app)

| Change | Why |
|---|---|
| `Image.open(...).convert('RGB')` instead of `reshape(h, w, 3)` | Template **crashed** on PNG (4 channels) and grayscale (1 channel) uploads |
| Port from `$PORT` env var (default 8001) | Render/AWS assign the port; local Docker uses 8001 |
| `read_upload()` helper for all 3 endpoints (no `content_type` check, PIL validation, safe file name, saved as JPEG) | Fixed 500 error when uploads were not tagged as `image/*`; friendly message for unreadable images |

### 2.6 `Dockerfile`

| Change | Why |
|---|---|
| Base `python:3.11-slim-bookworm`; removed g++, graphviz, openmpi, hdf5 | Smaller image, faster builds; only `libglib2.0-0` needed for OpenCV-headless |
| `ARG HF_MODEL_BASE` + download loop for 3 model files (skips files not uploaded yet) | Models live on HuggingFace (GitHub 100 MB limit); build continues before Stage 4 exists |
| `ARG MODEL_VERSION` (v1, v2, v3 …) | Changing it **busts the Docker cache** → Render downloads fresh models after an upload |
| `ENV PORT=8001` | Default port |
| `ENV MALLOC_ARENA_MAX=2`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` | Less memory fragmentation / thread memory (see §4) |

### 2.7 `requirements.txt`

| Change | Why |
|---|---|
| `--extra-index-url https://download.pytorch.org/whl/cpu` + `torch==2.3.1+cpu`, `torchvision==0.18.1+cpu` | CPU wheels ~200 MB instead of ~2.5 GB CUDA build |
| torch 2.1 → **2.3.1** | Colab saves with **numpy 2.x**; torch 2.1 only works with numpy 1.x |
| `numpy==2.4.6`, `scikit-learn==1.6.1`, `joblib==1.6.0` = **exact Colab versions** | `face_classifier.sav` is a **pickle** → only loads reliably with the same library versions |
| pandas 2.3.3, matplotlib 3.9.2, opencv-headless 4.10, Pillow 10.4 | Versions that support numpy 2.x |

### 2.8 Render environment variables

| Variable | Value | Purpose |
|---|---|---|
| `HF_MODEL_BASE` | `https://huggingface.co/UBHT/face-siamese/resolve/main` | Where the build downloads models |
| `MODEL_VERSION` | `v3` (current) | Bump after each model upload |
| `PORT` | `8001` | App port |
| (removed) `SIAMESE_URL` | — | Replaced by `HF_MODEL_BASE` |

`.gitignore`: `siamese_model.t7`, `face_classifier.sav`, `expression_model.t7`, `__pycache__/` → models never go to GitHub.

---

## 3. Notebook changes

### 3.1 Notebook 4a — Stages 1–3 (`Hackathon4a_Face_Similarity_and_Recognition`)

**Stage 1 (given code, 2 changes):**
- Cell 29: MaxPool added after conv blocks 2 & 3, `fc1` input `8*25*25` (memory option 4)
- Cell 39: save weights as **float16** (half the file size) — integer buffers (BatchNorm counters) kept as-is

Result: loss 1.5 → ~0.02; test pairs: same person ~0.17, different 2.0–2.5 → good separation.

**Stage 3 (new cells, learning-style with markdown before each code cell):**

| Step | What | Why |
|---|---|---|
| A | Print numpy/sklearn/joblib versions | Copy into requirements.txt (pickle compatibility) |
| A | LFW people saved as folders `captured_face_images/LFW1..5` | Team not available → **stand-in team** in the exact webcam-capture folder format |
| A | ~50 more LFW people → `lfw_finetune/`, 10 → `lfw_holdout/` | Extra people for fine-tuning; unseen people for honest evaluation |
| B | Fine-tune Siamese on AT&T + LFW + team (lr 1e-4, 30 epochs) | Fix **domain gap**: AT&T = clean lab photos, real photos scored only ~0.7 for different people |
| B | Evaluate before/after on **unseen** people: same/different distance + verification accuracy; keep **best** checkpoint | Evidence, not just loss |
| C | Embeddings extracted with the **same CPU + int8** model as the server | Classifier sees the same numbers in Colab and on Render |
| C | SVM vs KNN, 5-fold CV on train, 80/20 held-out test | Choose model on train data only |
| C | Save `{'classifier', 'classes'}` with joblib | Class names inside the file |

Stage 3 results (unseen people):

| Metric | Before FT | After FT |
|---|---|---|
| Same-person distance | 1.003 | 0.813 |
| Different-person distance | 1.930 | 2.171 |
| Verification accuracy | 71.6% | 77.4% |
| Gap (diff − same) | 0.93 | 1.36 (+46%) |

Classifier: **SVM 72.7% test** (CV 70.9%), KNN 68.2%. Limitation: embedding has only **5 numbers**, LFW is hard (real-world variation), 20 photos/person.

### 3.2 Notebook 4b — Stage 4 (`Hackathon4b_Expression_Recognition`) — v2 baseline

| Cell(s) | Content |
|---|---|
| 13 | Theory: design choices |
| 14 | Auto-find train/test folders, image-size check, transforms |
| 15–16 | 90/10 train/val split (seed 42) + given test folder; class counts |
| 17 | Batch of 10 images |
| 18–19 | `facExpRec` (widths 64-128-256-512, ~4.7M params) + summary |
| 20–21 | Training: 60 epochs, AdamW + OneCycle, soft class weights, label smoothing, mixed precision, best-val checkpoint |
| 23–24 | Test report + confusion matrix |
| team cells | Evaluate on captured team expressions (if available) |
| 42 | Save `expression_model.t7` (float16 + config + img_size + classes) and reload check |

### 3.3 Notebook `Hackathon4b_Expression_Experiments` (optional)
Setup + **data audit** (duplicates, conflicting labels, train/test overlap, face position, sample grid) + **transfer learning** (EfficientNet-B0/MobileNetV3). Saves `expression_model_v3_tl.t7` — **not** the deployed file.

### 3.4 Stage 4 experiment history (how we reached the baseline)

| Version | Setup | Train acc | Best val | Test | Diagnosis |
|---|---|---|---|---|---|
| v1 | 48×48, widths 32–256, strong aug + dropout 0.1–0.5 + smoothing 0.1, 40 ep | 46% | 47.2% | 46.3% | **Underfitting** (train ≤ val, still improving) |
| v2 | **64×64**, widths 64–512, light aug, dropout 0–0.2, smoothing 0.05, 60 ep | 90% | 51.2% | **48.3%** | Overfitting, val plateau ~50% |
| v3 (experiments) | Pretrained EfficientNet-B0, 112px, 25 ep | 93% | 48.9% | — | **Same ceiling** → limit is the **data** |
| v3 (Colab, ResNet18) | ImageNet ResNet18, **square-pad** (aspect ratios 0.53–1.03, so plain resize squashed faces), 96px 3-ch, stronger aug + RandomErasing, weight decay 5e-4, frozen-head warmup 3 ep + full fine-tune 22 ep with early stopping, gentler class weights (power 0.25), team data merged + fine-tune, TTA | — | — | see notebook | Saved 22.42 MB; reload check 100% agreement. Deployment files updated to load it |

**Data facts found in v3:** sampled image sizes are NOT 64×95 — width p5/p50/p95 = 24/70/257 px, height 33/92/308 px; 32% have a side < 48 px. So `Resize((64,64))` both upscaled tiny images and squashed each one differently → `SquarePad` fixes the distortion.

Key reasoning: when 3 very different models (small CNN, wide CNN, ImageNet-pretrained) all stop at ~50%, a better model will not help; the data (noisy/ambiguous labels, widely varying image sizes squashed by plain resizing, possible duplicates) sets the ceiling. **Decision:** v2 = deployed baseline; experiments kept separately. v3 (Colab ResNet18) then targeted the data-handling causes (square-pad, 96px, stronger augmentation, team-data fine-tune).

Other data facts: first sample suggested 64×95, but v3 measured sizes vary widely (see above); this is **not** standard FER — FEAR is the rarest class (114 test), DISGUST has 623.

---

## 4. Memory optimization (the main engineering challenge)

### 4.1 The problem
Render free tier = **512 MB RAM**. First deployment → **HTTP 502**, log: **"Ran out of memory"**.

Where memory went:

| Item | Approx. RAM |
|---|---|
| Python + FastAPI + PyTorch runtime | ~200–250 MB (cannot remove) |
| Siamese v1 weights (`Linear(80000, 500)` = 40M floats × 4 bytes) | ~160 MB |
| Temporary 2nd copy while loading (`model init` + `checkpoint`) | +160 MB |
| Extra copy during quantization (deepcopy) | +160 MB |
| Reloading model on every request | repeated peaks |

### 4.2 What we did (in order) and why it works

| # | Technique | Plain explanation | Saving |
|---|---|---|---|
| 1 | **Load once + cache** | Keep the model in a dictionary after the first request | No repeated peaks |
| 2 | **Meta device init** (`with torch.device('meta')`) | Build the network as an "empty shell" — no memory for weights yet | Removes 1 full copy |
| 3 | **mmap=True** in `torch.load` | Read the file from disk on demand instead of copying it all into RAM | Lower peak |
| 4 | **assign=True** in `load_state_dict` | Use the loaded tensors directly instead of copying them into the shell | Removes 1 full copy |
| 5 | **int8 dynamic quantization** of Linear layers (`inplace=True`) | Store Linear weights as 8-bit integers instead of 32-bit floats (4× smaller); `inplace` avoids a deepcopy | 160 → ~40 MB (v1) |
| 6 | **`torch.set_num_threads(1)`**, `OMP/MKL_NUM_THREADS=1` | One math thread = fewer per-thread buffers | Small |
| 7 | **`MALLOC_ARENA_MAX=2`** | Linux memory allocator keeps fewer memory "pools" → less fragmentation | 10–30 MB |
| 8 | **Remove matplotlib import** | Library is ~20–40 MB RAM and unused on the server | 20–40 MB |
| 9 | **float16 checkpoint** (convert back to float32 at load) | Half the file size / download | File 2× smaller |
| 10 | **MaxPool in Siamese** (retrain) | Shrinks the image before the huge Linear layer: 80,000 → 5,000 inputs | Model **160 → ~5 MB** |
| 11 | CPU-only torch wheels | No CUDA libraries in the image | Image ~2 GB smaller |

### 4.3 Measured results (local Docker with `--memory=512m`, `docker stats`)

| Step | Memory |
|---|---|
| First Render deploy | **Out of memory (>512 MB)** → 502 |
| After load-once + meta/mmap/assign + int8 quantization | 383.5 MiB |
| + `inplace=True` quantization | 381 MiB |
| + options 1–4 (matplotlib removed, malloc/threads env, float16, MaxPool retrain) | **226 MiB** |
| + Stage 3 (newer torch 2.3.1 + classifier) | 277.7 MiB |
| + Stage 4 expression CNN (9.4 MB) | works on Render (expected ~300 MiB) |

Rule we kept: **test locally with `--memory=512m` before every push.**

---

## 5. Challenges & solutions (complete list)

| # | Challenge / error | Root cause | Solution |
|---|---|---|---|
| 1 | HuggingFace **write token** in notebook cells | Hard-coded secret | Token revoked; use Colab Secrets / `login()` |
| 2 | HF **Docker Space is paid** | Account limitation; Docker mandatory | Render (Docker from GitHub) + local Docker/ngrok + AWS fallback |
| 3 | Model **160 MB > GitHub 100 MB** limit | Huge `Linear(80000,500)` | Models on HuggingFace Hub, downloaded at Docker build (`HF_MODEL_BASE`) |
| 4 | **HTTP 502 / Ran out of memory** on Render | 512 MB limit, multiple model copies | §4 memory optimizations: 381 → 226 MiB |
| 5 | PNG/grayscale upload crash | `reshape(h,w,3)` assumes 3 channels | `.convert('RGB')` |
| 6 | Render needs its own port | Port hard-coded 8001 | `$PORT` env var |
| 7 | **`Missing key(s) cnn1.9 / Unexpected key(s) cnn1.10`** | New model (with MaxPool) but **old** `face_recognition_model.py` inside the Docker image | Replace file + `docker build --no-cache` |
| 8 | Different people score only **~0.7** on own photos | **Domain gap** (AT&T lab photos vs real photos) | Fine-tune Siamese on AT&T + LFW + team (Stage 3) |
| 9 | Team members not available | — | LFW stand-in team in the same folder format; swap later, no code change |
| 10 | sklearn pickle across environments | `.sav` = pickle, version-sensitive; Colab numpy 2.x | Pin exact Colab versions; torch 2.3.1 for numpy 2 |
| 11 | Render reusing old models after upload | Docker layer cache | `MODEL_VERSION` build arg / "Clear build cache & deploy" |
| 12 | `UnidentifiedImageError` in image-size check | Hidden non-image files (.DS_Store) in data | Filter by image extensions |
| 13 | Stage 4 v1 only 46% | Underfitting (too much regularization, 48px) | v2: 64px, wider, less dropout/aug, 60 epochs → 48.3% |
| 14 | All models stuck at ~50% | Data ceiling (labels/crops) | Accept v2 as baseline; audit + TL in experiments notebook |
| 15 | Label convention mismatch (practice ViT: 1 = match) | Hackathon uses 0 = similar | Kept hackathon convention everywhere |
| 17 | Colab v3 ResNet18 model **incompatible** with deployment files | v3 saves `config={'backbone':'resnet18'}` + layers `net`/`head` + 96px square-pad/normalised input; server only knew v2 (`widths`, `features`/`classifier`, plain resize) | `facExpRec` backbone branch + `make_backbone_transform()` + TTA default; verified on CPU torch 2.3.1: v3-format file loads, logits identical to the Colab class, v2 file still loads. Do **not** use the notebook-generated files (they import matplotlib, no load-once cache) |
| 16 | Render **500 error** on Expression upload: `'NoneType' object has no attribute 'read'` | `main.py` only saved the file if `content_type` contained `image`; mobile/camera uploads often send `application/octet-stream` → filename stayed `None` → `Image.open(None)` | New `read_upload()` helper reads the bytes directly, validates with PIL, saves as JPEG; unreadable files (e.g. HEIC) show a friendly message instead of a crash. Used by all 3 endpoints |

---

## 6. Key concepts in simple words

- **Siamese network:** two identical copies of one network (shared weights). Each turns a face into a short vector (embedding). Same person → vectors close; different → far.
- **Contrastive loss (margin 2):** pulls same-person pairs together; pushes different-person pairs apart until distance ≥ margin.
- **Euclidean distance = dissimilarity:** what Face Similarity shows (low = same).
- **Embedding + classifier (Stage 3):** Siamese gives the vector; SVM learns which vector region belongs to which person.
- **Fine-tuning:** continue training a trained model on new data with a small learning rate.
- **Domain gap:** model trained on one kind of image (lab) performs worse on another kind (phone/webcam).
- **Underfitting vs overfitting:** train ≤ val and both low = underfitting; train ≫ val = overfitting.
- **Best checkpoint:** keep the epoch with the best validation score, not the last epoch.
- **Quantization:** store numbers with fewer bits (int8 instead of float32).
- **float16 checkpoint:** half-precision file; converted back to float32 for CPU inference.
- **Docker build arg / env var:** values passed at build time (model URL, version) without changing code.

---

## 7. Review Q&A (how to explain)

**Q: Why Euclidean distance for similarity?**
A: The contrastive loss is defined on Euclidean distance, so the model learned to make that distance meaningful.

**Q: Why did the model fail on your own photos at first?**
A: Domain gap — trained only on 36 AT&T people in clean lab conditions. Fine-tuning on AT&T + LFW (real-world) + team photos increased the different-vs-same gap by 46% on unseen people.

**Q: How did you fit 3 models into 512 MB?**
A: Load once, build on meta device, mmap + assign (no duplicate copies), int8 quantization, single thread, malloc arenas limited, removed unused imports, and retrained the Siamese with MaxPool (160 MB → 5 MB). Measured 381 → 226 MiB with Docker `--memory=512m`.

**Q: Why is expression accuracy only 48%?**
A: Three different models (including ImageNet-pretrained EfficientNet) all plateau at ~50% validation → dataset ceiling (ambiguous labels, very different image sizes 24–300 px, faces squashed by plain resizing). v2 is the honest baseline. v3 (ResNet18 + square-padding + stronger augmentation + team-data fine-tune) attacks exactly those causes; the server already supports it.

**Q: Why are models not in GitHub?**
A: GitHub's 100 MB limit and clean separation: code in GitHub, models in HuggingFace Hub, downloaded during the Docker build; `MODEL_VERSION` controls updates.

**Q: Why Render instead of HuggingFace Spaces?**
A: Docker is mandatory and HF Docker Spaces are paid on our account; Render runs the same Dockerfile.

**Q: How do you update a model?**
A: Retrain in Colab → upload to HuggingFace → change `MODEL_VERSION` in Render → redeploy. No code change (class names, sizes, config are inside the model files).

---

## 8. Pending / next steps

- [ ] Deploy v3 ResNet18 expression model: upload `expression_model.t7` (22.4 MB) to HF, copy updated `exp_*.py`, local test with `--memory=512m` (ResNet18 adds ~45 MB RAM — not yet measured), Render `MODEL_VERSION=v4`; keep v2 file as fallback
- [ ] Record v3 test / team accuracy in this file (hidden in the PDF export)
- [ ] Replace LFW stand-ins with **real team photos** (faces + expressions) → retrain → upload → next `MODEL_VERSION` (v5)
- [ ] Confirm with mentors that a **Render URL** is acceptable instead of a HF Space
- [ ] ngrok demo backup (local Docker + ngrok)
- [ ] Report screenshots: Stage 1 dissimilarity, Stage 3 before/after + SVM, Stage 4 confusion matrix + 3-model comparison, app screenshots
- [ ] Optional: Stage 3 accuracy (embedding 5→32, augmentation, more photos, SVM grid search); Stage 4 data audit / face-crop training; expression model int8 storage (9.4 → ~4.7 MB)
