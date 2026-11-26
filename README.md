# Chest X-ray classification

Classify a chest radiograph as normal, bacterial pneumonia, viral pneumonia, or COVID-19. The model combines ten ImageNet-initialized CNNs with a frozen RAD-DINO encoder. Two retrieval readers compare the image with labeled training radiographs. Fixed fusion rules use their evidence to resolve disagreements about pneumonia subtype.

## Installation

Create a Python 3.10 environment on Linux or macOS.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

On Linux with a CUDA 12.1 build, install the GPU wheels first.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

On all platforms, install the dependencies.

```bash
python -m pip install -r requirements.txt
```

Torchvision and Hugging Face download the pretrained weights on first use. To use a local RAD-DINO checkpoint, pass `--rad-weights /path/to/rad-dino` to both `fit` and `predict`. Use `config.json` and `model.safetensors` from the [pinned encoder revision](https://huggingface.co/microsoft/rad-dino/tree/110cbc18d5133582e320b43d53bf5c44e410c936).

## Training and validation

```text
data/
  train_data.csv
  train_images/
  val_data.csv
  val_images/
```

Each CSV contains `new_filename,normal,bacteria,virus,COVID-19` with one positive class per row. Run the commands from the repository root.

```bash
python main.py check --data data
python main.py fit --data data --work runs/model
```

The CNNs train on the supplied training split. Validation macro-F1 selects each checkpoint, with ties resolved by lower validation loss and then earlier epoch. The training images form the retrieval gallery. The validation predictions calibrate the CNN confidence and the two retrieval readers. See [CNN settings](config/cnns.json) and [fusion rules](fusion.py).

The model directory contains the checkpoints, epoch histories, retrieval gallery, and validation predictions. `validation.json` reports four-class macro-F1, per-class F1, and the confusion matrix. Repeat the fit command to resume from a saved epoch. The original runs used a Tesla T4 for CNN training and Apple Metal for RAD-DINO extraction. Use `--device` and `--retrieval-device` to select devices independently. Retraining on different hardware can change the selected checkpoints.

## Prediction

Provide an image directory and a CSV with a `new_filename` column in the required output order. Prediction uses the fitted model and reads only the filenames from this CSV.

```bash
python main.py predict --work runs/model --images images --order image_order.csv --output predictions.csv
```

The output preserves the input order and contains one positive class per image.
