Updated model training/inference notes: https://docs.google.com/document/d/15BzuF_Rasm6-6Lyo2u4YQYJK1Yi0ziaN4SRNUrVGAQ8/edit?tab=t.0

Written by: Max Niu

# WhaleMoanDetector: Detecting Blue and Fin Whale Calls in Audio
*Michaela Noel Alksne and Shane Andres* 

*Revised by Max Niu*

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green)

A machine learning model for automatically detecting and classifying blue whale and fin whale calls in audio datasets.

## Overview

WhaleMoanDetector (WMD) is a specialized tool that identifies time and frequency bounds on whale vocalizations in audio data. It's particularly designed to detect:

- **Blue whale calls**: A, B, and D calls from Northeast Pacific populations
- **Fin whale calls**: 20 Hz and 40 Hz pulses

The system uses a [Faster R-CNN](https://arxiv.org/abs/1506.01497) object detection model trained on spectrograms. The tool is designed to interface with [WhaleMoanViz](https://github.com/m1alksne/WhaleMoanViz) to create an active learning pipeline. This allows users to incrementally improve the performance of their model on unlabeled data by providing it with human feedback.

## Getting Started

1. Download the Conda package manager with [Miniconda](https://docs.anaconda.com/miniconda/miniconda-install/). For more information, reference the [Miniconda tutorial](https://docs.anaconda.com/working-with-conda/environments/).

2. Download WMD through GitHub:
    - Click the green "Code" button at the top of this page
    - Select "Download ZIP"
    - Extract the ZIP file to a location you'll remember (like `C:\WhaleMoanDetector\` or `~/WhaleMoanDetector/`)

    Alternatively, if you have git installed run the following command:
    ```bash
    git clone https://github.com/m1alksne/WhaleMoanDetector.git
    cd WhaleMoanDetector
    ```

3. Open Anaconda Prompt (Windows) or Terminal (MacOS, Linux) and create a new Conda Python environment:
    ```bash
    conda create -n whalemoandetector python=3.9
    ```

4. If your computer has a CUDA-enabled GPU, install a [CUDA Driver](https://www.nvidia.com/en-us/drivers/). Then, install [PyTorch](https://pytorch.org/get-started/locally/) with a compatable CUDA version.

5. Navigate to the WhaleMoanDetector folder and install dependencies in the new environment:
    ```bash
    activate whalemoandetector
    pip install -r requirements.txt
    ```



## Running Inference with a Model

To run the model on an unlabeled audio dataset and generate call predictions:

### Step 1: Configure Project Settings

1. Navigate to the `code` folder in `WhaleMoanDetector`
2. Open `config.yaml` in a text editor (like Notepad++ or VS Code)
3. Modify these paths and parameters:

```yaml
categories: {'D': 1, '40Hz': 2, '20Hz': 3, 'A': 4, 'B': 5}  # Call type mappings

spectrogram:
  CalCOFI_flag: False                                       # Indicates whether AIS signals are present in audio

train:
  model_folder: `C:/path/to/your/model`                     # Where your models are stored

inference:
  wav_folder: 'C:/path/to/your/audio/files'                 # Where your .wav files are stored
  detections_folder: 'C:/path/to/save/results'              # Where to save detection results
  spectrogram_folder: 'C:/path/to/save/spectrograms'        # Where to save spectrogram images
```

  **Note that the rest of the `spectrogram` parameters must match those of the model being used.** Ensure that your model is stored in `model_folder`.


### Step 2: Configure Model Settings

Open `WhaleMoanDetector/code/inference_pipeline.py` and navigate to the `user input` section. Set the following:

```python
# !!! user input !!!
model_name = "your_model_name"          # Name of your trained model
model_constructor = RCNN_ResNet_50      # Must match your model's architecture
eval_epoch = 29                         # Which training epoch to use (usually the last one)
```

### Step 3: Run the detection pipeline

Navigate to the `code` folder and run the inference script:

```bash
python inference_pipeline.py
```

This will process all .wav and .x.wav files in `wav_folder` and save:
- `raw_detections.txt`, containing all predicted calls in the model output format (see Appendix)
- `raw_detections_context_filtered.txt`, a filtered version of the predictions after applying biological context rules
- Spectrogram images for each portion of the audio file where a whale call was predicted

### Step 4: Visualizing Results

To see the detections on spectrograms, run:

```bash
python plot_predictions.py "C:/path/to/your/detections_file.txt"
```

This will show each spectrogram with bounding boxes around detected calls, labeled by call type and confidence score.




## Testing Model Performance

If you have labeled data with known whale calls, you can evaluate your model's performance:

### Step 1: Configure Project Settings

Modify these paths and parameters in `config.yaml` for your project:

```yaml
categories: {'D': 1, '40Hz': 2, '20Hz': 3, 'A': 4, 'B': 5}  # Call type mappings

train: 
  model_folder: 'C:/path/to/your/models'                    # Where your model is stored
  labeled_data_folder: 'C:/path/to/annotations'             # Where model input detections are pulled from
  evaluation_folder: 'C:/path/to/eval'                      # Where performance metrics are saved
```

### Step 2: Configure Test Settings

Open `WhaleMoanDetector/code/test.py` and fill the `user input` section:

```python
# !!! user input !!!
model_name = "your_model_name"
model_constructor = RCNN_ResNet_50              # Must match your model's architecture
val_set_file = "test_annotations.txt"           # File with ground truth detections
eval_epoch = 29                                 # Which trained epoch to evaluate
iou_threshold = 0.1                             # Intersection over union threshold for matching predictions to ground truth
```

### Step 3: Run Test

Navigate to the `code` folder and run the test script:

```bash
python test.py
```

The evaluation will generate precision and recall metrics for each call type at different confidence thresholds. These will be saved in your evaluation folder with the format: `{val_set_name}_{model_name}_{int(100*iou_threshold)}_percent_iou.txt`



## Training a Model

This section describes how to train a model from scratch, assuming the user has training examples (annotations and spectrograms). Before training, you need:

1. Labeled training data in the model input format (see Appendix)
2. Spectrogram images corresponding to your annotations
3. Sufficient computational resources (GPU recommended)

### Step 1: Configure Project Settings

Modify these paths and parameters in `config.yaml` for your project:

```yaml
categories: {'D': 1, '40Hz': 2, '20Hz': 3, 'A': 4, 'B': 5}  # Call type mappings

train: 
  model_folder: 'C:/path/to/your/models'                    # Where new models are saved
  labeled_data_folder: 'C:/path/to/annotations'             # Where model input detections are pulled from
  evaluation_folder: 'C:/path/to/eval'                      # Where performance metrics are saved
```

Ensure that your input detections are stored in `labeled_data_folder`.`spectrogram` settings can be modified if desired.

These `train:` settings are also read from `config.yaml`:

```yaml
train:
  init_model: ''                   # optional .pth to start from (e.g. an established model); '' = train from scratch
  learning_rate: 0.001
  class_weights: {'Bp_20Hz': 0.6407, 'Bp_40Hz': 2.1823}   # per call type, from effectiveClassWeights.py; missing = 1.0
```

- **`class_weights`**: run `python effectiveClassWeights.py` and paste the line it prints. A call type without a weight gets 1.0.
- **`init_model`**: works with both checkpoint formats (a bare state dict, or the checkpoints `train.py` saves). When `categories` has more call types than the checkpoint, the final layer is expanded: the original call types keep their weights and new ones start fresh. This requires the original call types to keep their ids, with new ones added at the end of `categories`.
- `categories` ids must run from 1 with no gaps.


### Step 2: Configure Model Settings 

Open `WhaleMoanDetector/code/train.py` and fill the `user input` section:

```python
    # !!! user input !!!

    model_name = "your_model_name"
    model_constructor = RCNN_ResNet_50              # Initialize model architecture (see `model_functions.py`)
    train_set_file = "train_annotations.txt"
    val_set_file = "val_annotations.txt"

    lr = 0.001                                      # Learning rate
    momentum = 0.9                                  # SGD momentum
    weight_decay = 0.0005                           # Weight decay for regularization
    num_epochs = 30                                 # Number of training epochs
    train_batch_size = 4                            # Batch size for training
    val_batch_size = 1                              # Batch size for validation


    model_log = {                                   # Metadata that is saved with the model. All fields are optional
        "model_name": model_name,
        "notes": "Testing out the code.",
        "dataset": "train_annotations",
        # ... additional metadata
```

### Step 3: Run Training

Navigate to the `code` folder and run the train script: 

```bash
python train.py
```

The training process will:

1. Create folders for your model inside of `model_folder` and `evaluation_folder`
2. Display progress with a real-time progress bar showing current epoch and batch
3. Save checkpoints for each epoch in `model_folder` with the naming pattern: `{model_name}_epoch_{epoch_number}.pth`
4. Log validation metrics for each epoch in `evaluation_folder`



## Adding a New Call Type to an Established Model

This section describes how to add a call type (e.g. `Eg_M3`) to a model that already detects other calls, without the new examples teaching the model that the original calls are "background".

**Why this needs care:** the model treats every part of a training spectrogram without a box as background. That causes two problems when only the new call is annotated:
- A spectrogram window holding a new call can also hold unlabeled original calls (e.g. a fin 20 Hz pulse). Those would be learned as background.
- Original blank (hard negative) spectrograms can hold unlabeled new calls, which would also be learned as background.

The workflow below makes sure every call in every training spectrogram is labeled, and that blank spectrograms only come from time that is certified empty of every call type in the model.

### Before you start

Add the new call type to the **end** of `categories` in `config.yaml`, keeping the existing ids:

```yaml
categories: {'Bm_A_North_Atlantic': 1, 'Ba_pulse-call': 2, 'Bp_20Hz': 3, 'Bp_40Hz': 4, 'Bb_down-sweep': 5, 'Eg_M3': 6}
```

Also add it to `thresholds` under `inference:`.

### Choose a route

| Route | When to use it | Setting |
|-------|----------------|---------|
| Full deployment | Every call type in the model was annotated through the whole deployment | `annotated_only: False` |
| Partial deployment | Only the new call type was annotated, or only some of it (e.g. blind boxes made from hourly manual logs) | `annotated_only: True` |

The full route works as before (see `make_new_examples.py`, with `hardNeg` deciding whether empty windows become blank examples). The steps below are for the **partial route**.

### Step 1: Make blind boxes and review windows

1. Make blind boxes for the new call type from the manual logs (one call per logged hour bin, with literature-based duration and frequency bounds), as a WMV `.txt` file.
2. Run the original model on the same deployment(s) (see *Running Inference with a Model*).
3. Fill in the `review_windows:` section of `config.yaml`:

```yaml
review_windows:
  blind_box_files: ['C:/path/to/blind_boxes.txt']        # WMV .txt with the blind boxes
  model_detections: ['C:/path/to/raw_detections.txt']    # the original model's detections on the same deployments
  output_folder: 'C:/path/to/review'
```

4. From the `code` folder, run:

```bash
python prepare_review_windows.py
```

For each deployment this finds the exact 60 s spectrogram windows that contain a blind box (the same windows that training will use) and saves:
- `<deployment>_review.txt`: the blind boxes plus the original model's detections inside those windows
- `<deployment>_review_windows.csv`: the list of windows to review

### Step 2: Verify the windows in WhaleMoanViz

Open `<deployment>_review.txt` in WMV and, for every window:
- fix the blind boxes and mark them `pr` 1 (or 3),
- add every unlabeled call of the new type **and** of the model's original call types,
- mark the original model's detections TP (1 / 3) or FP (2).

Only boxes marked `pr` 1 or 3 are used. Unlabeled calls in the rest of the deployment are fine: only the reviewed windows are used.

### Step 3: Make the new examples

Fill in the `new_examples:` section of `config.yaml`:

```yaml
new_examples:
  wav_folder: 'C:/path/to/audio'
  spectrogram_folder: 'C:/path/to/spectrograms'
  deployments: ['HAT02A']
  detections_file: 'C:/path/to/review/HAT02A_review_verified.txt'   # the verified review file from Step 2
  examples_file: 'new_examples.txt'          # saved in train: labeled_data_folder
  annotated_only: True
  target_labels: ['Eg_M3']                  # the new call type(s), exactly as in the label column
  context_in_detections_file: True          # the verified review file already holds the original calls
  context_detections: []                    # or: other verified detection files for the original call types
  context_pr: [1, 3]                        # pr values kept from context files (null = keep all)
  annotated_periods: []                     # stretches where ALL call types were annotated (optional)
  blank_logs: [{log: 'C:/path/to/HAT02A_allLF.xls', deployment: 'HAT02A'}]
  log_call_map: {'Bm A N Atlantic': 'Bm_A_North_Atlantic', 'Bp 20Hz': 'Bp_20Hz', 'Eg M3': 'Eg_M3'}  # log "Species Call" -> model label
  blank_buffer_bins: 1
  max_blanks: 'auto'
```

Then run:

```bash
python make_new_examples.py
```

**Where blank examples come from on the partial route:**
- **Manual logs (`blank_logs`):** a log is only used if every call type in `categories` is on effort in its Effort sheet. Otherwise no blanks come from it, and a message names the missing call type. An hour bin is certified empty when none of the model's species are logged in it, there is no ad hoc entry, and it is not next to a bin with calls (`blank_buffer_bins`). Effort is every recorded hour of the deployment; add `effort_start` / `effort_end` to a log entry to use only part of it. Long stretches without calls are fine (seasonal calls). To check a log on its own, run `python manual_log_functions.py`.
- **Annotated periods (`annotated_periods`):** stretches where every call type was annotated, e.g. `[{deployment: 'HAT02A', start: '2012-10-10 00:00:00', end: '2012-11-01 00:00:00'}]`. Every window inside them is used: windows with calls as labeled examples, empty ones as blanks.
- **How many:** `max_blanks: 'auto'` makes `blank_ratio` (default 1.25) × the box count of the most common call type (original train / validation / test sets + this run's new calls). Blanks are picked at random from all certified-empty windows, so they are spread across the deployments.

The script warns you about kept windows that still contain unverified boxes, and about detection rows with no `pr`.

### Step 4: Merge with the original training, validation and test sets

Fill in the `merge_new_examples:` section of `config.yaml`:

```yaml
merge_new_examples:
  new_examples: []                              # empty = new_examples: examples_file
  original_train: 'train_filtered.txt'          # in train: labeled_data_folder
  original_val: 'validation_filtered.txt'
  original_test: 'test_set.txt'                 # or '' if there is none
  output_train: 'train_merged.txt'
  output_val: 'validation_merged.txt'
  output_test: 'test_merged.txt'
  reviewed_deployments: ['HAT_A_06']            # deployments where the new call type is fully annotated, or does not occur
  unreviewed_hardnegs: 'drop'                   # blanks from other deployments may hide the new call
  unreviewed_labeled: 'keep'
  val_fraction: 0.2
  test_fraction: 0.1
  blank_ratio: 1.25                             # blanks per set capped at this x the most common call's box count
  seed: 0
```

Then run:

```bash
python merge_new_examples.py
```

For each original set, this:
- adds the new-call boxes to original spectrograms that are the same window as a new example,
- keeps spectrograms from `reviewed_deployments` as they are,
- drops blank spectrograms from other deployments (they could hide unlabeled new calls),
- splits spectrograms that only exist in the new examples between train / validation / test (labeled and blank separately),
- caps the blanks in each set at `blank_ratio` × the most common call's box count.

### Step 5: Retrain

Point `train: train_set_file` / `val_set_file` and `test: test_set_file` to the merged files, then:
1. Run `python effectiveClassWeights.py` and paste the line it prints into `train: class_weights`.
2. Optionally set `train: init_model` to the established model's `.pth` to start from its weights (see below), and consider a lower `learning_rate`.
3. Run `python train.py`.

Include the original training data in the merged set even when starting from `init_model`; training on new-call examples alone makes the model drift away from the original call types.



## Troubleshooting

0. **Where do I set inputs?**
   - Every script reads its inputs from `code/config.yaml`; no script needs editing. Run each one from the `code` folder with `python <script>.py`.

1. **"Module not found" errors**
   - Make sure you are running code from inside `WhaleMoanDetector/code`
   - Make sure your environment is activated: `conda activate whalemoandetector`

2. **CUDA/GPU errors**
   - The code will automatically use CPU if GPU isn't available
   - For GPU support, ensure you have compatible NVIDIA drivers

3. **File path errors**
   - Use forward slashes (`/`) in paths, even on Windows
   - Avoid spaces in folder names when possible



## Related Publications

Oleson, E., J. Calambokidis, W. Burgess, M. Mcdonald, C. A. Leduc and J. A. Hildebrand. 2007. Behavioral context of Northeast Pacific blue whale call production. Marine Ecology-progress Series - MAR ECOL-PROGR SER 330:269-284.
[https://www.int-res.com/abstracts/meps/v330/p269-284/](https://www.int-res.com/abstracts/meps/v330/p269-284/)

Širović, A., L. N. Williams, S. M. Kerosky, S. M. Wiggins and J. A. Hildebrand. 2013. Temporal separation of two fin whale call types across the eastern North Pacific. Marine Biology 160:47-57.
[https://link.springer.com/article/10.1007/s00227-012-2061-z](https://link.springer.com/article/10.1007/s00227-012-2061-z)



## Appendix

### Model Input Format

Training annotations should be tab-delimited text files with the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `spectrogram_path` | Path to the spectrogram image | `C:/spectrograms/audio1_20230801T120000.png` |
| `label` | Call type | `A`, `B`, `D`, `20Hz`, `40Hz` |
| `xmin`, `xmax`, `ymin`, `ymax` | Bounding box coordinates in the spectrogram image | `150`, `250`, `80`, `120` |

Rows with only `spectrogram_path` filled represent hard negative examples (spectrograms with no calls).

### Model Output Format

Prediction files are tab-delimited with the following columns:

| Column | Description | Example |
|--------|-------------|---------|
| `wav_file_path` | Source audio file path | `C:/audio/audio1.wav` |
| `model_no` | Name of the model that made the detection | `my_model` |
| `image_file_path` | Path to the spectrogram image | `C:/spectrograms/audio1_20230801T120000.png` |
| `label` | Detected call type | `A`, `B`, `D`, `20Hz`, `40Hz` |
| `score` | Confidence score (0-1, higher is more confident) | `0.50` |
| `start_time_sec`, `end_time_sec`| Detection start / end time in seconds from file start | `15`, `34` |
| `start_time`, `end_time` | Absolute start / end timestamp | `2023-08-01 12:00:15`, `2023-08-01 12:00:34` |
| `min_frequency`, `max_frequency` | Minimum / maximum frequency of the detection (Hz) | `23`, `40` |
| `box_x1`, `box_x2`, `box_y1`, `box_y2` | Bounding box coordinates in the spectrogram image | `169.889`, `263.782`, `63.582`, `77.574` |



## WhaleMoanDetector Directory Structure 

```
WhaleMoanDetector/
├── LICENSE
├── README.md          <- The top-level README for users.
├── legacy             <- Legacy code from previous versions of WhaleMoanDetector.
├── code               <- All code required to run WhaleMoanDetector.
│   ├── AudioDetectionDataset.py     <- Dataset class.
│   ├── AudioStreamDescriptor.py     <- Parses xwav and wav headers.
│   ├── call_context_filter.py       <- Filters model predictions based on duration and frequency.
│   ├── config.yaml                  <- Contains project-specific file paths and settings.
│   ├── custom_collate.py            <- Collate function.
│   ├── inference_functions.py       <- Helper functions to run inference on a single audio file.
│   ├── effectiveClassWeights.py     <- Calculates class weights for train: class_weights.
│   ├── inference_pipeline.py	     <- Runs inference and generates predictions for an audio dataset.
│   ├── make_new_examples.py         <- Converts validated predictions into new examples to train a model with (full or partial route).
│   ├── manual_log_functions.py      <- Reads manual (Triton) logs and finds certified-empty hours for blank examples.
│   ├── merge_new_examples.py        <- Merges new examples into the original train / validation / test sets.
│   ├── model_functions              <- Helper functions for loading in specific model architectures and initial weights.
│   ├── plot_groundtruth.py          <- Plots all spectrograms and bounding boxes from a file in the model input format.
│   ├── plot_predictions.py          <- Plots all spectrograms and bounding box predictions from a file in the model output format.
│   ├── prepare_review_windows.py    <- Finds the spectrogram windows around blind boxes to verify in WMV.
│   ├── PR_curve.py      	         <- Generates PR curve for test data.
│   ├── spectrogram_functions.py     <- Helper functions to work with with audio file chunks and spectrograms.
│   ├── test.py                      <- Runs inference and generates performance metrics on an audio dataset.
│   ├── train.py                     <- Training loop for WhaleMoanDetector.
│   ├── validation.py                <- Function to perform validation during training.
```
