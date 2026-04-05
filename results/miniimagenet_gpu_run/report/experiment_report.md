# MiniImageNet Prototypical Networks Experiment Report

## 1. Status Check

This experiment appears to be complete from the training side.

- Trained checkpoint exists: `results/miniimagenet_gpu_run/best_model.pt`
- Training configuration exists: `results/miniimagenet_gpu_run/opt.json`
- Training log exists: `results/miniimagenet_gpu_run/trace.txt`
- Generated visual outputs exist:
  - `results/miniimagenet_gpu_run/report/training_curves.png`
  - `results/miniimagenet_gpu_run/report/tsne_embeddings.png`
  - `results/miniimagenet_gpu_run/report/report_summary.json`

Evaluation output is now saved in `results/miniimagenet_gpu_run/eval_output.txt`, so the experiment package includes both training artifacts and persisted test metrics.

## 2. Experiment Setup

### Dataset

- Dataset: MiniImageNet
- Data root: `/mnt/DATA1/pankhi/DATA/mini_imagenet`
- Input size: `3 x 84 x 84`

### Few-shot task

- 5-way classification
- 1-shot support set
- 15 query examples per class

### Model

- Architecture: `protonet_conv`
- Hidden dimension: `64`
- Embedding dimension: `64`

### Training configuration

- Epochs: `100`
- Optimizer: `Adam`
- Learning rate: `0.001`
- LR decay every `20` epochs
- Weight decay: `0.0`
- Patience: `20`
- CUDA: enabled

## 3. Steps Followed

This is the workflow used to reach the current outputs.

### Step 1: Prepare the project

- Install dependencies listed in `README.md`
- Install the package with `python setup.py install` or `python setup.py develop`
- Make sure MiniImageNet is available at `/mnt/DATA1/pankhi/DATA/mini_imagenet`

### Step 2: Train the model

The saved options indicate that training was run with MiniImageNet and this output directory:

```bash
python scripts/train/few_shot/run_train.py \
  --data.dataset miniimagenet \
  --data.miniimagenet_root /mnt/DATA1/pankhi/DATA/mini_imagenet \
  --data.way 5 \
  --data.shot 1 \
  --data.query 15 \
  --data.test_way 5 \
  --data.test_query 15 \
  --train.epochs 100 \
  --train.patience 20 \
  --model.x_dim 3,84,84 \
  --data.cuda \
  --log.exp_dir results/miniimagenet_gpu_run
```

Training produced:

- `best_model.pt`
- `opt.json`
- `trace.txt`

### Step 3: Generate report visuals

After training, the analysis script was used to generate the plots:

```bash
python scripts/analysis/miniimagenet_report.py \
  --trace results/miniimagenet_gpu_run/trace.txt \
  --checkpoint results/miniimagenet_gpu_run/best_model.pt \
  --output-dir results/miniimagenet_gpu_run/report \
  --data-root /mnt/DATA1/pankhi/DATA/mini_imagenet
```

This produced:

- `training_curves.png`
- `tsne_embeddings.png`
- `report_summary.json`

### Step 4: Run evaluation

Evaluation is run with:

```bash
python scripts/predict/few_shot/run_eval.py \
  --model.model_path results/miniimagenet_gpu_run/best_model.pt
```

Saved evaluation output:

- `results/miniimagenet_gpu_run/eval_output.txt`

## 4. Training Results Summary

The trace contains 2 segments, suggesting one earlier partial run and one main run. The main segment contains 100 epochs.

### Best validation result

- Best epoch: `98`
- Best validation accuracy: `0.4139`
- Best validation loss: `1.3963`

### Final logged epoch

- Final epoch: `100`
- Final training accuracy: `0.4060`
- Final validation accuracy: `0.4120`
- Final training loss: `1.4015`
- Final validation loss: `1.3918`

## 5. Files to Present

These are the main artifacts to include in a final submission or presentation.

### Core artifacts

- Model checkpoint: `results/miniimagenet_gpu_run/best_model.pt`
- Config: `results/miniimagenet_gpu_run/opt.json`
- Training trace: `results/miniimagenet_gpu_run/trace.txt`

### Visual artifacts

- Training curves: `results/miniimagenet_gpu_run/report/training_curves.png`
- Embedding visualization: `results/miniimagenet_gpu_run/report/tsne_embeddings.png`
- Visual report summary: `results/miniimagenet_gpu_run/report/report_summary.json`

### Evaluation artifact

- Saved evaluation output: `results/miniimagenet_gpu_run/eval_output.txt`

## 6. Test Evaluation Summary

The saved evaluation output reports:

- Evaluation setting: `5-way, 1-shot, 15 query examples per class`
- Test episodes: `1000`
- Test loss: `1.398841 +/- 0.010427`
- Test accuracy: `0.411240 +/- 0.006460`

## 7. Suggested Report Structure

Use this structure for a class report, lab report, or project summary.

### Title

Few-Shot Image Classification on MiniImageNet Using Prototypical Networks

### Abstract

Briefly state that a Prototypical Network was trained for 5-way 1-shot classification on MiniImageNet, summarize the final validation performance, and mention that embeddings were visualized with t-SNE.

### Introduction

- What few-shot learning is
- Why Prototypical Networks are useful
- Why MiniImageNet is a common benchmark

### Methodology

- Dataset used
- Episode setup: 5-way, 1-shot, 15-query
- Model architecture: `protonet_conv`
- Training settings from `opt.json`

### Experimental Procedure

- Environment and dependency setup
- Dataset preparation
- Training command
- Checkpoint generation
- Plot/report generation
- Evaluation command

### Results

- Insert `training_curves.png`
- Insert `tsne_embeddings.png`
- Report best validation accuracy and final validation accuracy
- Report test accuracy: `41.12% +/- 0.65%`
- Report test loss: `1.398841 +/- 0.010427`

### Discussion

- Mention that performance improved steadily over training
- Compare best epoch and final epoch
- Comment on what the t-SNE plot suggests about class separation
- Note that test metrics are preserved in `eval_output.txt` for reproducibility

### Conclusion

- Summarize that the model was successfully trained
- Mention the main result, including the saved test accuracy
- Suggest possible next steps such as more episodes, different backbone, or trainval retraining

## 8. Presentation-Friendly Summary

If you need a concise version for slides or viva:

1. Goal: train a Prototypical Network for few-shot classification on MiniImageNet.
2. Setup: 5-way 1-shot task with 15 query images per class.
3. Model: `protonet_conv`, trained for 100 epochs on GPU.
4. Output: checkpoint, training log, learning curves, and t-SNE embedding plot.
5. Best validation accuracy: `41.39%` at epoch `98`.
6. Final validation accuracy: `41.20%` at epoch `100`.
7. Test accuracy after evaluation over 1000 episodes: `41.12% +/- 0.65%`.

## 9. Recommended Next Step

The experiment package is now complete. Good next improvements would be:

- retrain in `trainval` mode for a final model
- compare 1-shot vs 5-shot performance
- try a stronger embedding backbone
