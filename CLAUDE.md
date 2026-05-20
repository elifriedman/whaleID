# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A pipeline for training and evaluating models on the Right Whale Call dataset.


## Technology Stack

- **experiment tracking:** wandb
    - each experiment should keep track of:
        - which version of the code was used
        - which preprocessing steps were used on the dataset
        - training logs
        - evaluation metrics
        - summary explaining the test and hypothesis
        - summary of results
- **ml model:** pytorch models
    - computer vision models on the spectogram
    - audio foundation model, e.g., https://huggingface.co/justinchuby/Perch-onnx or https://github.com/microsoft/unilm/tree/master/beats


## Pipeline
The pipeline should include:
- A well defined preprocessing step with testing to convert the model to a spectogram (parameters to be determined)
- A general training script that different models can be plugged into easily, containing all the experiment management code (saving the code version, training logs, etc.,)
- Evaluation code
    - can be run separately or as part of the training script
	-  evaluation is AUC:
     `fpr, tpr, thresholds = metrics.roc_curve(true_labels, predictions, pos_label=1);  auc = metrics.auc(fpr,tpr)`

## Raw Data
-  The data contains four days of training data and three days of testing data.  The task is to assign a probability that each recording in the test set contains a right whale call (1) or noise (0).
	- Data is stored in `data/train2/*.aif`, `data/val2/*.ai`, and `data/test2/*.aif`
	- Each file is formatted like `*_0.aif` or `*_1.aif` where 1 indicates a whale call and 0 indicates no whale call
	- Training set heavily unbalanced
		- 4621 whale calls (11.72%)
		- 34822 non whale calls (88.28%)

## commands

All python commands should be run using: `./.venv/bin/python ...`

Installations should use: `./.venv/bin/uv add <package>`