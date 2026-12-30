# Zitouna

**Detection of olive leaf diseases from photos with deep learning, explained with Grad-CAM.**

Zitouna classifies the photo of an olive leaf as healthy, attacked by *Aculus olearius* (a mite) or infected with peacock spot (a fungus). The final network, EfficientNet-B0, reaches **98.2% accuracy** on photos of leaves kept out of training.

## Background

Zitouna began as a team capstone project in the Artificial Intelligence Program of Samsung Innovation Campus (2025–2026), under the supervision of Mrad Sleiman. I was responsible for the models, from data preparation to evaluation, and I developed that part further after the program. This repository contains the result.

The subject comes from our region. Tunisia is one of the largest olive oil producers in the world, and detecting a disease early can reduce crop losses.

## Demo

![Demo: from the photos of olive leaves to the final test and Grad-CAM](docs/demo.webp)

## Objectives

1. Classify olive leaves into three classes from a single photo.
2. Measure the accuracy on leaves that were not used in training.
3. Check that the answer depends on the leaf, and show which part of it.

## Data

The photos come from the public dataset of [Uğuz and Uysal (2021)](https://github.com/sinanuguz/CNN_olive_dataset).

| Class | Photos |
|---|---|
| Healthy | 1,050 |
| *Aculus olearius* | 890 |
| Peacock spot | 1,460 |
| **Total** | **3,400 photos of about 1,600 leaves** |

A second [public dataset](https://github.com/DrAlbertCruz/OQDS-GY-Dataset) provides 100 scans of healthy leaves from Italy for an additional test.

## Method

| Step | Notebook | Content |
|---|---|---|
| 1 | [Data cleaning](notebooks/01_data_cleaning.ipynb) | Finds the photos that show the same leaf and keeps them on the same side of the split |
| 2 | [Photo background](notebooks/02_background.ipynb) | Shows that the surface around the leaf alone gives the right class 73% of the time |
| 3 | [Augmentation and class weights](notebooks/03_augmentation_and_weights.ipynb) | Prepares the training photos, including leaves pasted on random backgrounds |
| 4 | [Model choice](notebooks/04_model_choice.ipynb) | Compares four networks by cross-validation and measures what each step brings |
| 5 | [Final test](notebooks/05_final_test.ipynb) | Reports the metrics, the mistakes and the confidence of the chosen network |
| 6 | [Leaves from Italy](notebooks/06_leaves_from_italy.ipynb) | Checks for false alarms on healthy leaves from another country |
| 7 | [Grad-CAM](notebooks/07_gradcam.ipynb) | Shows which part of the leaf raises the score and tests whether the answer depends on it |

The capstone version used EfficientNet-B2. In this comparison B0 scores almost the same with about half the parameters, so it was chosen.

## Results

| Test | Result |
|---|---|
| 567 photos of 271 leaves kept out of training | **98.2%** correct (95% interval 96.8 to 99.3) |
| 100 healthy leaves from Italy | 98 classified as healthy |

<img src="figures/confusion_matrix.png" width="420" alt="Confusion matrix on the test leaves">

### Grad-CAM

Grad-CAM highlights the part of the photo that raised the score of the predicted class. To test these maps, part of each diseased leaf is painted over and the network answers again.

| Diseased leaves | Correct answers |
|---|---|
| Original photo | 98% |
| Random 30% of the leaf hidden | 95% |
| Hottest 30% of the Grad-CAM map hidden | 82% |

![Six leaves whose answer changed when the hottest part was hidden](figures/gradcam_painted.png)

*Six leaves whose answer changed. Top: the photo. Middle: the Grad-CAM map. Bottom: the hottest 30% of the leaf is painted over.*

## Limitations

- The network knows three classes and always answers with one of them. Covering another disease requires adding its photos to the training.
- The training photos show single picked leaves on plain surfaces, all from one city in Turkey. None shows a leaf on the tree.
- The leaves from Italy are all healthy, so the two diseases have not been tested outside the original dataset.

## Installation and use

Notebook 4 runs directly from the saved predictions. The others need the photos, and training needs an NVIDIA card with 4 GB of memory.

1. Install Python 3.11 or later, then the packages:

   ```
   pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
   ```

2. Download the two datasets. `scripts/collect_images.py` and `scripts/outside_test.py` say where to put them.
3. Run the scripts in this order, then open the notebooks:

   ```
   python scripts/collect_images.py
   python scripts/match_photos.py
   python scripts/make_splits.py
   python scripts/background_test.py
   python scripts/train_all.py
   python scripts/outside_test.py
   ```

Trainings that are already saved are skipped. Delete `results/predictions/` to run them all again.

## Repository structure

```
notebooks/   the seven steps, with their results
scripts/     data preparation, training and tests
zitouna/     code shared by the scripts and the notebooks
results/     data splits and saved predictions
figures/     figures of this page
docs/        demo
```

## Author and licence

Mohsen Allani. Supervisor of the capstone project: Mrad Sleiman.

The code is under the [MIT licence](LICENSE). The leaf photos belong to their authors and are not covered by it. Datasets, papers and software are listed in [SOURCES.md](SOURCES.md).
