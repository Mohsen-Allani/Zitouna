# Zitouna

**Can a network recognise a disease on an olive leaf it has never seen?**

Zitouna looks at a photo of one olive leaf and gives one of three answers: healthy, *Aculus olearius* (a mite) or peacock spot (a fungus). It is right on 98.2% of the photos of new leaves.

I chose this subject because olive growing matters in our region: Tunisia is one of the largest olive oil producers in the world. Finding a disease early can reduce crop losses.

![Demo: from the photos of olive leaves to the final test and Grad-CAM](docs/demo.webp)

## Results

| Test | Result |
|---|---|
| 567 photos of 271 new leaves | **98.2%** correct (95% interval 96.8 to 99.3) |
| 100 healthy leaves from Italy, scanned | 98 called healthy |
| Diseased leaves with the hottest 30% of the Grad-CAM map hidden | correct answers fall from 98% to 82% (95% with a random part hidden) |

<img src="figures/confusion_matrix.png" width="420" alt="Confusion matrix on the test leaves">

## How it works

Each notebook is one step and can be read here with its results.

1. [Cleaning the data](notebooks/01_data_cleaning.ipynb): 3,400 photos show only about 1,600 leaves, so all the photos of a leaf stay on the same side of the split.
2. [The background problem](notebooks/02_background.ipynb): the background alone gives the right class 73% of the time.
3. [Augmentation and class weights](notebooks/03_augmentation_and_weights.ipynb): what the network receives during training, including leaves pasted on random backgrounds.
4. [Choosing the network](notebooks/04_model_choice.ipynb): four networks compared by cross-validation, and what each step brings.
5. [The final test](notebooks/05_final_test.ipynb): the metrics, the mistakes and the confidence of EfficientNet-B0.
6. [Leaves from Italy](notebooks/06_leaves_from_italy.ipynb): healthy leaves from another country, scanned instead of photographed.
7. [Grad-CAM](notebooks/07_gradcam.ipynb): which part of the leaf raises the score, and what happens when that part is hidden.

![Six leaves whose answer changed when the hottest part was hidden](figures/gradcam_painted.png)

*Six leaves whose answer changed. Top: the photo. Middle: the Grad-CAM map. Bottom: the hottest 30% of the leaf is painted over.*

## Limits

- The network knows three classes and always answers with one of them. Covering another disease means adding its photos to the training.
- Every training photo shows one picked leaf on a plain surface, from one city in Turkey. None shows a leaf on the tree.
- The leaves from Italy are all healthy, so the two diseases are not tested outside the original dataset.

## Run it

Notebook 4 runs directly from the saved predictions. The others need the photos, and training needs an NVIDIA card with 4 GB.

1. Install Python 3.11 or later, then `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`
2. Download the [olive leaf photos](https://github.com/sinanuguz/CNN_olive_dataset) and the [healthy leaves from Italy](https://github.com/DrAlbertCruz/OQDS-GY-Dataset). `scripts/collect_images.py` and `scripts/outside_test.py` say where to put them.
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

## Credits

Idea, notebooks and code: Mohsen Allani.

Zitouna grew out of Olive Guard, an app that detects olive leaf diseases from photos. It was our final project in the Artificial Intelligence program of Samsung Innovation Campus (2025–2026), made with Aymen Jedidi, Oussama Htira and Saif Eddine Rejeb and supervised by our teacher Mrad Sleiman. I was in charge of the models, from data preparation to evaluation.

The app and code of Olive Guard are not in this repository. Olive Guard used EfficientNet-B2. Here B0 scores almost the same with half the parameters, so I chose B0.

The code is under the [MIT licence](LICENSE). The leaf photos belong to their authors and are not covered by it. Datasets, papers and software are listed in [SOURCES.md](SOURCES.md).
