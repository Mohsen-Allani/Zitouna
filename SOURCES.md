# Sources

## Photos

The photos in the figures and the notebooks come from two public datasets. The demo shows only the first one. They are not covered by the licence of this repository.

- **Olive leaves from Turkey**: S. Uğuz and N. Uysal, "Classification of olive leaf diseases using deep convolutional neural networks", *Neural Computing and Applications* 33, 4133–4149, 2021. [Dataset](https://github.com/sinanuguz/CNN_olive_dataset), published without a licence. The photos are shown here with citation.
- **Olive leaves from Italy**: A. C. Cruz, Y. Ampatzidis, L. De Bellis, R. Pierro, A. Panattoni, A. Materazzi and A. Luvisi, "Automatic Diagnosis of Olive Quick Decline Syndrome and Grapevine Yellows for the Agriculture Industry", *IEEE Conf. Artificial Intelligence for Industries*, 2019. [Dataset](https://github.com/DrAlbertCruz/OQDS-GY-Dataset), © 2019 Albert Cruz, with an [MIT](https://github.com/DrAlbertCruz/OQDS-GY-Dataset/blob/master/LICENSE) and a [CC BY 4.0](https://github.com/DrAlbertCruz/OQDS-GY-Dataset/blob/master/License.txt) licence file. The photos were resized and reframed. The leaves are described in A. C. Cruz et al., "X-FIDO: An Effective Application for Detecting Olive Quick Decline Syndrome with Deep Learning and Data Fusion", *Frontiers in Plant Science* 8, 1741, 2017.

## Networks

The pretrained weights are the ImageNet weights of torchvision.

- M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks", ICML 2019.
- M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.

## Methods

- Matching photos of one leaf: D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", *International Journal of Computer Vision* 60, 2004.
- Changing the background: K. Xiao et al., "Noise or Signal: The Role of Image Backgrounds in Object Recognition", ICLR 2021.
- Grad-CAM: R. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", ICCV 2017.
- Checking heat maps: J. Adebayo et al., "Sanity Checks for Saliency Maps", NeurIPS 2018, and V. Petsiuk et al., "RISE: Randomized Input Sampling for Explanation of Black-box Models", BMVC 2018.

Another project also looks for repeated leaves in public olive leaf datasets, with a different method: [olive-leaf-vision](https://github.com/sfnsys710/olive-leaf-vision).

## Software

PyTorch, torchvision, scikit-learn, SciPy, OpenCV, NumPy, pandas, Matplotlib and Jupyter. The demo was animated with HyperFrames and GSAP.
