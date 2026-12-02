# CNNtention

CNNtention is a CS747 project at George Mason University that reproduces and demonstrates a
ResNet-20 image classifier augmented with multi-head attention (MHA) on CIFAR-10. This
Streamlit app runs the trained MHA model only; it does not train models.

## Results

| Model / result | CIFAR-10 test accuracy |
|---|---:|
| MHA (seed 0, 182 epochs) | 91.38% |
| MHA (3 seeds, mean ± standard deviation) | 91.05 ± 0.22% |
| ResNet-20 baseline (3 seeds) | 91.52 ± 0.04% |
| Paper-reported result | 91.06% |

The app loads a user-provided `state_dict` from `weights/mha_adam_seed0.pt`. No trained weights
are included in this repository.

## CIFAR-10 classes and image size

The model recognizes only these 10 classes:

`airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

Uploaded images are center-cropped to a square and resized to 32×32 pixels before inference.
Every image is assigned to one of the ten classes, even if it is not a CIFAR-10 object.

## Run locally

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Put the trained `mha_adam_seed0.pt` state-dict file in `weights/`.
3. Start the app:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Select **New app** in Streamlit Community Cloud.
2. Choose this repository, the `main` branch, and `app.py` as the app file.
3. Choose Python 3.11 and deploy.
4. Ensure `weights/mha_adam_seed0.pt` is available in the repository's `weights/` folder.

## References

- Paper: [CNNtention: CNN or Attention? Which does a better job and why?](https://arxiv.org/abs/2412.11657)
- Original authors' repository: [AttentionSeekers/CNNtention](https://github.com/AttentionSeekers/CNNtention)
