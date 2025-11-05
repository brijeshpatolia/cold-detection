# CovidCoughNet
CovidCoughNet: A new method based on convolutional neural networks and deep feature extraction using pitch-shifting data augmentation for covid-19 detection from cough, breath, and voice signals

This repository contains the used source code presented in the paper CovidCoughNet: A new method based on convolutional neural networks and deep feature extraction using pitch-shifting data augmentation for covid-19 detection from cough, breath, and voice signals.

We used COUGHVID and Coswara datasets. The following operations must be performed in order for the code to work properly:


- Extraction_data.py--> Used to extract compressed signals.

- pitch_Shift_Coswara.py and pitch_Shift_COUGHVID.py --> By providing resampling of the audio used to get better sound quality.

- create_MFCC.py --> Feature extraction techniques such as square energy (RMSE), spectral centroid (SC), spectral bandwidth (SB), spectral rolloff (SR), zero crossing rate (ZCR), and Mel frequency cepstral coefficients (MFCC) were used. The feature extraction techniques provide an efficient computational method for the application for which it is designed, as well as extracting important features from cough, breath, and voice signals.

- InceptionFireNet.py--> Proposed CNN-based deep feature extraction module

- DeepConvNet.py--> Covid-19 detection module

- train_Model--> Training the proposed methods

- test_Model.py--> Test phase

- metrics_visualization.py--> plotROCCurve, plotConfusionMatrix, and metrics

---

## Model Architectures

This repository provides several model architectures to demonstrate the evolution of the CovidCoughNet, from the classic CNN to models with attention mechanisms.

### 1. Classic CNN Models (1D)

These are the baseline 1D CNN models.

-   **`DeepConvNet.py`**: The main Covid-19 detection module.
-   **`InceptionFireNet.py`**: A CNN-based deep feature extraction module.

### 2. CNN Models with 1D Attention (Squeeze-and-Excitation)

These models augment the classic CNNs with a 1D Squeeze-and-Excitation (SE) block to learn the global importance of different regions in the 1D feature vector.

-   **`DeepConvNet_Attention.py`**: `DeepConvNet` with a 1D SE block.
-   **`InceptionFireNet_Attention.py`**: `InceptionFireNet` with a 1D SE block.

### 3. CNN Models with 2D Attention (Squeeze-and-Excitation)

These models are 2D versions of the CNNs, designed to work with 2D spectrogram data. They are augmented with a 2D Squeeze-and-Excitation (SE) block.

-   **`DeepConvNet_Attention_2D.py`**: A 2D version of `DeepConvNet` with a 2D SE block.
-   **`InceptionFireNet_Attention_2D.py`**: A 2D version of `InceptionFireNet` with a 2D SE block.

---

## Training the Models

The training process is different for the 1D and 2D models due to the different data formats they require.

### Training the 1D Models

The 1D models are trained on 1D feature vectors extracted from the audio files.

**Step 1: Generate 1D Features**

Run the `create_MFCC.py` script to extract 1D features from the audio files and save them in a CSV file.

```bash
python create_MFCC.py
```

This will create a CSV file (e.g., `Data/COUGHVID_data_new_audio_pitch_shift_4.csv`) containing the 1D feature vectors.

**Step 2: Train the 1D Models**

Run the `train_Model.py` script to train the 1D models. This script will train the `InceptionFireNet` and `DeepConvNet` models.

```bash
python train_Model.py
```

To train the models with the 1D attention mechanism, you will need to modify `train_Model.py` to import and use the models from `DeepConvNet_Attention.py` and `InceptionFireNet_Attention.py`.

### Training the 2D Models

The 2D models are trained on 2D spectrograms (MFCCs).

**Step 1: Generate 2D Spectrograms**

Run the `create_MFCC_2D.py` script to generate 2D MFCC spectrograms from the audio files. This script will save each spectrogram as a `.npy` file and create a CSV file to map the files to their labels.

```bash
python create_MFCC_2D.py
```

This will create a `Data/COUGHVID_MFCC_2D/` directory with the `.npy` files and a `Data/COUGHVID_MFCC_2D.csv` file.

**Step 2: Train the 2D Models**

Run the `train_Model_2D.py` script to train the 2D models. This script will train the `InceptionFireNet2D` and `DeepConvNet2D` models.

```bash
python train_Model_2D.py
```
