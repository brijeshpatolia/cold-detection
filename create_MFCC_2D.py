import pandas as pd
import numpy as np
import librosa, librosa.display, os, csv
import matplotlib.pyplot as plt

shift_orani="4"
augmentedSignals = "Data/COUGHVID_audio_pitch_shift_"+str(shift_orani)+"/"
labels_path = "Data/COUGHVID_labels_audio_pitch_shift_"+str(shift_orani)+".csv"
output_dir = "Data/COUGHVID_MFCC_2D/"
output_csv = "Data/COUGHVID_MFCC_2D.csv"

if not os.path.exists(output_dir):
    os.makedirs(output_dir)

train_csv = pd.read_csv(labels_path)
tot_rows = train_csv.shape[0]

header = ['filename', 'label']

with open(output_csv, 'w') as f:
    writer = csv.writer(f)
    writer.writerow(header)

for i in range(tot_rows):
    source = train_csv['uid'][i]
    file_name = augmentedSignals+source
    label =  train_csv['class'][i]
    
    y,sr = librosa.load(file_name, mono=True, duration=5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40) # Using 40 MFCCs
    
    # Pad or truncate to a fixed size (e.g., 40x216)
    if mfcc.shape[1] > 216:
        mfcc = mfcc[:, :216]
    else:
        pad_width = 216 - mfcc.shape[1]
        mfcc = np.pad(mfcc, pad_width=((0, 0), (0, pad_width)), mode='constant')

    npy_filename = os.path.join(output_dir, source.replace('.wav', '.npy'))
    np.save(npy_filename, mfcc)

    with open(output_csv, 'a') as f:
        writer = csv.writer(f)
        writer.writerow([npy_filename, label])
