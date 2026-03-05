import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split


def get_data(path):
    data_dir = Path(path)
    print(os.listdir(data_dir))

    img_paths = []
    labels = []
    patient_ids = []

    for patient in os.listdir(data_dir):
        patient_path = data_dir / patient
        if os.path.isdir(patient_path):
            for label in ['0', '1']:
                label_path = patient_path / label
                if os.path.exists(label_path):
                    for img in os.listdir(label_path):
                        image_path = label_path / img
                        
                        img_paths.append(image_path)
                        labels.append(int(label))
                        patient_ids.append(patient)
    return img_paths, labels, patient_ids

def create_df(img_paths, labels, patient_ids):
    df = pd.DataFrame({
    "image_paths": img_paths,
    "labels" : labels,
    "patient_IDS": patient_ids
    })
    
    patients = df['patient_IDS'].unique()

    train_patients, test_patients = train_test_split(patients, test_size=0.2, random_state=42)
    train_df = df[df['patient_IDS'].isin(train_patients)]
    test_df = df[df['patient_IDS'].isin(test_patients)]
    
    train_pat, val_path = train_test_split(train_patients, test_size=0.1, random_state=42)
    train_df = df[df['patient_IDS'].isin(train_pat)]
    val_df = df[df['patient_IDS'].isin(val_path)]
    
    train_df["image_paths"] = train_df["image_paths"].astype(str)
    val_df["image_paths"] = val_df["image_paths"].astype(str)
    test_df["image_paths"] = test_df["image_paths"].astype(str)
    
    return train_df, test_df, val_df