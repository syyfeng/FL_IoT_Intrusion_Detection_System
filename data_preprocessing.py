"""
data_preprocessing.py
---------------------
This file contains functions to load and preprocess the data.
It performs data reading, label mapping, encoding, normalization,
SMOTE oversampling, train-test splitting, and data partitioning.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE

def load_and_preprocess_data(data_file="CICIoMT2024.csv", num_samples_to_use=50000, batch_size=128):
    # ------------------ Load the Full Dataset ---------------------
    df_full = pd.read_csv(data_file)
    print(f"Total data rows loaded (excluding header): {df_full.shape[0]}")
    
    # ------------------ Inspect Original Labels ---------------------
    unique_labels = df_full['label'].unique()
    print("\nUnique categories in 'label':")
    print(unique_labels)
    
    # ------------------ Shuffle and Sample ---------------------
    df_shuffled = df_full.sample(frac=1, random_state=42).reset_index(drop=True)
    df = df_shuffled.iloc[:num_samples_to_use]
    
    print("\nDistribution of original labels in the 50,000 samples:")
    print(df['label'].value_counts())
    
    # ------------------ Define Label Mapping Function ---------------------
    def map_label(label):
        if "Benign" in label:
            return "Benign"
        elif "Recon" in label:
            return "Recon"
        elif "MQTT" in label:
            return "MQTT"
        elif "Spoofing" in label or "spoofing" in label:
            return "spoofing"
        elif "DoS" in label and "DDoS" not in label:
            return "DoS"
        elif "DDoS" in label:
            return "DDoS"
        else:
            return label  # Default: keep original
    
    # ------------------ Map and Display Mapped Labels ---------------------
    df.loc[:, 'label'] = df['label'].apply(map_label)
    print("\nMapped labels and their counts (6 categories):")
    print(df['label'].value_counts())
    
    # ------------------ Encode Labels ---------------------
    le = LabelEncoder()
    df.loc[:, 'label'] = le.fit_transform(df['label'])
    print("\nEncoded label distribution:")
    print(df['label'].value_counts())
    
    # ------------------ Feature Extraction ---------------------
    features = df.drop(columns=['label']).values.astype(np.float32)
    labels = df['label'].values.astype(np.int64)
    
    # Replace NaN and infinite values.
    features = np.nan_to_num(features, nan=0.0,
                               posinf=np.finfo(np.float32).max/10,
                               neginf=np.finfo(np.float32).min/10)
    features = np.clip(features, a_min=-1e10, a_max=1e10)
    
    # Normalize features.
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    
    # ------------------ Ensure Minimum Samples Per Class ---------------------
    unique_vals, counts = np.unique(labels, return_counts=True)
    print("\nOriginal class counts (after encoding):", dict(zip(unique_vals, counts)))
    for cls, count in zip(unique_vals, counts):
        if count < 2:
            cls_mask = (labels == cls)
            duplicate_features = features[cls_mask]
            duplicate_labels = labels[cls_mask]
            features = np.concatenate([features, duplicate_features], axis=0)
            labels = np.concatenate([labels, duplicate_labels], axis=0)
    unique_vals, counts = np.unique(labels, return_counts=True)
    print("Updated class counts:", dict(zip(unique_vals, counts)))
    
    # ------------------ SMOTE Oversampling ---------------------
    smote = SMOTE(random_state=42, k_neighbors=1)
    features_res, labels_res = smote.fit_resample(features, labels)
    print("\nAfter SMOTE, class distribution:")
    print(np.bincount(labels_res))
    
    # Convert processed data to PyTorch tensors.
    features_tensor = torch.tensor(features_res)
    labels_tensor = torch.tensor(labels_res)
    
    # ------------------ Train-Test Split ---------------------
    total_data = features_tensor.shape[0]
    train_ratio = 0.9
    train_size = int(train_ratio * total_data)
    perm = torch.randperm(total_data)
    train_indices = perm[:train_size]
    test_indices = perm[train_size:]
    train_data_full = features_tensor[train_indices]
    train_labels_full = labels_tensor[train_indices]
    test_data_full = features_tensor[test_indices]
    test_labels_full = labels_tensor[test_indices]
    
    # ------------------ Partition Data Among Devices ---------------------
    def partition_data(data, labels, num_devices, scenario="ideal"):
        device_data = []
        device_labels = []
        if scenario == "ideal":
            num_samples = data.shape[0]
            samples_per_device = num_samples // num_devices
            indices = torch.randperm(num_samples)
            for i in range(num_devices):
                idx = indices[i*samples_per_device:(i+1)*samples_per_device]
                device_data.append(data[idx])
                device_labels.append(labels[idx])
        elif scenario == "practical":
            unique_labels = torch.unique(labels)
            for i in range(num_devices):
                selected_classes = np.random.choice(unique_labels.numpy(), size=2, replace=False)
                mask = torch.isin(labels, torch.tensor(selected_classes))
                d_data = data[mask]
                d_labels = labels[mask]
                num_device_samples = max(50, int(0.2 * d_data.shape[0]))
                perm_idx = torch.randperm(d_data.shape[0])[:num_device_samples]
                device_data.append(d_data[perm_idx])
                device_labels.append(d_labels[perm_idx])
        return device_data, device_labels

    num_devices = 50
    device_train_data, device_train_labels = partition_data(train_data_full, train_labels_full, num_devices, scenario="practical")
    
    # ------------------ DataLoaders ---------------------
    test_dataset = TensorDataset(test_data_full, test_labels_full)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    train_dataset = TensorDataset(train_data_full, train_labels_full)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    
    # ------------------ Shared Data for Knowledge Distillation ---------------------
    # Each device contributes 1% of its local data.
    shared_data_list = []
    for data in device_train_data:
        num_samples = data.shape[0]
        num_shared = max(1, int(0.01 * num_samples))
        indices = torch.randperm(num_samples)[:num_shared]
        shared_data_list.append(data[indices])
    shared_data = torch.cat(shared_data_list, dim=0)
    
    # ------------------ Final Information ---------------------
    input_dim = features_tensor.shape[1]
    num_classes = len(np.unique(labels_tensor.numpy()))
    print(f"Determined number of classes: {num_classes}")
    
    return {
        "train_data_full": train_data_full,
        "train_labels_full": train_labels_full,
        "test_data_full": test_data_full,
        "test_labels_full": test_labels_full,
        "device_train_data": device_train_data,
        "device_train_labels": device_train_labels,
        "train_loader": train_loader,
        "test_loader": test_loader,
        "shared_data": shared_data,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "num_devices": num_devices
    }
