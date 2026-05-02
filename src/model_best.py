"""
model_best.py — ISL Recognition Model (3D Dual-Hand + Landmark Cutout)

Uses 3D MediaPipe landmarks + bone geometry (158 dims/hand, 316 total).
Implements Landmark Cutout augmentation for occlusion robustness.

Usage:
    uv run python src/collect_data.py --data_dir ./data/Indian
    uv run python src/model_best.py --mode train
    uv run python src/model_best.py --mode ui
    uv run python src/model_best.py --mode live
"""

import os
import math
import time
import random
import argparse
import threading
import queue
import collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from PIL import Image
import gradio as gr

try:
    import onnxruntime as ort
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

# Suppress MediaPipe C++ Warnings
os.environ['GLOG_minloglevel'] = '2'

import cv2
import urllib.request as _urllib_request
import mediapipe as _mp


# ── Helpers ──────────────────────────────────────────────────────────
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Bone & Angle Definitions ────────────────────────────────────────
BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

JOINT_ANGLES = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
]

# 3D dimensions: 63 + 60 + 20 + 15 = 158 per hand
SINGLE_HAND_DIM = 158
FEATURE_DIM = SINGLE_HAND_DIM * 2  # 316


# ── 3D Feature Extraction ───────────────────────────────────────────
def compute_single_hand_features_3d(landmarks_3d):
    """158-dim feature vector from 21 (x, y, z) landmarks."""
    lm = np.array(landmarks_3d, dtype=np.float32)  # (21, 3)
    wrist = lm[0].copy()
    lm_c = lm - wrist
    scale = max(np.max(np.linalg.norm(lm_c, axis=1)), 1e-6)
    lm_n = lm_c / scale

    coords = lm_n.flatten()  # 63

    bone_vecs, bone_lens = [], []
    for a, b in BONES:
        v = lm_n[b] - lm_n[a]  # 3D vector
        bone_vecs.extend(v.tolist())
        bone_lens.append(float(np.linalg.norm(v)))  # 3D euclidean

    angles = []
    for a, b, c in JOINT_ANGLES:
        v1 = lm_n[a] - lm_n[b]
        v2 = lm_n[c] - lm_n[b]
        dot = np.dot(v1, v2)
        norms = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
        angles.append(math.acos(float(np.clip(dot / norms, -1, 1))))

    return np.concatenate([coords, bone_vecs, bone_lens, angles]).astype(np.float32)


def compute_both_hands_features_3d(hands_landmarks_3d):
    """316-dim: hand1 (158) + hand2 (158, zero if missing)."""
    h1 = compute_single_hand_features_3d(hands_landmarks_3d[0])
    h2 = (compute_single_hand_features_3d(hands_landmarks_3d[1])
           if len(hands_landmarks_3d) >= 2
           else np.zeros(SINGLE_HAND_DIM, dtype=np.float32))
    return np.concatenate([h1, h2])


# ── Removed Manual Rule-Based Classification (fallback) ─────────────
# The NN architecture has been upgraded to a Graph Convolutional Network (GCN).
# The manual geometric fallback rules and their associated helpers have been removed
# because the GCN naturally handles complex topologies without brittle if/else logic.


# ── Landmark Cutout Augmentation ─────────────────────────────────────
# Map each finger to its feature indices within a 158-dim single-hand vector.
# Layout: coords[0:63], bone_vecs[63:123], bone_lens[123:143], angles[143:158]

def _build_finger_masks():
    """
    Precompute the feature indices belonging to each of the 5 fingers + wrist.
    Returns dict: finger_name → list of indices in the 158-dim vector.
    """
    finger_landmarks = {
        "thumb":  [1, 2, 3, 4],
        "index":  [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring":   [13, 14, 15, 16],
        "pinky":  [17, 18, 19, 20],
    }
    finger_bones = {
        "thumb":  [0, 1, 2, 3],
        "index":  [4, 5, 6, 7],
        "middle": [8, 9, 10, 11],
        "ring":   [12, 13, 14, 15],
        "pinky":  [16, 17, 18, 19],
    }
    finger_angles = {
        "thumb":  [0, 1, 2],
        "index":  [3, 4, 5],
        "middle": [6, 7, 8],
        "ring":   [9, 10, 11],
        "pinky":  [12, 13, 14],
    }

    masks = {}
    for name in finger_landmarks:
        indices = []
        # Coordinate indices (each landmark → 3 values: x, y, z)
        for lm_id in finger_landmarks[name]:
            indices.extend([lm_id * 3, lm_id * 3 + 1, lm_id * 3 + 2])
        # Bone vector indices (each bone → 3 values: dx, dy, dz)
        for bone_id in finger_bones[name]:
            base = 63 + bone_id * 3
            indices.extend([base, base + 1, base + 2])
        # Bone length indices (1 value per bone)
        for bone_id in finger_bones[name]:
            indices.append(123 + bone_id)
        # Angle indices (1 value per joint)
        for angle_id in finger_angles[name]:
            indices.append(143 + angle_id)
        masks[name] = indices
    return masks


FINGER_MASKS = _build_finger_masks()
FINGER_NAMES = list(FINGER_MASKS.keys())


class AugmentedDataset(Dataset):
    """
    Wraps a TensorDataset and applies Landmark Cutout during training.

    With probability `cutout_prob`, randomly selects 1-3 finger clusters
    from one or both hands and zeros out all features belonging to those
    fingers. This simulates physical hand occlusion.

    Optionally adds Gaussian noise to remaining features for extra
    regularization.
    """

    def __init__(self, base_dataset, augment=True, cutout_prob=0.3,
                 max_fingers=3, noise_std=0.02):
        self.base = base_dataset
        self.augment = augment
        self.cutout_prob = cutout_prob
        self.max_fingers = max_fingers
        self.noise_std = noise_std
        
        # Precompute class indices for MixUp (Temporal Proxy)
        if self.augment:
            self.class_indices = {}
            for i, (_, label) in enumerate(self.base):
                l = label.item()
                if l not in self.class_indices:
                    self.class_indices[l] = []
                self.class_indices[l].append(i)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]

        if self.augment and random.random() < self.cutout_prob:
            x = x.clone()
            n_fingers = random.randint(1, self.max_fingers)
            fingers = random.sample(FINGER_NAMES, n_fingers)

            for finger in fingers:
                mask_indices = FINGER_MASKS[finger]
                if random.random() < 0.7:  
                    for i in mask_indices: x[i] = 0.0
                if random.random() < 0.5:  
                    for i in mask_indices:
                        if SINGLE_HAND_DIM + i < x.shape[0]:
                            x[SINGLE_HAND_DIM + i] = 0.0

        if self.augment:
            # 1. MixUp / Temporal Proxy (Blend with another frame of same gesture)
            if random.random() < 0.3:
                idx2 = random.choice(self.class_indices[y.item()])
                x2, _ = self.base[idx2]
                alpha = random.uniform(0.6, 0.9)
                x = alpha * x + (1 - alpha) * x2

            # 2. 3D Affine Transformations
            if random.random() < 0.5:
                theta_x = random.uniform(-0.3, 0.3)
                theta_y = random.uniform(-0.3, 0.3)
                theta_z = random.uniform(-0.3, 0.3)
                scale = random.uniform(0.8, 1.2)
                
                Rx = torch.tensor([[1, 0, 0], [0, math.cos(theta_x), -math.sin(theta_x)], [0, math.sin(theta_x), math.cos(theta_x)]], dtype=torch.float32)
                Ry = torch.tensor([[math.cos(theta_y), 0, math.sin(theta_y)], [0, 1, 0], [-math.sin(theta_y), 0, math.cos(theta_y)]], dtype=torch.float32)
                Rz = torch.tensor([[math.cos(theta_z), -math.sin(theta_z), 0], [math.sin(theta_z), math.cos(theta_z), 0], [0, 0, 1]], dtype=torch.float32)
                R = Rz @ Ry @ Rx

                x = x.clone()
                vecs1 = x[0:126].view(-1, 3)
                x[0:126] = ((vecs1 @ R.T) * scale).view(-1)
                if x.shape[0] >= 316:
                    vecs2 = x[158:284].view(-1, 3)
                    x[158:284] = ((vecs2 @ R.T) * scale).view(-1)

            # 3. Targeted Noise Injection (Angles only)
            if self.noise_std > 0:
                noise_mask = torch.zeros_like(x)
                noise_mask[126:158] = 1.0  # Hand 1 angles
                if x.shape[0] >= 316:
                    noise_mask[284:316] = 1.0  # Hand 2 angles
                x = x + torch.randn_like(x) * self.noise_std * noise_mask

        return x, y

class SequenceDataset(Dataset):
    """Wraps AugmentedDataset to generate fake rolling sequences for LSTM training."""
    def __init__(self, base_dataset, seq_length=8, augment=True, cutout_prob=0.3, max_fingers=3, noise_std=0.02):
        self.aug_dataset = AugmentedDataset(base_dataset, augment, cutout_prob, max_fingers, noise_std)
        self.seq_length = seq_length
        
    def __len__(self):
        return len(self.aug_dataset)
        
    def __getitem__(self, idx):
        frames = []
        _, y = self.aug_dataset.base[idx]
        for _ in range(self.seq_length):
            if self.aug_dataset.augment and random.random() < 0.5:
                # Randomly sample another frame of the same gesture to simulate motion
                same_class_idx = random.choice(self.aug_dataset.class_indices[y.item()])
                x_aug, _ = self.aug_dataset[same_class_idx]
            else:
                x_aug, _ = self.aug_dataset[idx]
            frames.append(x_aug)
        return torch.stack(frames), y


# ── Model ────────────────────────────────────────────────────────────
def build_dual_hand_adj():
    edges = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20)]
    adj1 = np.zeros((21, 21), dtype=np.float32)
    for i, j in edges:
        adj1[i, j] = 1.0; adj1[j, i] = 1.0
    for i in range(21):
        adj1[i, i] = 1.0
    adj = np.zeros((42, 42), dtype=np.float32)
    adj[:21, :21] = adj1
    adj[21:, 21:] = adj1
    D = np.diag(np.sum(adj, axis=1) ** (-0.5))
    adj_norm = D @ adj @ D
    return torch.tensor(adj_norm, dtype=torch.float32)

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x, adj):
        import torch.nn.functional as F
        support = torch.matmul(adj, x)
        out = self.linear(support) + self.bias
        return F.relu(out)

class DualHandGCN(nn.Module):
    """Graph Convolutional Network (GCN) for 3D dual-hand gesture classification."""
    def __init__(self, num_classes=35, input_dim=None): # input_dim accepted for legacy compatibility
        super().__init__()
        self.register_buffer('adj', build_dual_hand_adj())
        
        self.gcn1 = GCNLayer(3, 64)
        self.gcn2 = GCNLayer(64, 128)
        self.gcn3 = GCNLayer(128, 256)
        
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward_features(self, features_316):
        import torch.nn.functional as F
        h1_coords = features_316[:, 0:63].view(-1, 21, 3)
        h2_coords = features_316[:, 158:221].view(-1, 21, 3)
        x = torch.cat([h1_coords, h2_coords], dim=1)
        
        x = self.gcn1(x, self.adj)
        x = self.gcn2(x, self.adj)
        x = self.gcn3(x, self.adj)
        
        x = x.mean(dim=1)
        latent = F.relu(self.fc1(x))
        return latent

    def forward(self, features_316):
        latent = self.forward_features(features_316)
        x = self.dropout(latent)
        out = self.fc2(x)
        return out

class TemporalGCN(nn.Module):
    """Spatial-Temporal GCN using DualHandGCN + Bidirectional LSTM."""
    def __init__(self, num_classes=35, seq_length=8):
        super().__init__()
        self.seq_length = seq_length
        self.gcn = DualHandGCN(num_classes=num_classes)
        # 128 is the latent output size of DualHandGCN
        self.lstm = nn.LSTM(input_size=128, hidden_size=64, num_layers=1, 
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, num_classes) # 64 * 2 = 128
        
    def forward_features(self, sequences_316):
        # sequences_316 shape: (Batch, SeqLen, 316)
        B, T, D = sequences_316.shape
        x_flat = sequences_316.view(B * T, D)
        latent_flat = self.gcn.forward_features(x_flat) 
        
        latent_seq = latent_flat.view(B, T, 128)
        lstm_out, _ = self.lstm(latent_seq) 
        
        final_latent = lstm_out[:, -1, :] 
        return final_latent

    def forward(self, sequences_316):
        latent = self.forward_features(sequences_316)
        out = self.fc(latent)
        return out

class GestureGenerator(nn.Module):
    """Generates synthetic 316D hand skeleton features from random noise + class labels."""
    def __init__(self, latent_dim=128, out_dim=316, num_classes=36):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, out_dim),
            nn.Tanh()  # Output range roughly [-1, 1] matching scaled coordinates
        )
        
    def forward(self, noise, labels):
        c = self.label_emb(labels)
        x = torch.cat([noise, c], dim=-1)
        return self.model(x)

class GestureDiscriminator(nn.Module):
    """Discriminates between real hand skeletons and GAN-generated skeletons."""
    def __init__(self, in_dim=316, num_classes=36):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, num_classes)
        self.model = nn.Sequential(
            nn.Linear(in_dim + num_classes, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, features, labels):
        c = self.label_emb(labels)
        x = torch.cat([features, c], dim=-1)
        return self.model(x)

# ── Training ─────────────────────────────────────────────────────────
WEIGHTS_FILE = "./models/best_isl_gcn_model.pth"
DATA_DIR = "./data/landmark_data"


def train_gan(data_dir: str = DATA_DIR):
    device = get_device()
    print(f"[INIT] Device: {device}")

    features_path = os.path.join(data_dir, "features_train.npy")
    labels_path = os.path.join(data_dir, "labels_train.npy")
    classes_path = os.path.join(data_dir, "class_names.npy")

    if not os.path.exists(features_path):
        print(f"[ERROR] {features_path} not found. Run collect_data.py first.")
        return

    print("[DATA] Loading real data to train GAN...")
    X = np.load(features_path)
    y = np.load(labels_path)
    class_names = np.load(classes_path)
    num_classes = len(class_names)
    
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    gen = GestureGenerator(num_classes=num_classes).to(device)
    disc = GestureDiscriminator(num_classes=num_classes).to(device)
    
    opt_g = optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
    opt_d = optim.Adam(disc.parameters(), lr=0.0002, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    
    epochs = 150
    print(f"[GAN] Training GAN for {epochs} epochs...")
    for epoch in range(epochs):
        for i, (imgs, labels) in enumerate(dataloader):
            batch_size = imgs.shape[0]
            valid = torch.ones(batch_size, 1, device=device)
            fake = torch.zeros(batch_size, 1, device=device)
            
            real_imgs = imgs.to(device)
            labels = labels.to(device)
            
            # Train Discriminator
            opt_d.zero_grad()
            z = torch.randn(batch_size, 128, device=device)
            gen_imgs = gen(z, labels)
            
            real_loss = criterion(disc(real_imgs, labels), valid)
            fake_loss = criterion(disc(gen_imgs.detach(), labels), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            opt_d.step()
            
            # Train Generator
            opt_g.zero_grad()
            g_loss = criterion(disc(gen_imgs, labels), valid)
            g_loss.backward()
            opt_g.step()
            
        if (epoch+1) % 25 == 0:
            print(f"[GAN] Epoch {epoch+1}/{epochs} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
            
    print("[GAN] Generating Synthetic Dataset...")
    gen.eval()
    samples_per_class = 200
    syn_X, syn_y = [], []
    with torch.no_grad():
        for c in range(num_classes):
            z = torch.randn(samples_per_class, 128, device=device)
            lbls = torch.full((samples_per_class,), c, dtype=torch.long, device=device)
            gen_imgs = gen(z, lbls)
            syn_X.append(gen_imgs.cpu().numpy())
            syn_y.append(lbls.cpu().numpy())
            
    syn_X = np.concatenate(syn_X, axis=0)
    syn_y = np.concatenate(syn_y, axis=0)
    
    out_path = os.path.join(data_dir, "synthetic_features.npy")
    out_path_y = os.path.join(data_dir, "synthetic_labels.npy")
    np.save(out_path, syn_X)
    np.save(out_path_y, syn_y)
    print(f"[GAN] [OK] Saved {syn_X.shape[0]} synthetic samples to {out_path}!")

def train_model(data_dir: str = DATA_DIR):
    device = get_device()
    print(f"[INIT] Device: {device}")

    # Load Train split
    train_features_path = os.path.join(data_dir, "features_train.npy")
    train_labels_path = os.path.join(data_dir, "labels_train.npy")
    classes_path = os.path.join(data_dir, "class_names.npy")

    if not os.path.exists(train_features_path):
        print(f"[ERROR] {train_features_path} not found. Run collect_data.py first.")
        return

    print("[DATA] Loading 3D dual-hand landmark+bone features …")
    X_train = np.load(train_features_path)
    y_train = np.load(train_labels_path)
    class_names = np.load(classes_path)
    
    # Merge Synthetic Data into Training set if available
    syn_features_path = os.path.join(data_dir, "synthetic_features.npy")
    syn_labels_path = os.path.join(data_dir, "synthetic_labels.npy")
    if os.path.exists(syn_features_path):
        print("[DATA] Found GAN Synthetic Data! Merging with training data...")
        syn_X = np.load(syn_features_path)
        syn_y = np.load(syn_labels_path)
        X_train = np.concatenate([X_train, syn_X], axis=0)
        y_train = np.concatenate([y_train, syn_y], axis=0)
        
    # Load Validation split
    val_features_path = os.path.join(data_dir, "features_val.npy")
    val_labels_path = os.path.join(data_dir, "labels_val.npy")
    X_val = np.load(val_features_path) if os.path.exists(val_features_path) else None
    y_val = np.load(val_labels_path) if os.path.exists(val_labels_path) else None

    num_classes = len(class_names)
    print(f"[DATA] Train: {X_train.shape[0]} samples | Val: {X_val.shape[0] if X_val is not None else 0} samples")
    print(f"[DATA] Feature layout: {SINGLE_HAND_DIM} dims/hand × 2 = {X_train.shape[1]}")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    train_base = TensorDataset(X_train_t, y_train_t)

    if X_val is not None:
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.long)
        val_base = TensorDataset(X_val_t, y_val_t)
    else:
        # Fallback to empty if no validation set found (unlikely given new structure)
        val_base = train_base 
    
    print(f"[DATA] Final Splits → train={len(train_base)}, val={len(val_base)}")

    # Wrap train set with Landmark Cutout augmentation and Sequence formatting
    train_ds = SequenceDataset(train_base, augment=True, seq_length=8)
    val_ds = SequenceDataset(val_base, augment=False, seq_length=8)
    print("[AUGMENT] Landmark Cutout & MixUp Sequence enabled: seq_len=8")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, pin_memory=pin)

    print(f"[MODEL] Building TemporalGCN (Spatial-Temporal LSTM over GCN) …")
    model = TemporalGCN(num_classes=num_classes, seq_length=8).to(device)
    total_p = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] Input dim: {X_train.shape[1]} | Params: {total_p:,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=1e-6)

    best_val_acc = 0.0
    patience, wait = 15, 0
    epochs = 100
    print(f"[TRAIN] Training up to {epochs} epochs …\n")

    for epoch in range(epochs):
        t0 = time.time()

        model.train()
        correct, total = 0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            _, pred = out.max(1)
            total += y_batch.size(0)
            correct += pred.eq(y_batch).sum().item()
        train_acc = 100 * correct / total

        model.eval()
        v_correct, v_total, v_loss = 0, 0, 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                v_loss += criterion(out, y_batch).item()
                _, pred = out.max(1)
                v_total += y_batch.size(0)
                v_correct += pred.eq(y_batch).sum().item()
        val_acc = 100 * v_correct / v_total
        val_loss = v_loss / len(val_loader)

        scheduler.step()
        elapsed = time.time() - t0

        if (epoch + 1) % 5 == 0 or epoch == 0 or val_acc > best_val_acc:
            gap = train_acc - val_acc
            print(f"  Epoch {epoch+1:3d}/{epochs} | "
                  f"train={train_acc:.1f}% val={val_acc:.1f}% gap={gap:.1f}% | "
                  f"loss={val_loss:.4f} lr={optimizer.param_groups[0]['lr']:.2e} | "
                  f"{elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "model_type": "TemporalGCN",
                "num_classes": num_classes,
                "input_dim": X_train.shape[1],
                "class_names": class_names.tolist(),
            }, WEIGHTS_FILE)
            print(f"  ✅ Best model saved ({val_acc:.2f}%)")
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  🛑 Early stopping at epoch {epoch+1}")
                break

    print(f"\n[DONE] Best validation accuracy: {best_val_acc:.2f}%")

    print("[LATENT] Computing Latent Memory Bank for K-NN Fallback...")
    model.load_state_dict(torch.load(WEIGHTS_FILE, map_location=device)["model_state"])
    model.eval()
    latents = []
    labels_list = []
    with torch.no_grad():
        for X_batch, y_batch in DataLoader(val_ds, batch_size=256, shuffle=False):
            X_batch = X_batch.to(device)
            latent = model.forward_features(X_batch)
            latents.append(latent.cpu())
            labels_list.append(y_batch.cpu())
    
    latent_bank = torch.cat(latents, dim=0)
    label_bank = torch.cat(labels_list, dim=0)
    bank_path = WEIGHTS_FILE.replace(".pth", "_latent_bank.pth")
    torch.save({"latents": latent_bank, "labels": label_bank}, bank_path)
    print(f"[LATENT] Saved Latent Bank ({latent_bank.shape[0]} samples) -> {bank_path}")


# ── MediaPipe Detector (cached, dual API) ────────────────────────────
_cached = {}

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(__file__), ".cache", "hand_landmarker.task")


def _load(device):
    if "model" in _cached:
        return _cached["model"], _cached["class_names"]
        
    onnx_path = WEIGHTS_FILE.replace(".pth", ".onnx")
    if HAS_ONNX and os.path.exists(onnx_path):
        print(f"[INFO] Found ONNX model at {onnx_path}, loading optimized engine...")
        providers = ['CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        ckpt = torch.load(WEIGHTS_FILE, map_location=device, weights_only=False)
        _cached["model"] = session
        _cached["class_names"] = ckpt.get("class_names", [])
        _cached["is_onnx"] = True
        return session, _cached["class_names"]

    bank_path = WEIGHTS_FILE.replace(".pth", "_latent_bank.pth")
    if os.path.exists(bank_path):
        _cached["latent_bank"] = torch.load(bank_path, map_location=device, weights_only=False)

    print(f"[INFO] Loading PyTorch model from {WEIGHTS_FILE}...")
    ckpt = torch.load(WEIGHTS_FILE, map_location=device, weights_only=False)
    model_type = ckpt.get("model_type", "DualHandGCN")
    num_classes = ckpt.get("num_classes", 36)
    
    if model_type == "TemporalGCN":
        m = TemporalGCN(num_classes=num_classes)
    else:
        m = DualHandGCN(num_classes=num_classes)
        
    m.load_state_dict(ckpt["model_state"])
    m.to(device).eval()
    _cached["model"] = m
    _cached["class_names"] = ckpt.get("class_names", [])
    _cached["is_onnx"] = False
    return m, _cached["class_names"]


def _get_detector():
    if "detector" in _cached:
        return _cached["api_type"], _cached["detector"]
    try:
        det = _mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=2,
            min_detection_confidence=0.3)
        _cached["api_type"], _cached["detector"] = "legacy", det
        return "legacy", det
    except (AttributeError, ImportError):
        pass

    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        _urllib_request.urlretrieve(MODEL_URL, MODEL_PATH)
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import (
        HandLandmarker, HandLandmarkerOptions, RunningMode)
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        num_hands=2, min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3, running_mode=RunningMode.IMAGE)
    det = HandLandmarker.create_from_options(options)
    _cached["api_type"], _cached["detector"] = "tasks", det
    return "tasks", det


def _detect_hands_3d(img_rgb_np, api_type, detector):
    """Detect up to 2 hands. Returns list of [(x,y,z)...] per hand."""
    if api_type == "legacy":
        result = detector.process(img_rgb_np)
        if not result.multi_hand_landmarks:
            return []
        return [[(lm.x, lm.y, lm.z) for lm in h.landmark]
                for h in result.multi_hand_landmarks[:2]]
    else:
        mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=img_rgb_np)
        result = detector.detect(mp_image)
        if not result.hand_landmarks:
            return []
        source = (result.hand_world_landmarks
                  if result.hand_world_landmarks else result.hand_landmarks)
        return [[(lm.x, lm.y, lm.z) for lm in h] for h in source[:2]]


def _detect_hands_2d(img_rgb_np, api_type, detector):
    """Detect up to 2 hands. Returns list of [(x,y)...] for drawing only."""
    if api_type == "legacy":
        result = detector.process(img_rgb_np)
        if not result.multi_hand_landmarks:
            return []
        return [[(lm.x, lm.y) for lm in h.landmark]
                for h in result.multi_hand_landmarks[:2]]
    else:
        mp_image = _mp.Image(image_format=_mp.ImageFormat.SRGB, data=img_rgb_np)
        result = detector.detect(mp_image)
        if not result.hand_landmarks:
            return []
        return [[(lm.x, lm.y) for lm in h] for h in result.hand_landmarks[:2]]


# ── Inference (Gradio) ───────────────────────────────────────────────
def predict(image):
    if image is None:
        return {"Error — upload an image": 1.0}
    device = get_device()
    try:
        model, class_names = _load(device)
    except FileNotFoundError:
        return {"Error — train the model first (--mode train)": 1.0}

    if isinstance(image, Image.Image):
        img_np = np.array(image.convert("RGB"))
    else:
        img_np = np.array(image)
        if img_np.ndim == 2:
            img_np = np.stack([img_np] * 3, axis=-1)

    api_type, detector = _get_detector()
    hands_3d = _detect_hands_3d(img_np, api_type, detector)
    if not hands_3d:
        return {"No hand detected — try a clearer image": 1.0}

    features = compute_both_hands_features_3d(hands_3d)
    latent_vec = None
    if _cached.get("is_onnx", False):
        session = _cached["model"]
        model_type = _cached.get("model_type", "DualHandGCN")
        
        if model_type == "TemporalGCN":
            # For ONNX TemporalGCN, we need (Batch, SeqLen=8, Dim)
            input_data = features.astype(np.float32).reshape(1, 1, -1)
            input_data = np.repeat(input_data, 8, axis=1)
        else:
            input_data = features.astype(np.float32).reshape(1, -1)
            
        ort_inputs = {session.get_inputs()[0].name: input_data}
        out = session.run(None, ort_inputs)[0]
        probs = torch.softmax(torch.tensor(out), dim=1)
    else:
        m = _cached["model"]
        if isinstance(m, TemporalGCN):
            tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 8, 1).to(device)
        else:
            tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
            
        with torch.no_grad():
            latent_vec = m.forward_features(tensor)
            probs = torch.softmax(m(tensor), dim=1)

    top5_p, top5_i = probs.topk(5)
    
    # K-NN Latent Fallback
    if top5_p[0][0].item() < 0.60 and "latent_bank" in _cached and latent_vec is not None:
        bank = _cached["latent_bank"]
        dists = torch.cdist(latent_vec.cpu(), bank["latents"])
        nn_idx = dists.argmin().item()
        fallback_class = class_names[bank["labels"][nn_idx].item()]
        
        result = {f"{fallback_class} (KNN)": 0.61}
        for j in range(4):
            if class_names[top5_i[0][j].item()] != fallback_class:
                result[class_names[top5_i[0][j].item()]] = float(top5_p[0][j])
    else:
        result = {class_names[top5_i[0][j].item()]: float(top5_p[0][j]) for j in range(5)}
    
    return result


def _predict_stream_hold_then_show(image, hold_state: dict, text_state: str):
    """
    Gradio webcam streaming callback:
    - runs prediction every frame
    - only returns the prediction once the same top-1 class is held for ~5 seconds
    - otherwise returns a blank/placeholder output
    """
    HOLD_SECONDS = 2.0
    SHOW_SECONDS = 2.0
    MIN_CONF_FOR_HOLD = 0.70  # 70%+
    COOLDOWN_SECONDS = 0.25

    if hold_state is None:
        hold_state = {}
    hold_state.setdefault("hold_pred", None)
    hold_state.setdefault("hold_started_at", None)
    hold_state.setdefault("last_confirmed_pred", None)
    hold_state.setdefault("last_confirmed_at", 0.0)
    hold_state.setdefault("show_until", 0.0)
    hold_state.setdefault("show_label", None)

    if text_state is None:
        text_state = ""

    now = time.time()

    # If we're currently in the "show confirmed result" window, keep showing it.
    if hold_state["show_label"] is not None and now < float(hold_state["show_until"]):
        return hold_state["show_label"], hold_state, f"Showing result… {(hold_state['show_until'] - now):.1f}s", text_state, text_state
    # Window expired → clear
    if hold_state["show_label"] is not None and now >= float(hold_state["show_until"]):
        hold_state["show_label"] = None
        hold_state["show_until"] = 0.0

    label_dict = predict(image)  # top-5 dict or error/no-hand dict

    # Handle "no hand"/errors: reset hold and don't show predictions
    if (
        not label_dict
        or any(k.startswith("Error") or k.startswith("No hand") for k in label_dict.keys())
    ):
        hold_state["hold_pred"] = None
        hold_state["hold_started_at"] = None
        return {}, hold_state, "Show your hand clearly in the frame…", text_state, text_state

    # Get top-1
    top1_pred = max(label_dict.items(), key=lambda kv: kv[1])[0]
    top1_conf = float(label_dict[top1_pred])  # 0..1

    eligible = top1_conf >= MIN_CONF_FOR_HOLD

    if eligible:
        if top1_pred != hold_state["hold_pred"]:
            hold_state["hold_pred"] = top1_pred
            hold_state["hold_started_at"] = now
        hold_elapsed = now - (hold_state["hold_started_at"] or now)
    else:
        hold_state["hold_pred"] = None
        hold_state["hold_started_at"] = None
        hold_elapsed = 0.0

    confirmed = False
    if eligible and hold_state["hold_pred"] == top1_pred and hold_elapsed >= HOLD_SECONDS:
        if (top1_pred != hold_state["last_confirmed_pred"]) or ((now - hold_state["last_confirmed_at"]) >= COOLDOWN_SECONDS):
            confirmed = True
            hold_state["last_confirmed_pred"] = top1_pred
            hold_state["last_confirmed_at"] = now
            # "Submit" moment for the WebUI:
            print(f"[UI CONFIRMED] {top1_pred} ({top1_conf*100:.1f}%)")

    if confirmed:
        hold_state["show_label"] = label_dict
        hold_state["show_until"] = now + SHOW_SECONDS
        # Reset hold so the user can do the next sign cleanly
        hold_state["hold_pred"] = None
        hold_state["hold_started_at"] = None
        text_state = f"{text_state}{top1_pred}"
        return label_dict, hold_state, f"✅ CONFIRMED: {top1_pred}", text_state, text_state

    if eligible and hold_state["hold_pred"] == top1_pred:
        remaining = max(0.0, HOLD_SECONDS - hold_elapsed)
        return label_dict, hold_state, f"⏳ Hold steady… {remaining:.1f}s ({top1_conf*100:.1f}%)", text_state, text_state

    return label_dict, hold_state, f"🔍 Show sign steadily (target: {int(MIN_CONF_FOR_HOLD*100)}%)", text_state, text_state


# ── Gradio UI ────────────────────────────────────────────────────────
def launch_ui():
    import base64
    from io import BytesIO
    from fastapi import Request as _Request
    from fastapi.responses import JSONResponse as _JSONResponse
    from fastapi.middleware.cors import CORSMiddleware as _CORSMiddleware
    from fastapi.staticfiles import StaticFiles as _StaticFiles

    _FOOTER_CSS = """
    /* ── Hide Gradio footer & clutter ── */
    footer { display:none !important; }
    .gradio-container .footer { display:none !important; }
    .show-api { display:none !important; }
    .built-with { display:none !important; }

    /* ── Theme variables: 2026 DEEP BRONZE ── */
    :root {
        --bg-color: #05070A;
        --panel-color: #0D1117;
        --card-color: #1C1917;
        --text-color: #F8FAFC;
        --subdued-text: #94A3B8;
        --accent-color: #D97706;
        --accent-hover: #B45309;
        --danger-color: #991B1B;
        --danger-hover: #7F1D1D;
        --font-family: 'Anek Latin', 'Outfit', sans-serif;
    }

    /* ── Apply variables to Gradio ── */
    .gradio-container {
        --background-fill-primary: var(--bg-color) !important;
        --background-fill-secondary: var(--panel-color) !important;
        --block-background-fill: var(--panel-color) !important;
        --block-border-color: var(--card-color) !important;
        --border-color-primary: var(--card-color) !important;
        --border-color-accent: var(--accent-color) !important;
        --body-text-color: var(--text-color) !important;
        --body-text-color-subdued: var(--subdued-text) !important;
        --block-label-text-color: var(--subdued-text) !important;
        --block-title-text-color: var(--text-color) !important;
        
        --button-primary-background-fill: var(--accent-color) !important;
        --button-primary-background-fill-hover: var(--accent-hover) !important;
        --button-primary-text-color: #ffffff !important;
        
        --button-secondary-background-fill: var(--card-color) !important;
        --button-secondary-background-fill-hover: var(--subdued-text) !important;
        --button-secondary-text-color: var(--text-color) !important;
        
        --button-cancel-background-fill: var(--danger-color) !important;
        --button-cancel-background-fill-hover: var(--danger-hover) !important;
        
        --input-background-fill: var(--panel-color) !important;
        background: var(--bg-color) !important;
    }

    .tabs > .tab-nav button { color: var(--subdued-text) !important; }
    .tabs > .tab-nav button.selected { color: var(--accent-color) !important; border-color: var(--accent-color) !important; }

    /* ── Reference grid ── */
    .sign-cell {
        background: var(--panel-color);
        border: 1px solid var(--card-color);
        border-radius: 10px;
        padding: 8px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .sign-cell:hover { border-color: var(--accent-color); }
    .sign-label { font-size: 1.1rem; font-weight: 700; color: var(--text-color); margin-top: 4px; }
    
    /* ── Theme toggle button style ── */
    .theme-toggle-btn {
        font-size: 1.5rem !important;
        min-width: 50px !important;
        max-width: 50px !important;
        height: 50px !important;
        padding: 0 !important;
        border-radius: 50% !important;
        background: transparent !important;
        border: 1px solid var(--card-color) !important;
    }
    """

    SIGNS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "assets", "signs")
    ALL_SIGNS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + list("0123456789")

    _HOVER_JS = """
    function() {
        // Automatically click buttons with the 'sign-label-btn' class on hover
        document.addEventListener('mouseover', (e) => {
            if (e.target && e.target.classList && e.target.classList.contains('sign-label-btn')) {
                e.target.click();
            }
        });
    }
    """

    with gr.Blocks(title="AI Sign Language → Text Converter") as demo:

        # ── HEADER ──────────────────────────────────────────────────────
        gr.Markdown("## AI Sign Language → Text Converter")

        # ── MAIN TABS ────────────────────────────────────────────────────
        with gr.Tabs():

            # ────────────── DETECTION TAB ─────────────────────────────
            with gr.Tab("📷 Detection"):
                with gr.Tabs():

                    # ── Live Webcam sub-tab ──────────────────────────
                    with gr.Tab("🎥 Live Webcam"):
                        hold_state = gr.State({})
                        text_state = gr.State("")

                        with gr.Row():
                            # Left — Camera
                            with gr.Column(scale=3):
                                cam = gr.Image(
                                    sources=["webcam"],
                                    streaming=True,
                                    type="pil",
                                    label="📷 Live Camera",
                                )

                            # Center — Prediction
                            with gr.Column(scale=2):
                                out_live = gr.Label(
                                    num_top_classes=5,
                                    label="🔤 Detected Letter & Confidence",
                                )
                                status = gr.Textbox(
                                    label="Status",
                                    interactive=False,
                                    value="Show your hand in the frame…",
                                )

                            # Right — Word output
                            with gr.Column(scale=2):
                                detected_text = gr.Textbox(
                                    label="📝 Word Output",
                                    interactive=False,
                                    lines=4,
                                    placeholder="Confirmed letters appear here…",
                                )
                                with gr.Row():
                                    space_btn     = gr.Button("⎵ Space",     variant="secondary")
                                    backspace_btn = gr.Button("⌫ Backspace", variant="secondary")
                                clear_btn = gr.Button("🗑 Clear", variant="stop")

                        # ── Button logic ─────────────────────────────
                        def _clear():
                            return "", "", {}
                        clear_btn.click(fn=_clear, inputs=None, outputs=[detected_text, text_state, hold_state])

                        def _space(txt): s = txt + " "; return s, s
                        space_btn.click(fn=_space, inputs=[text_state], outputs=[detected_text, text_state])

                        def _backspace(txt): s = txt[:-1] if txt else txt; return s, s
                        backspace_btn.click(fn=_backspace, inputs=[text_state], outputs=[detected_text, text_state])

                        # ── Stream ────────────────────────────────────
                        cam.stream(
                            fn=_predict_stream_hold_then_show,
                            inputs=[cam, hold_state, text_state],
                            outputs=[out_live, hold_state, status, detected_text, text_state],
                        )


                    # ── Upload Image sub-tab ─────────────────────────
                    with gr.Tab("🖼️ Upload Image"):
                        with gr.Row():
                            with gr.Column():
                                up = gr.Image(type="pil", label="Upload ISL Sign Image")
                            with gr.Column():
                                out_up = gr.Label(num_top_classes=5, label="🔤 Prediction")
                        up.change(fn=predict, inputs=up, outputs=out_up)

            # ────────────── REFERENCE TAB ─────────────────────────────
            with gr.Tab("📖 Reference"):
                # Pre-define the image component but don't render it yet
                # This fixes the UnboundLocalError by ensuring preview_img exists
                # before the buttons reference it in their click functions.
                preview_img = gr.Image(
                    label="Sign Reference",
                    interactive=False,
                    height=480,
                    show_label=False,
                    render=False,
                )

                with gr.Row():
                    # Left — Label Grid
                    with gr.Column(scale=2):
                        gr.Markdown("### 🔠 Sign Labels")
                        gr.Markdown("_Hover or click a letter to see the sign image._")
                        
                        # Use a compact grid for labels
                        for row_start in range(0, len(ALL_SIGNS), 6):
                            chunk = ALL_SIGNS[row_start : row_start + 6]
                            with gr.Row():
                                for sign in chunk:
                                    btn = gr.Button(
                                        sign, 
                                        variant="secondary",
                                        min_width=60,
                                        elem_classes="sign-label-btn"
                                    )
                                    
                                    # Function to find and return the image path
                                    def _make_get_path(s):
                                        def _get_path():
                                            p_png = os.path.join(SIGNS_DIR, f"{s}.png")
                                            p_jpg = os.path.join(SIGNS_DIR, f"{s}.jpg")
                                            return p_png if os.path.exists(p_png) else p_jpg
                                        return _get_path
                                    
                                    btn.click(fn=_make_get_path(sign), outputs=preview_img)

                    # Right — Preview Image
                    with gr.Column(scale=3):
                        gr.Markdown("### 🔍 Sign Preview")
                        # Now render the component we defined earlier
                        preview_img.render()
                        gr.Markdown(
                            "The preview updates automatically on hover."
                        )

            # ────────────── ABOUT TAB ─────────────────────────────────
            with gr.Tab("ℹ️ About"):
                with gr.Group():
                    gr.Markdown(
                        "## 🤟 AI Sign Language → Text Converter\n\n"
                        "---\n\n"
                        "This project detects **Indian Sign Language (ISL)** gestures using AI.\n\n"
                        "- ✅ Supports **A–Z** and **0–9** hand signs\n"
                        "- 🖐️ Uses **MediaPipe** 3D dual-hand landmark detection\n"
                        "- 🧠 Powered by a **Neural Network** (316-dim feature feed-forward model)\n"
                        "- ⏱️ Hold a sign steady for **2 seconds** at ≥70% confidence to confirm\n"
                        "- 📷 Works with live webcam stream or uploaded images\n\n"
                        "---\n\n"
                        "_Model: StaticGestureNet — 3D Dual-Hand + Bone Geometry + Landmark Cutout_"
                    )


    # ── CORS — allow HTML frontend on any origin ──────────────────────
    demo.app.add_middleware(
        _CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Serve HTML / CSS / JS / assets at /ui ────────────────────────
    _ui_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui")
    demo.app.mount("/ui", _StaticFiles(directory=_ui_dir, html=True), name="html_ui")

    # ── Custom REST endpoint for HTML frontend ────────────────────────
    @demo.app.post("/predict_api")
    async def predict_api(request: _Request):
        try:
            body = await request.json()
            img_b64 = body.get("image", "")
            img_bytes = base64.b64decode(img_b64)
            pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return _JSONResponse({"error": f"Bad image data: {e}"}, status_code=400)

        result = predict(pil_img)
        if not result:
            return _JSONResponse({"error": "No result"})

        # Check for error/no-hand messages
        keys = list(result.keys())
        if keys and (keys[0].startswith("Error") or keys[0].startswith("No hand")):
            return _JSONResponse({"error": keys[0]})

        top5 = sorted(result.items(), key=lambda kv: -kv[1])
        letter, confidence = top5[0]
        return _JSONResponse({
            "letter": letter,
            "confidence": round(confidence, 4),
            "top5": [[k, round(v, 4)] for k, v in top5],
            "error": None,
        })


    print("\n[UI] [OK] HTML frontend  -> http://127.0.0.1:7865/ui/")
    print("[UI] [OK] Gradio API -> http://127.0.0.1:7865/\n")
    print("[UI]    REST API        -> http://127.0.0.1:7865/predict_api\n")
    demo.launch(server_name="127.0.0.1", server_port=7865, css=_FOOTER_CSS, js=_HOVER_JS)


# ── Live OpenCV Webcam ───────────────────────────────────────────────
HAND_COLORS = [
    [(0, 255, 255), (0, 165, 255), (0, 255, 0), (255, 0, 0), (255, 0, 255)],
    [(255, 255, 0), (255, 165, 0), (0, 255, 128), (255, 128, 0), (200, 0, 200)],
]
BONE_FINGER = [0]*4 + [1]*4 + [2]*4 + [3]*4 + [4]*4
PALM_CONNECTIONS = [(5, 9), (9, 13), (13, 17), (0, 5), (0, 17)]


def _draw_hand(frame, landmarks_px, hand_idx):
    colors = HAND_COLORS[hand_idx % 2]
    for i, (a, b) in enumerate(BONES):
        cv2.line(frame, landmarks_px[a], landmarks_px[b],
                 colors[BONE_FINGER[i]], 3, cv2.LINE_AA)
    palm_c = (200, 200, 200) if hand_idx == 0 else (180, 180, 255)
    for a, b in PALM_CONNECTIONS:
        cv2.line(frame, landmarks_px[a], landmarks_px[b], palm_c, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(landmarks_px):
        r = 7 if i == 0 else (5 if i in [4, 8, 12, 16, 20] else 4)
        c = (255, 255, 255) if i == 0 else colors[min(4, max(0, (i-1)//4))]
        cv2.circle(frame, (x, y), r, c, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), r, (0, 0, 0), 1, cv2.LINE_AA)
    tips = [4, 8, 12, 16, 20]
    names = ["Thm", "Idx", "Mid", "Rng", "Pnk"]
    for idx, tip in enumerate(tips):
        tx, ty = landmarks_px[tip]
        cv2.putText(frame, names[idx], (tx+8, ty-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, colors[idx], 1, cv2.LINE_AA)


def launch_live():
    device = get_device()
    print(f"[LIVE] Device: {device}")
    try:
        model, class_names = _load(device)
        print(f"[LIVE] Model loaded — {len(class_names)} classes")
    except FileNotFoundError:
        print("[ERROR] No trained model. Run --mode train first.")
        return

    api_type, detector = _get_detector()
    print(f"[LIVE] MediaPipe '{api_type}' API ready (2 hands, 3D)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    print("[LIVE] Webcam started. Press 'q' to quit.\n")

    # ── Asynchronous Pipeline (Threading + Queue) ──
    frame_queue = queue.Queue(maxsize=1)
    result_queue = queue.Queue(maxsize=1)
    stop_event = threading.Event()

    def ai_worker():
        last_ai_time = 0.0
        rolling_buffer = collections.deque(maxlen=8)
        while not stop_event.is_set():
            try:
                frame_data = frame_queue.get(timeout=0.1)
                if frame_data is None:
                    continue
                rgb, w, h = frame_data
                
                # Frame rate limiter (Max 10 FPS AI Inference)
                current_time = time.time()
                if (current_time - last_ai_time) < 0.1:
                    continue
                last_ai_time = current_time

                hands_3d = _detect_hands_3d(rgb, api_type, detector)
                hands_2d = _detect_hands_2d(rgb, api_type, detector)
                
                res = {
                    "hands_len": len(hands_3d) if hands_3d else 0,
                    "hands_2d": hands_2d,
                    "pred": "No hand detected",
                    "conf": 0.0
                }

                if hands_3d:
                    features = compute_both_hands_features_3d(hands_3d)
                    rolling_buffer.append(features)
                    latent_vec = None
                    if _cached.get("is_onnx", False):
                        session = _cached["model"]
                        ort_inputs = {session.get_inputs()[0].name: features.astype(np.float32).reshape(1, -1)}
                        out = session.run(None, ort_inputs)[0]
                        probs = torch.softmax(torch.tensor(out), dim=1)
                    else:
                        m = _cached["model"]
                        if isinstance(m, TemporalGCN):
                            seq = [rolling_buffer[0]] * (8 - len(rolling_buffer)) + list(rolling_buffer)
                            tensor = torch.tensor(np.array(seq), dtype=torch.float32).unsqueeze(0).to(device)
                        else:
                            tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
                            
                        with torch.no_grad():
                            latent_vec = m.forward_features(tensor)
                            probs = torch.softmax(m(tensor), dim=1)
                    
                    top_p, top_i = probs.max(1)
                    pred_class = class_names[top_i.item()]
                    conf = top_p.item()
                    
                    # K-NN Latent Fallback
                    if conf < 0.60 and "latent_bank" in _cached and latent_vec is not None:
                        bank = _cached["latent_bank"]
                        dists = torch.cdist(latent_vec.cpu(), bank["latents"])
                        nn_idx = dists.argmin().item()
                        pred_class = f"{class_names[bank['labels'][nn_idx].item()]} (KNN)"
                        conf = 0.61

                    res["pred"] = pred_class
                    res["conf"] = conf * 100

                # Clear old result from queue (so it doesn't block)
                while not result_queue.empty():
                    try: result_queue.get_nowait()
                    except: pass
                result_queue.put(res)
            except queue.Empty:
                pass

    ai_thread = threading.Thread(target=ai_worker, daemon=True)
    ai_thread.start()

    cached_res = {
        "hands_len": 0,
        "hands_2d": [],
        "pred": "Waiting...",
        "conf": 0.0
    }

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        
        if not frame_queue.full():
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_queue.put((rgb, w, h))
            
        if not result_queue.empty():
            cached_res = result_queue.get()

        # Draw HUD continuously from cache (runs at webcam's native FPS for smoothness)
        if cached_res["hands_len"] > 0:
            for hi, lm_2d in enumerate(cached_res["hands_2d"]):
                px = [(int(x * w), int(y * h)) for x, y in lm_2d]
                _draw_hand(frame, px, hi)

            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (420, 120), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, f"Prediction: {cached_res['pred']}",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, f"Confidence: {cached_res['conf']:.1f}%",
                        (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
            engine_str = "ONNX" if _cached.get("is_onnx", False) else "PyTorch"
            cv2.putText(frame, f"Hands: {cached_res['hands_len']} | 3D+Bones ({engine_str})",
                        (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        else:
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (350, 60), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame, "No hand detected", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow("ISL Live — 3D Dual-Hand GCN", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            stop_event.set()
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[LIVE] Stopped.")


# ── CLI ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="ISL Model — 3D Dual-Hand + Landmark Cutout")
    p.add_argument("--mode", choices=["train", "gan", "ui", "live"], required=True)
    p.add_argument("--data_dir", default=DATA_DIR, help="Preprocessed data dir")
    args = p.parse_args()

    if args.mode == "train":
        train_model(args.data_dir)
    elif args.mode == "gan":
        train_gan(args.data_dir)
    elif args.mode == "ui":
        launch_ui()
    elif args.mode == "live":
        launch_live()