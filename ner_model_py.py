import json
import os
import numpy as np
import torch
import torch.nn as nn
from torchcrf import CRF
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from collections import Counter
import pickle
from glob import glob
from preprocessing_py import (tokenize_text, align_spans, enumerate_spans, label_spans,
                         prepare_features, distilbert_tokenizer, distilbert_model,
                         fasttext_model, spacy_model, distilbert_projection,
                         SpanFeatureAggregator, PharaohNERDataset)
import torch.nn.functional as F

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


label_map = {
    "PHARAOH": 0,
    "PERSONAL_DETAILS": 1,
    "KINGSHIP": 1,  # Note: Merged with PERSONAL_DETAILS
    "CONTRADICTIONS": 2,
    "DEATH": 3,
    "LEGACY": 4,
    "DYNASTY": 4,  # Note: Merged with LEGACY
    "ADMINISTRATION_AND_GOVERNANCE": 5,
    "RELIGIOUS_PRACTICES": 6,
    "ARCHITECTURAL_ACHIEVEMENTS": 7,
    "ARCHIRECTURAL_ACHIEVEMENTS": 7,  # Typo but handled as same class
    "MILITARY_CAMPAIGNS": 8,
    "SOCIAL_REFORMS": 9,
    "ECONOMIC_POLICIES": 10,
    "O": 11  # Changed from 12 to 11
}
idx2label = {i: label for label, i in label_map.items() if i == label_map[label]}
num_labels = len(set(label_map.values()))  # Count unique values
print(f"Number of unique labels: {num_labels}")


def validate_and_patch_npz_files(npz_files):
    corruptions = []
    label_counts = Counter()
    total_spans = 0
    
    for npz_file in npz_files:
        with np.load(npz_file) as npz:
            if 'labels' not in npz:
                print(f"Missing 'labels' key in {npz_file}")
                corruptions.append((npz_file, -1, "Missing labels"))
                continue
            
            labels = npz["labels"]
            features = npz["features"]
            starts = npz["starts"]
            ends = npz["ends"]
            
            # Count labels for distribution analysis
            label_counts.update(labels)
            total_spans += len(labels)
            
            # Check for invalid labels
            invalid_labels = [label for label in labels if label not in label_map]
            if invalid_labels:
                print(f"Invalid labels in {npz_file}: {set(invalid_labels)}")
                corruptions.append((npz_file, -1, invalid_labels))
            
            # Patch ARCHIRECTURAL_ACHIEVEMENTS
            if "ARCHIRECTURAL_ACHIEVEMENTS" in labels:
                print(f"Patching {npz_file} for ARCHIRECTURAL_ACHIEVEMENTS")
                corrected_labels = np.array([label.replace("ARCHIRECTURAL_ACHIEVEMENTS", "ARCHITECTURAL_ACHIEVEMENTS") for label in labels])
                np.savez(npz_file, features=features, labels=corrected_labels, starts=starts, ends=ends)
    
    # Print label distribution
    print("\nLabel Support (Count of Occurrences):")
    print("-------------------------------------")
    for label, count in label_counts.items():
        print(f"{label}: {count} ({count/total_spans:.2%})")
    print("----------------")
    print(f"Total spans: {total_spans}")
    print(f"Total files processed: {len(npz_files)}")
    
    if corruptions:
        print(f"Found {len(corruptions)} issues")
    else:
        print("All .npz files are valid!")
    
    return corruptions
  

def load_npz_files(fused_dir="fused_features"):
    npz_files = glob(os.path.join(fused_dir, "fused_*.npz"))
    print(f"Found {len(npz_files)} .npz files")
    return npz_files
  

class SpanNERDataset(Dataset):
    def __init__(self, npz_files):
        self.data = []
        self.scaler = StandardScaler()
        all_features = []
        
        # First pass: collect all features for normalization
        print("First pass: collecting features for normalization...")
        for npz_file in npz_files:
            with np.load(npz_file) as npz:
                features = npz["features"]
                all_features.append(features)
        
        # Fit scaler on all features
        all_features_concat = np.vstack(all_features)
        self.scaler.fit(all_features_concat)
        print(f"Fitted scaler on {len(all_features_concat)} feature vectors")
        
        # Second pass: normalize and create dataset
        print("Second pass: creating dataset with normalized features...")
        label_counts = Counter()
        for npz_file in npz_files:
            with np.load(npz_file) as npz:
                features = npz["features"]
                labels = npz["labels"]
                starts = npz["starts"]
                ends = npz["ends"]
                
                # Normalize features
                features = self.scaler.transform(features)
                
                try:
                    # Map labels to indices (handle merged classes correctly)
                    label_indices = [label_map[label] for label in labels]
                    label_counts.update(labels)
                except KeyError as e:
                    print(f"Skipping {npz_file}: Unknown label {e}")
                    continue
                
                self.data.append({
                    "features": torch.tensor(features, dtype=torch.float),
                    "labels": torch.tensor(label_indices, dtype=torch.long),
                    "starts": starts,
                    "ends": ends
                })
        
        print(f"Dataset created with {len(self.data)} documents")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Modified __getitem__ with negative sampling to reduce 'O' class dominance
        """
        item = self.data[idx]
        
        # For training only - apply negative sampling
        if self.training:
            features = item["features"]
            labels = item["labels"]
            starts = item["starts"]
            ends = item["ends"]
            
            # Keep all entity spans
            entity_mask = labels != label_map["O"]
            entity_indices = entity_mask.nonzero().squeeze(-1)
            
            # Sample a subset of 'O' spans (e.g., keep only 30%)
            o_indices = (labels == label_map["O"]).nonzero().squeeze(-1)
            if len(o_indices) > 0:
                num_to_keep = max(1, int(0.3 * len(o_indices)))
                sampled_o_indices = o_indices[torch.randperm(len(o_indices))[:num_to_keep]]
                
                # Combine entity indices and sampled 'O' indices
                indices = torch.cat([entity_indices, sampled_o_indices])
                
                # Sort indices to maintain sequence order
                indices, _ = torch.sort(indices)
                
                # Create new item with sampled indices
                return {
                    "features": features[indices],
                    "labels": labels[indices],
                    "starts": [starts[i] for i in indices.tolist()],
                    "ends": [ends[i] for i in indices.tolist()]
                }
        
        # For validation or if not training, return the original item
        return item

class BiLSTMCRF(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=256, num_labels=12, dropout_rate=0.3, class_weights=None, mom_lambda=0.5):
        super(BiLSTMCRF, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim // 2, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout_rate if dropout_rate > 0 and 2 > 1 else 0)
        self.input_dropout = nn.Dropout(dropout_rate)
        self.hidden2tag = nn.Linear(hidden_dim, num_labels)
        self.crf = CRF(num_labels, batch_first=True)
        
        # Store class weights for weighted loss calculation
        self.class_weights = class_weights
        
        # MoM learning parameter
        self.mom_lambda = mom_lambda
    
    def forward(self, features):
        features = self.input_dropout(features)
        lstm_out, _ = self.lstm(features)
        tag_space = self.hidden2tag(lstm_out)
        return tag_space
    
    def focal_loss(self, logits, tags, mask, alpha=0.5, gamma=2.5):
        """
        Enhanced focal loss with stronger emphasis on hard examples
        and lower weight for the 'O' class
        """
        # Compute log probabilities and probabilities
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        batch_size, seq_len, num_tags = logits.size()
        focal_loss = 0
        valid_tokens = 0
        
        # Get O class index
        o_class_idx = self.label_map["O"] if hasattr(self, "label_map") else 11
        
        for i in range(batch_size):
            for j in range(seq_len):
                if mask[i, j]:  # Only consider valid tokens
                    t = tags[i, j]
                    pt = probs[i, j, t]
                    
                    # Apply class-specific alpha
                    if t == o_class_idx:
                        class_alpha = alpha * 0.2  # Lower alpha for 'O' class
                    else:
                        class_alpha = alpha * 1.5  # Higher alpha for entity classes
                    
                    # Calculate focal loss with class-specific weighting
                    focal_loss += -class_alpha * (1 - pt) ** gamma * log_probs[i, j, t]
                    valid_tokens += 1
        return focal_loss / valid_tokens if valid_tokens > 0 else focal_loss

    def mom_loss(self, features, tags, mask):
        """
        MoM (Majority of Minority) learning loss component
        
        This function calculates a separate loss term focusing on majority class (O) tokens
        """
        batch_size, seq_len, num_tags = features.size()
        o_class_idx = self.label_map["O"] if hasattr(self, "label_map") else 11
        
        # Create mask for 'O' class tokens
        o_mask = (tags == o_class_idx) & mask
        
        if o_mask.sum() == 0:
            # No 'O' tokens in batch, return zero loss
            return torch.tensor(0.0, device=features.device)
        
        # Get predicted tag spaces for 'O' tokens
        o_token_mask = o_mask.unsqueeze(-1).expand(-1, -1, num_tags)
        o_token_features = features.masked_select(o_token_mask).view(-1, num_tags)
        o_token_tags = tags.masked_select(o_mask)
        
        # Calculate cross-entropy loss for 'O' tokens
        log_probs = F.log_softmax(o_token_features, dim=1)
        mom_loss = F.nll_loss(log_probs, o_token_tags)
        
        return mom_loss
    
    def loss(self, features, mask, tags):
        """
        Combined loss function with MoM learning
        """
        # Existing CRF loss
        crf_loss = -self.crf(features, tags, mask=mask, reduction='mean')
        
        # Add focal loss
        focal_loss = self.focal_loss(features, tags, mask, alpha=0.5, gamma=2.5)
        
        # Add MoM loss component
        mom_component = self.mom_loss(features, tags, mask)
        
        # Apply custom loss weighting with entity ratio
        entity_mask = (tags != self.label_map["O"]).float()
        entity_ratio = entity_mask.sum() / (mask.sum() + 1e-10)
        
        # Dynamically adjust weights based on entity ratio
        # More entities → more weight on CRF, fewer entities → more weight on focal loss
        focal_weight = 0.5 - 0.2 * entity_ratio.clamp(0, 1)
        crf_weight = 1.0 - focal_weight
        
        # Base loss combining CRF and focal components
        base_loss = crf_weight * crf_loss + focal_weight * focal_loss
        
        # Apply MoM learning with lambda parameter
        final_loss = base_loss + self.mom_lambda * mom_component
        
        return final_loss
    
    def predict(self, features, mask):
        tag_space = self.forward(features)
        return self.crf.decode(tag_space, mask=mask)
    
def collate_fn(batch):
    max_len = max(len(item["features"]) for item in batch)
    padded_features = []
    padded_labels = []
    masks = []
    starts = []
    ends = []
    
    for item in batch:
        features = item["features"]
        labels = item["labels"]
        seq_len = len(features)
        
        # Validity check for debugging
        if torch.min(labels) < 0 or torch.max(labels) >= num_labels:
            invalid_indices = (labels < 0) | (labels >= num_labels)
            print(f"WARNING: Invalid label indices found: {labels[invalid_indices].tolist()}")
            # Fix invalid labels by setting them to "O"
            labels = torch.clamp(labels, 0, num_labels-1)
        
        # Pad features and labels
        padded_features.append(
            torch.cat([features, torch.zeros(max_len - seq_len, features.size(1))]) if seq_len < max_len else features
        )
        
        # Use the correct "O" index for padding
        padded_labels.append(
            torch.cat([labels, torch.full((max_len - seq_len,), label_map["O"], dtype=torch.long)]) if seq_len < max_len else labels
        )
        
        # Create attention mask
        mask = torch.ones(seq_len, dtype=torch.bool)
        mask = torch.cat([mask, torch.zeros(max_len - seq_len, dtype=torch.bool)]) if seq_len < max_len else mask
        masks.append(mask)
        
        starts.append(item["starts"])
        ends.append(item["ends"])
    
    # Final validity check
    stacked_labels = torch.stack(padded_labels)
    if torch.min(stacked_labels) < 0 or torch.max(stacked_labels) >= num_labels:
        print(f"ERROR: Invalid indices in batch after processing. Min: {torch.min(stacked_labels)}, Max: {torch.max(stacked_labels)}, NumLabels: {num_labels}")
    
    return {
        "features": torch.stack(padded_features).to(device),
        "labels": stacked_labels.to(device),
        "masks": torch.stack(masks).to(device),
        "starts": starts,
        "ends": ends
    }

    
def evaluate(model, data_loader, idx2label):
    model.eval()
    y_true = []
    y_pred = []
    label_counts = {'true': Counter(), 'pred': Counter()}
    
    with torch.no_grad():
        for batch in data_loader:
            features = batch["features"]
            labels = batch["labels"]
            masks = batch["masks"]
            
            pred_tags = model.predict(features, masks)
            
            for i in range(len(pred_tags)):
                length = masks[i].sum().item()
                true_tags = [idx2label[t.item()] for t in labels[i][:length]]
                predicted_tags = [idx2label[t] for t in pred_tags[i][:length]]
                
                # Count predictions
                label_counts['true'].update(true_tags)
                label_counts['pred'].update(predicted_tags)
                
                y_true.extend(true_tags)
                y_pred.extend(predicted_tags)
    
    # Detailed label counts
    print("\nLabel counts in evaluation:")
    print("True labels:", dict(label_counts['true']))
    print("Predicted labels:", dict(label_counts['pred']))
    
    # Calculate metrics
    target_names = sorted(set(y_true + y_pred))
    report = classification_report(y_true, y_pred, labels=target_names, zero_division=0)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    print("Evaluation Report:")
    print(report)
    print(f"Weighted F1: {f1:.4f}")
    
    return f1

def calculate_class_weights(train_dataset):
    """Calculate class weights with special handling for the 'O' class"""
    # Count labels across all documents
    label_counts = Counter()
    total_samples = 0
    
    for item in train_dataset.data:
        labels = item["labels"]
        label_counts.update(labels.tolist())
        total_samples += len(labels)
    
    # Calculate weights inversely proportional to frequency
    class_weights = torch.zeros(num_labels, device=device)
    for label_idx, count in label_counts.items():
        class_weights[label_idx] = total_samples / (count * num_labels)
    
    # Specifically reduce the weight of the 'O' class
    o_label_idx = label_map["O"]
    class_weights[o_label_idx] *= 0.1  # Significantly reduce 'O' weight
    
    # Boost weights for rare entity classes (optional)
    for label_name, label_idx in label_map.items():
        if label_name != "O" and label_counts.get(label_idx, 0) < total_samples * 0.01:
            class_weights[label_idx] *= 2.0  # Boost very rare classes
    
    # Cap weights to prevent extreme values
    class_weights = torch.clamp(class_weights, 0.05, 15.0)
    
    print("Class weights:")
    for idx in range(num_labels):
        label = [k for k, v in label_map.items() if v == idx][0]
        print(f"{label} (idx {idx}): {class_weights[idx].item():.4f}")
    
    return class_weights

def train_model(model, train_loader, val_loader, num_epochs=30, patience=5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2, verbose=True)
    
    best_f1 = 0
    no_improve = 0
    
    print("\nStarting training...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        batch_count = 0
        
        for batch_idx, batch in enumerate(train_loader):
            features = batch["features"]
            labels = batch["labels"]
            masks = batch["masks"]
            
            optimizer.zero_grad()
            tag_space = model(features)
            loss = model.loss(tag_space, masks, labels)  # Fixed: Using tag_space instead of features
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            if batch_idx % 10 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx+1}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / batch_count
        print(f"\nEpoch {epoch+1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")
        
        # Validate
        print("\nValidating...")
        current_f1 = evaluate(model, val_loader, idx2label)
        print(f"Validation F1-score: {current_f1:.4f}")
        
        scheduler.step(current_f1)
        
        if current_f1 > best_f1:
            best_f1 = current_f1
            print(f"New best model with F1: {best_f1:.4f}")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'f1': best_f1,
            }, "best_bilstm_crf_span.pt")
            no_improve = 0
        else:
            no_improve += 1
            print(f"No improvement for {no_improve} epochs")
            if no_improve >= patience:
                print("Early stopping triggered!")
                break
    
    return best_f1

def filter_predictions(predictions, confidences, threshold=0.8):
    """
    Filter predictions based on confidence scores and reduce 'O' predictions
    
    Args:
        predictions: List of prediction dictionaries
        confidences: Confidence scores for each prediction
        threshold: Minimum confidence threshold
    
    Returns:
        List of filtered predictions
    """
    # Sort by confidence
    pred_with_conf = sorted(zip(predictions, confidences), key=lambda x: x[1], reverse=True)
    
    # Keep track of token coverage
    covered_tokens = set()
    filtered_preds = []
    
    for pred, conf in pred_with_conf:
        # Skip low confidence predictions
        if conf < threshold:
            continue
        
        # Calculate token span
        span_range = set(range(pred["start"], pred["end"]))
        
        # Check for overlap with existing predictions
        if not span_range.intersection(covered_tokens):
            # No overlap, keep this prediction
            filtered_preds.append(pred)
            covered_tokens.update(span_range)
    
    return filtered_preds

def predict_tags_from_text(text, model_path="best_bilstm_crf_span.pt", label_map_path="label_map.pkl", device="cuda"):
    """
    Predict NER tags for spans in the input text using the BiLSTMCRF model.

    Args:
        text (str): Input text to process (e.g., "How does Herodotus's account of Narmer differ from that of Manetho?").
        model_path (str): Path to the trained BiLSTMCRF model checkpoint.
        label_map_path (str): Path to the pickled label map.
        device (str): Device to run the model on ("cuda" or "cpu").

    Returns:
        list: List of dictionaries with predicted spans and labels, e.g.,
              [{"text": "Narmer", "label": "PHARAOH", "start": 5, "end": 6}, ...]
    """
    # Set device
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load label map
    try:
        with open(label_map_path, "rb") as f:
            label_map = pickle.load(f)
        idx2label = {i: label for label, i in label_map.items()}
        num_labels = len(set(label_map.values()))
    except FileNotFoundError:
        print(f"Error: Label map file '{label_map_path}' not found.")
        return []

    # Initialize models
    distilbert_model.to(device).eval()
    distilbert_projection.to(device).eval()
    feature_dims = [128, 128, 128, 46, 33]  # FastText, Pos, DistilBERT, spaCy, Gazetteer
    aggregator = SpanFeatureAggregator(feature_dims, d_model=512, num_heads=8, num_layers=2).to(device).eval()
    
    # Initialize models with MoM learning support
    model = BiLSTMCRF(input_dim=512, hidden_dim=256, num_labels=num_labels, dropout_rate=0.3, mom_lambda=0.5).to(device)
    model.label_map = label_map  # Important to add the label map
    
    # Load trained model
    try:
        checkpoint = torch.load(model_path, map_location=device)
        # Handle both state_dict only and full checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            # If lambda is stored in checkpoint, use it
            if 'mom_lambda' in checkpoint:
                model.mom_lambda = checkpoint['mom_lambda']
        else:
            model.load_state_dict(checkpoint)
        model.eval()
    except FileNotFoundError:
        print(f"Error: Model checkpoint '{model_path}' not found.")
        return []

    # Step 1: Tokenize text
    tokenized = tokenize_text(text)
    if not tokenized:
        print("Error: Failed to tokenize text.")
        return []

    # Step 2: Generate DistilBERT embeddings
    encodings = tokenized["distilbert_encoding"]
    encodings = {k: v.to(device) for k, v in encodings.items() if k in ["input_ids", "attention_mask"]}
    with torch.no_grad():
        outputs = distilbert_model(**encodings)
    embeddings = outputs.last_hidden_state[0]  # Shape: (seq_len, 768)

    # Step 3: Enumerate spans
    max_len = len(tokenized["distilbert_tokens"])
    max_span_len = 12
    enumerated_spans, _ = enumerate_spans(max_len, max_span_len)

    # Step 4: Label spans (initially as "O" since we predict labels)
    aligned_spans = []  # No ground-truth spans for prediction
    labeled_spans = label_spans(enumerated_spans, aligned_spans, tokenized["distilbert_tokens"])
    for span in labeled_spans:
        span["label"] = "O"  # Reset labels for prediction

    # Step 5: Prepare features
    features = prepare_features(
        labeled_spans=labeled_spans,
        tokenized=tokenized,
        fasttext_model=fasttext_model,
        embeddings=embeddings,
        text=text,
        spacy_doc=tokenized["spacy_doc"],
        device=device
    )
    if not features:
        print("Error: No features generated.")
        return []

    # Step 6: Create dataset and dataloader
    dataset = PharaohNERDataset(features, label_map)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=lambda x: {
        "features": torch.stack([item["feature"] for item in x]).to(device),
        "labels": torch.tensor([item["label"] for item in x], dtype=torch.long).to(device),
        "masks": torch.ones(len(x), dtype=torch.bool).to(device),
        "starts": [item["start"] for item in x],
        "ends": [item["end"] for item in x]
    })

    # Step 7: Predict tags
    predictions = []
    with torch.no_grad():
        for batch in dataloader:
            features = batch["features"]  # Shape: (batch_size, 512)
            masks = batch["masks"].unsqueeze(-1)  # Shape: (batch_size, 1)
            starts = batch["starts"]
            ends = batch["ends"]

            # Feature fusion
            feature_list = [
                features[:, :128],      # FastText
                features[:, 128:256],   # Pos
                features[:, 256:384],   # DistilBERT
                features[:, 384:430],   # spaCy
                features[:, 430:463]    # Gazetteer
            ]
            fused_features = aggregator(feature_list)  # Shape: (batch_size, 512)

            tag_scores = torch.softmax(model(fused_features.unsqueeze(1)), dim=-1)
            pred_tags = model.predict(fused_features.unsqueeze(1), masks)[0]
            pred_labels = [idx2label[tag] for tag in pred_tags]

            # Calculate confidences
            confidences = []
            for i, (tag, score) in enumerate(zip(pred_tags, tag_scores[0])):
                confidence = score[tag].item()
                confidences.append(confidence)

            # Collect predictions
            for start, end, pred_label, confidence in zip(starts, ends, pred_labels, confidences):
                span_text = " ".join(tokenized["distilbert_tokens"][start:end]).replace(" ##", "")
                if pred_label != "O":  # Only include non-"O" predictions
                    predictions.append({
                        "text": span_text,
                        "label": pred_label,
                        "start": start,
                        "end": end,
                        "confidence": confidence
                    })

            # Apply post-processing to filter predictions
            filtered_predictions = filter_predictions([p for p in predictions], 
                                                    [p["confidence"] for p in predictions],
                                                    threshold=0.6)
            return filtered_predictions
          
def main_train():
    # Load and validate .npz files
    npz_files = load_npz_files()
    corruptions = validate_and_patch_npz_files(npz_files)
    if corruptions:
        print("Please fix remaining corruptions before proceeding.")
        exit(1)
    
    # Split data
    train_files, val_test_files = train_test_split(npz_files, test_size=0.3, random_state=42)
    val_files, test_files = train_test_split(val_test_files, test_size=0.5, random_state=42)
    print(f"Training files: {len(train_files)}, Validation files: {len(val_files)}, Test files: {len(test_files)}")
    
    # Create datasets
    train_dataset = SpanNERDataset(train_files)
    val_dataset = SpanNERDataset(val_files)
    test_dataset = SpanNERDataset(test_files)
    
    # Enable negative sampling only for training set
    train_dataset.training = True
    val_dataset.training = False
    test_dataset.training = False
    
    # Calculate class weights from training data with more aggressive O-class penalty
    class_weights = calculate_class_weights(train_dataset)
    o_label_idx = label_map["O"]
    # Further reduce weight of O class beyond what's done in calculate_class_weights
    class_weights[o_label_idx] *= 0.05
    
    # Print updated class distribution after negative sampling
    print("\nClass distribution after negative sampling:")
    train_label_counts = Counter()
    for idx in range(len(train_dataset)):
        item = train_dataset[idx]
        train_label_counts.update([idx2label[l.item()] for l in item["labels"]])
    
    total_samples = sum(train_label_counts.values())
    for label, count in train_label_counts.items():
        print(f"{label}: {count} ({count/total_samples:.2%})")
    
    # Create data loaders with smaller batch size for better gradient updates
    train_loader = DataLoader(train_dataset, batch_size=12, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)
    
    # Initialize model with MoM learning (try different lambda values: 0.3, 0.5, 0.7)
    mom_lambda = 0.5  # Hyperparameter to tune
    
    # Initialize weighted model with label map for focal loss handling and MoM learning
    model = BiLSTMCRF(
        input_dim=512, 
        hidden_dim=256, 
        num_labels=num_labels, 
        dropout_rate=0.3,
        class_weights=class_weights,
        mom_lambda=mom_lambda
    )
    # Add label_map attribute to the model for focal loss and MoM learning
    model.label_map = label_map
    model.to(device)
    
    # Train model with MoM learning
    print(f"\nTraining with MoM learning (lambda={mom_lambda})...")
    best_f1 = train_model(model, train_loader, val_loader, num_epochs=40, patience=7)
    
    # Load best model and evaluate on test set
    checkpoint = torch.load("best_bilstm_crf_span.pt")
    model.load_state_dict(checkpoint['model_state_dict'])
    print("\nEvaluating best model on test set:")
    final_f1 = evaluate(model, test_loader, idx2label)
    print(f"Final test F1-score: {final_f1:.4f}")
    
    # Calculate class-specific metrics
    print("\nClass-specific metrics:")
    evaluate(model, test_loader, idx2label)
    
    # Save model and label map
    torch.save(model.state_dict(), "weighted_bilstm_crf_mom_model.pt")
    with open("label_map.pkl", "wb") as f:
        pickle.dump(label_map, f)
    
    # Also save the complete model with state_dict for easier loading
    torch.save({
        'state_dict': model.state_dict(),
        'label_map': label_map,
        'idx2label': idx2label,
        'num_labels': num_labels,
        'best_f1': best_f1,
        'final_f1': final_f1,
        'mom_lambda': mom_lambda
    }, "full_bilstm_crf_mom_model.pt")
    
    print("Model and label map saved successfully.")

def main_predict():
    """Function to demonstrate prediction functionality"""
    text = "How did Narmer contribute to the establishment of a centralized government?"
    predictions = predict_tags_from_text(text)
    print("Predicted entities:")
    for pred in predictions:
        print(f"{pred['text']} ({pred['label']}) at positions {pred['start']}-{pred['end']}")
    return 0
  
if __name__ == "__main__":
    # You can choose which main function to run, or use command line arguments
    # to decide which functionality to execute
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        main_predict()
    else:
        main_train()  # Default to training mode
