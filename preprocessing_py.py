import fasttext
import torch
from transformers import DistilBertTokenizerFast, DistilBertModel
import numpy as np
from torch.utils.data import Dataset, DataLoader
import os
import json
import traceback 
from tqdm import tqdm
from fuzzywuzzy import fuzz
import spacy
from collections import Counter
import re
import pyinflect
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Check if pyinflect is available and register it with spaCy
try:
    import pyinflect
    # Register the extension properly
    if not spacy.Language.has_factory('pyinflect'):
        @spacy.Language.factory('pyinflect')
        def create_pyinflect(nlp, name):
            return pyinflect.Inflector(nlp)
except ImportError:
    print("Warning: pyinflect not installed. Word variations will be limited.")

distilbert_tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
distilbert_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
distilbert_model.eval()
fasttext_model_path = "d:/CUFE/Semester 10/GP/chatbot/cc.en.300.bin"
fasttext_model = fasttext.load_model(fasttext_model_path)
spacy_model = spacy.load("en_core_web_sm")  
distilbert_projection = nn.Linear(768, 128).to(device)
POS_EMBEDDINGS = {
    "NOUN": np.array([0.2, 0.5, 0.1, 0.7, 0.3]),
    "VERB": np.array([0.8, 0.2, 0.6, 0.1, 0.9]),
    "ADJ": np.array([0.4, 0.3, 0.8, 0.2, 0.5]),
    "PROPN": np.array([0.6, 0.7, 0.3, 0.4, 0.2]),
    "DET": np.array([0.1, 0.9, 0.2, 0.5, 0.6]),
    "ADP": np.array([0.3, 0.4, 0.7, 0.6, 0.1]),
    "NUM": np.array([0.5, 0.1, 0.4, 0.8, 0.3]),
    "PRON": np.array([0.7, 0.6, 0.5, 0.3, 0.4]),
    "ADV": np.array([0.9, 0.3, 0.6, 0.2, 0.7]),
    "X": np.array([0.0, 0.0, 0.0, 0.0, 0.0])
}

COMMON_BIGRAMS = [
    "DET_NOUN", "NOUN_VERB", "ADJ_NOUN", "PROPN_NOUN",
    "NOUN_ADP", "VERB_NOUN", "DET_ADJ", "PROPN_VERB",
    "NOUN_ADJ", "VERB_ADP", "ADJ_VERB", "NOUN_PRON",
    "VERB_ADV", "DET_PROPN", "NOUN_NUM", "VERB_PRON",
    "ADP_NOUN", "ADV_VERB", "NOUN_ADV", "PROPN_ADP"
]
def load_gazetteer(knowledge_base_path):
    try:
        with open(knowledge_base_path, 'r', encoding='utf-8') as f:
            knowledge_base = json.load(f)
    except FileNotFoundError:
        print(f"Error: Knowledge base file '{knowledge_base_path}' not found.")
        return None
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in '{knowledge_base_path}'.")
        return None
    
    categories = [
        "pharaohs", "military_terms", "personal_details_terms", "economic_terms",
        "social_terms", "architectural_terms", "religious_terms", "administrative_terms",
        "legacy_terms", "death_terms", "contradiction_terms"
    ]
    
    gazetteer = {category: [] for category in categories}
    seen_terms = {category: set() for category in categories}
    
    for pharaoh in knowledge_base.keys():
        term_lower = pharaoh.lower()
        if term_lower not in seen_terms["pharaohs"]:
            gazetteer["pharaohs"].append({"term": pharaoh, "normalized": term_lower})
            seen_terms["pharaohs"].add(term_lower)
    
    section_to_category = {
        "personal_details": "personal_details_terms",
        "military_campaigns": "military_terms",
        "economic_policies": "economic_terms",
        "social_reforms": "social_terms",
        "architectural_achievements": "architectural_terms",
        "religious_practices": "religious_terms",
        "administration_and_governance": "administrative_terms",
        "legacy": "legacy_terms",
        "death": "death_terms",
        "contradictions": "contradiction_terms"
    }
    
    term_counter = Counter()
    for pharaoh, data in knowledge_base.items():
        for section in section_to_category.keys():
            if section in data:
                sentences = data[section]
                for doc in spacy_model.pipe(sentences):
                    for token in doc:
                        if token.pos_ in ["NOUN", "PROPN", "ADJ"]:
                            term_counter[token.lemma_] += 1
                    for chunk in doc.noun_chunks:
                        term_counter[chunk.text.lower()] += 1
    
    relevant_terms = {term for term, count in term_counter.items() if count >= 2}
    
    for pharaoh, data in knowledge_base.items():
        for section, category in section_to_category.items():
            if section in data:
                sentences = data[section]
                for doc in spacy_model.pipe(sentences):
                    for token in doc:
                        if token.pos_ in ["NOUN", "PROPN"] and token.lemma_ in relevant_terms:
                            term = token.text
                            term_lower = term.lower()
                            if len(term) >= 2 and term_lower not in seen_terms[category]:
                                gazetteer[category].append({
                                    "term": term,
                                    "normalized": term_lower,
                                    "pharaoh": pharaoh,
                                    "pos": token.pos_
                                })
                                seen_terms[category].add(term_lower)
                    
                    for chunk in doc.noun_chunks:
                        term = chunk.text
                        term_lower = term.lower()
                        if (len(term.split()) > 1 or term_lower in relevant_terms) and term_lower not in seen_terms[category]:
                            gazetteer[category].append({
                                "term": term,
                                "normalized": term_lower,
                                "pharaoh": pharaoh,
                                "is_phrase": len(term.split()) > 1
                            })
                            seen_terms[category].add(term_lower)
                    
                    for ent in doc.ents:
                        if ent.label_ in ["PERSON", "ORG", "GPE", "LOC", "FAC", "EVENT"]:
                            term = ent.text
                            term_lower = term.lower()
                            if term_lower not in seen_terms[category]:
                                gazetteer[category].append({
                                    "term": term,
                                    "normalized": term_lower,
                                    "pharaoh": pharaoh,
                                    "entity_type": ent.label_
                                })
                                seen_terms[category].add(term_lower)
    
    total_terms = sum(len(terms) for terms in gazetteer.values())
    print(f"Gazetteer loaded with {total_terms} terms")
    if total_terms < 100:
        print(f"Warning: Gazetteer has only {total_terms} terms, consider augmenting knowledge base.")
    
    return gazetteer
def expand_gazetteer(gazetteer):
    expanded = {category: [] for category in gazetteer}
    seen_items = {category: set() for category in gazetteer}
    
    structured_format = False
    try:
        first_term = next((term for cat in gazetteer for term in gazetteer[cat]), None)
        structured_format = isinstance(first_term, dict) if first_term else False
    except StopIteration:
        print("Warning: Gazetteer is empty, returning empty expanded gazetteer.")
        return expanded
    
    for category, terms in gazetteer.items():
        for term_item in terms:
            if structured_format:
                original_term = term_item["term"]
                base_entry = term_item.copy()
            else:
                original_term = term_item
                base_entry = {"term": original_term, "normalized": original_term.lower()}
            
            variations = generate_variations(original_term, category)
            
            for variation in variations:
                variation_lower = variation.lower()
                if variation_lower not in seen_items[category]:
                    if structured_format:
                        var_entry = base_entry.copy()
                        var_entry["term"] = variation
                        var_entry["normalized"] = variation_lower
                        var_entry["is_variation"] = variation != original_term
                        if "pos" in var_entry and var_entry["is_variation"]:
                            var_entry.pop("pos", None)  # POS may not apply to variations
                        expanded[category].append(var_entry)
                    else:
                        expanded[category].append({"term": variation, "normalized": variation_lower})
                    seen_items[category].add(variation_lower)
    
    return expanded

def generate_variations(term, category):
    variations = set()
    variations.add(term)
    
    term_lower = term.lower()
    if term_lower != term:
        variations.add(term_lower)
    
    cleaned = re.sub(r'[^\w\s]', '', term)
    if cleaned != term:
        variations.add(cleaned)
    
    if "-" in term:
        variations.add(term.replace("-", " "))
    
    if "." in term:
        variations.add(term.replace(".", ""))
    
    if category != "pharaohs":
        doc = spacy_model(term)
        head_noun = None
        for token in doc:
            if token.pos_ == "NOUN" and token.dep_ in ["ROOT", "nsubj", "dobj"]:
                head_noun = token
                break
        if head_noun:
            if hasattr(head_noun._, "inflect"):
                try:
                    plural = head_noun._.inflect("NNS")
                    if plural and plural != head_noun.text:
                        plural_term = term.replace(head_noun.text, plural)
                        variations.add(plural_term)
                except (AttributeError, TypeError):
                    pass
            token_text = head_noun.text
            if token_text.endswith('y') and not token_text.endswith(('ay', 'ey', 'iy', 'oy', 'uy')):
                variations.add(term.replace(token_text, token_text[:-1] + 'ies'))
            elif token_text[-1] in 'sx' or token_text[-2:] in ['sh', 'ch']:
                variations.add(term.replace(token_text, token_text + 'es'))
            else:
                variations.add(term.replace(token_text, token_text + 's'))
    
        roman_match = re.search(r"(.*)\s*(I{1,3}|IV|V|VI{1,3}|IX|X)$", term, re.IGNORECASE)
        if roman_match:
            base_name = roman_match.group(1).strip()
            numeral = roman_match.group(2).upper()
            numeral_map = {
                "I": "First", "II": "Second", "III": "Third", "IV": "Fourth",
                "V": "Fifth", "VI": "Sixth", "VII": "Seventh", "VIII": "Eighth",
                "IX": "Ninth", "X": "Tenth"
            }
            if numeral in numeral_map:
                variations.add(f"{base_name} the {numeral_map[numeral]}")
    
    return list(variations) if variations else [term]
def tokenize_text(text):
    whitespace_tokens = text.split()
    distilbert_encoding = distilbert_tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True
    )
    distilbert_tokens = distilbert_tokenizer.convert_ids_to_tokens(distilbert_encoding["input_ids"][0])
    offset_mapping = distilbert_encoding["offset_mapping"][0]
    fasttext_tokens = whitespace_tokens
    doc = spacy_model(text)
    spacy_tokens = [token.text for token in doc]
    spacy_features = [(token.pos_, token.dep_, token.ent_type_ or "None") for token in doc]
    
    return {
        "whitespace_tokens": whitespace_tokens,
        "distilbert_tokens": distilbert_tokens,
        "distilbert_encoding": distilbert_encoding,
        "offset_mapping": offset_mapping,
        "fasttext_tokens": fasttext_tokens,
        "spacy_tokens": spacy_tokens,
        "spacy_features": spacy_features,
        "spacy_doc": doc
    }
def enhanced_syntactic_features(tokens_with_pos):
    pos_sequence = [pos for pos, _, _ in tokens_with_pos]
    dep_sequence = [dep for _, dep, _ in tokens_with_pos]
    
    # POS embeddings
    pos_embeddings = [POS_EMBEDDINGS.get(pos, POS_EMBEDDINGS["X"]) for pos in pos_sequence]
    pos_embedding_mean = np.mean(pos_embeddings, axis=0) if pos_embeddings else POS_EMBEDDINGS["X"]
    pos_embedding_max = np.max(pos_embeddings, axis=0) if pos_embeddings else POS_EMBEDDINGS["X"]
    
    # Expanded bigram features
    bigrams = []
    for i in range(len(pos_sequence)-1):
        bigram = f"{pos_sequence[i]}_{pos_sequence[i+1]}"
        bigrams.append(bigram)
    bigram_features = [1 if bigram in bigrams else 0 for bigram in COMMON_BIGRAMS]
    
    # Dependency path features
    dep_features = [
        1 if dep in dep_sequence else 0 for dep in [
            "nsubj", "dobj", "iobj", "pobj", "nsubjpass", 
            "ccomp", "xcomp", "acomp", "attr", "prep"
        ]
    ]
    
    # Additional syntactic features
    has_noun_phrase = 1 if any(pos_sequence[i] == "DET" and pos_sequence[i+1] == "NOUN" 
                              for i in range(len(pos_sequence)-1)) else 0
    has_verb_phrase = 1 if any(pos_sequence[i] == "VERB" and pos_sequence[i+1] in ["NOUN", "PRON"] 
                              for i in range(len(pos_sequence)-1)) else 0
    has_prepositional_phrase = 1 if any(pos_sequence[i] == "ADP" and pos_sequence[i+1] == "NOUN" 
                                       for i in range(len(pos_sequence)-1)) else 0
    sentence_length = len(pos_sequence)
    noun_ratio = sum(1 for pos in pos_sequence if pos in ["NOUN", "PROPN"]) / max(1, sentence_length)
    verb_ratio = sum(1 for pos in pos_sequence if pos == "VERB") / max(1, sentence_length)
    
    syntactic_features = np.concatenate([
        pos_embedding_mean,           # 5D
        pos_embedding_max,           # 5D
        bigram_features,             # 20D
        dep_features,                # 10D
        [has_noun_phrase, has_verb_phrase, has_prepositional_phrase],  # 3D
        [sentence_length / 50.0, noun_ratio, verb_ratio]  # 3D (normalized length)
    ])  # Total: 46D
    print(f"Syntactic features shape: {syntactic_features.shape}")
    return torch.tensor(syntactic_features, dtype=torch.float)
def align_spans(spans, text, offset_mapping, distilbert_tokens):
    aligned_spans = []
    
    # Split text into words for word-based indexing
    words = text.split()
    
    for span in spans:
        try:
            # Word-based start and end indices (0-based)
            start_word = span["start"]
            end_word = span["end"]
            
            if start_word < 0 or end_word > len(words) or start_word >= end_word:
                print(f"Warning: Invalid word indices for span '{span['text']}': start={start_word}, end={end_word}")
                continue
            
            # Extract the text segment corresponding to the word indices
            span_text = span["text"]  # Use the provided span text instead of reconstructing
            
            # Find character positions for the span text to use with offset_mapping
            char_start = text.find(span_text)
            if char_start == -1:
                # Try alternative approach - reconstruct from words
                reconstructed_text = " ".join(words[start_word:end_word])
                char_start = text.find(reconstructed_text)
                if char_start == -1:
                    print(f"Warning: Couldn't find '{span_text}' in the original text.")
                    print(f"Original text: {text}")
                    continue
                span_text = reconstructed_text  # Use reconstructed text if original not found
                
            char_end = char_start + len(span_text)
            
            # Map character positions to DistilBERT token indices
            start_token = None
            end_token = None
            
            for i, (start_offset, end_offset) in enumerate(offset_mapping):
                if start_offset == 0 and end_offset == 0:  # Skip special tokens
                    continue
                if start_offset <= char_start < end_offset and start_token is None:
                    start_token = i
                if start_offset < char_end <= end_offset:
                    end_token = i + 1
                    break
            
            # Extend end_token if char_end is beyond the last mapped offset
            if start_token is not None and end_token is None:
                end_token = len(offset_mapping) - 1
                for i in range(len(offset_mapping)-1, start_token, -1):
                    if offset_mapping[i][1] > 0:  # Find last non-special token
                        end_token = i + 1
                        break
            
            if start_token is None or end_token is None:
                print(f"Warning: Failed to align span '{span_text}' to DistilBERT tokens.")
                continue
            
            # Verify the aligned text
            aligned_text = " ".join(distilbert_tokens[start_token:end_token])
            aligned_spans.append({
                "start": start_token,
                "end": end_token,
                "text": aligned_text,
                "label": span["label"]
            })
        except Exception as e:
            print(f"Error aligning span '{span['text']}': {e}")
            continue
    
    return aligned_spans
def enumerate_spans(max_len, max_span_len=12):
    
    spans = []
    total_expected = 0
    
    for start in range(max_len):
        span_count_from_this_start = min(max_span_len, max_len - start)
        total_expected += span_count_from_this_start
        
        for length in range(1, span_count_from_this_start + 1):
            end = start + length
            spans.append((start, end))
    
    if len(spans) != total_expected:
        print(f"Warning: Expected {total_expected} spans but generated {len(spans)}")
    print(f"Enumerated {len(spans)} spans, expected {total_expected}")
    return spans, total_expected
def label_spans(enumerated_spans, aligned_spans, distilbert_tokens):
    """Label spans, supporting nested entities with multiple labels or prioritization"""
    labeled_spans = []
    # Define label priority (e.g., PHARAOH is more specific than PERSONAL_DETAILS)
    label_priority = {
        "PHARAOH": 1,
        "PERSONAL_DETAILS": 2,
        "O": 10  # Lowest priority
        # Add other labels as needed
    }
    
    for start, end in enumerated_spans:
        span_tokens = distilbert_tokens[start:end]
        span_text = " ".join(span_tokens)
        clean_span_text = span_text.replace(" ##", "")
        
        # Collect all matching labels
        matching_labels = []
        for aligned in aligned_spans:
            if start == aligned["start"] and end == aligned["end"]:
                matching_labels.append(aligned["label"])
        
        # Choose the highest-priority label (or store all labels)
        if matching_labels:
            label = min(matching_labels, key=lambda x: label_priority.get(x, 5))
        else:
            label = "O"
        
        labeled_spans.append({
            "start": start,
            "end": end,
            "text": clean_span_text,
            "tokens": span_tokens,
            "label": label,
            "all_labels": matching_labels  # Store all matching labels for nested entities
        })
    print(f"Labeled spans count: {len(labeled_spans)}")
    print(f"Sample labeled spans: {labeled_spans[:5]}")
    return labeled_spans
def get_pos_encoding(max_len, d_model=300):
    """
    Generate positional encodings augmented with span-specific features.
    
    Args:
        max_len (int): Maximum sequence length.
        d_model (int): Dimension of the sinusoidal positional encoding.
    
    Returns:
        torch.Tensor: Positional encodings of shape (max_len, d_model + 3) including
                     sinusoidal encodings, normalized position, and token index.
    """
    # Sinusoidal positional encodings
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    
    # Additional feature: normalized position
    normalized_pos = torch.arange(0, max_len, dtype=torch.float) / max_len
    
    # Additional feature: token index
    token_index = torch.arange(0, max_len, dtype=torch.float)
    
    # Combine features
    pe = torch.cat([
        pe,                          # Sinusoidal encodings (d_model)
        normalized_pos.unsqueeze(1), # Normalized position (1)
        token_index.unsqueeze(1)     # Token index (1)
    ], dim=1)
    print(f"Positional encoding shape: {pe.shape}")
    return pe
def get_gazetteer_features(span_text, gazetteer, device=None):
    categories = [
        "pharaohs", "military_terms", "personal_details_terms", "economic_terms",
        "social_terms", "architectural_terms", "religious_terms", "administrative_terms",
        "legacy_terms", "death_terms", "contradiction_terms"
    ]
    
    binary_matches = []
    fuzzy_scores = []
    overlap_scores = []
    
    span_tokens = set(span_text.lower().split())
    
    for category in categories:
        # Binary match
        match = 1 if any(item["normalized"] in span_text.lower() for item in gazetteer.get(category, [])) else 0
        binary_matches.append(match)
        
        # Fuzzy score
        max_fuzzy = max([fuzz.ratio(span_text.lower(), item["normalized"]) for item in gazetteer.get(category, [])], default=0)
        fuzzy_scores.append(max_fuzzy / 100.0)
        
        # Token overlap and edit distance
        max_overlap = 0
        for item in gazetteer.get(category, []):
            item_tokens = set(item["normalized"].split())
            overlap = len(span_tokens & item_tokens) / max(1, len(span_tokens | item_tokens))
            max_overlap = max(max_overlap, overlap)
        overlap_scores.append(max_overlap)
    
    # Combine features (11 binary + 11 fuzzy + 11 overlap/edit)
    features = binary_matches + fuzzy_scores + overlap_scores
    features = torch.tensor(features, dtype=torch.float)
    
    # Move to specified device if provided
    if device is not None:
        features = features.to(device)
    
    # Apply scaling factor to increase gazetteer significance
    scaling_factor = 5.0
    print(f"Gazetteer features shape for '{span_text}': {features.shape}")
    return features * scaling_factor
class PharaohNERDataset(Dataset):
    def __init__(self, features, label_map):
        self.features = features
        self.label_map = label_map
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = self.features[idx]
        return {
            "feature": feature["feature"],
            "label": self.label_map[feature["label"]],
            "start": feature["start"],
            "end": feature["end"]
        }
def get_distilbert_embedding(embeddings, start, end, device):
    if embeddings.shape[-1] != 768:
        print(f"Error: Expected 768D DistilBERT embeddings, got {embeddings.shape[-1]}D")
        return torch.zeros(128, device=device)
    end_idx = min(end, embeddings.shape[0])
    if start >= end_idx or start < 0:
        print(f"Error: Invalid span indices - start: {start}, end: {end}")
        return torch.zeros(128, device=device)
    span_embeds = embeddings[start:end_idx]
    if span_embeds.shape[0] == 0:
        return torch.zeros(128, device=device)
    avg_embeds = torch.mean(span_embeds, dim=0)
    projected = distilbert_projection(avg_embeds)
    print(f"DistilBERT embedding shape for span {start}:{end}: {projected.shape}")
    return projected
  
  
class FeatureProjection(nn.Module):
    def __init__(self, input_dims, output_dim=512):
        super().__init__()
        self.projections = nn.ModuleList([
            nn.Linear(dim, output_dim) for dim in input_dims
        ])
        for proj in self.projections:
            nn.init.xavier_uniform_(proj.weight)
    
    def forward(self, features):
        projected = [proj(feat) for proj, feat in zip(self.projections, features)]
        return torch.stack(projected, dim=1)  # Shape: (batch_size, num_features, output_dim)

class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ffn=2048, dropout=0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, query):
        # x: (batch_size, num_features, d_model)
        # query: (batch_size, 1, d_model)
        # Transpose to (sequence_length, batch_size, d_model)
        x = x.transpose(0, 1)  # Shape: (num_features, batch_size, d_model)
        query = query.transpose(0, 1)  # Shape: (1, batch_size, d_model)
        attn_output, _ = self.attn(query, x, x)  # Shape: (1, batch_size, d_model)
        x = self.norm1(query + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        output = self.norm2(x + self.dropout(ffn_output))
        return output.transpose(0, 1)  # Shape: (batch_size, 1, d_model)

class SpanFeatureAggregator(nn.Module):
    def __init__(self, feature_dims, d_model=512, num_heads=8, num_layers=2):
        super().__init__()
        self.projection = FeatureProjection(feature_dims, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.decoder_layers = nn.ModuleList([
            DecoderBlock(d_model, num_heads) for _ in range(num_layers)
        ])
    
    def forward(self, features):
        batch_size = features[0].shape[0]
        projected = self.projection(features)  # Shape: (batch_size, num_features, d_model)
        cls_token = self.cls_token.expand(batch_size, 1, -1)  # Shape: (batch_size, 1, d_model)
        x = projected
        for layer in self.decoder_layers:
            x = layer(x, cls_token)
        return x.squeeze(1)  # Shape: (batch_size, d_model)
      
      
def prepare_features(labeled_spans, tokenized, fasttext_model, embeddings, text, spacy_doc, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    pos_encoding = get_pos_encoding(512, d_model=300).to(device)
    knowledge_base_path = "D:\\CUFE\\Semester 10\\GP\\chatbot\\knowledge_base.json"
    gazetteer = load_gazetteer(knowledge_base_path)
    if gazetteer is None:
        print("Error: Failed to load gazetteer. Using empty gazetteer.")
        gazetteer = {cat: [] for cat in ["pharaohs", "military_terms", "personal_details_terms", "economic_terms",
                                         "social_terms", "architectural_terms", "religious_terms", "administrative_terms",
                                         "legacy_terms", "death_terms", "contradiction_terms"]}
    expanded_gazetteer = expand_gazetteer(gazetteer)
    
    features = []
    skipped_spans = 0
    processed_spans = 0
    
    for span in labeled_spans:
        start, end = span["start"], span["end"]
        processed_spans += 1
        
        try:
            if start >= end or start < 0 or end > len(tokenized["distilbert_tokens"]):
                print(f"Error: Invalid span indices - start: {start}, end: {end}, max: {len(tokenized['distilbert_tokens'])}")
                skipped_spans += 1
                continue
                
            span_tokens = span["tokens"]
            clean_tokens = [t[2:] if t.startswith("##") else t for t in span_tokens 
                           if t not in ["[CLS]", "[SEP]", "[PAD]"]] or ["unk"]
            
            fasttext_embeds = torch.tensor(
                np.mean([fasttext_model.get_word_vector(t) for t in clean_tokens], axis=0),
                dtype=torch.float, device=device
            )
            print(f"FastText embedding shape for span {start}:{end}: {fasttext_embeds.shape}")
            
            pos_start = min(start, pos_encoding.shape[0]-1)
            pos_end = min(end-1, pos_encoding.shape[0]-1)
            pos_embed = pos_encoding[pos_start] + pos_encoding[pos_end]
            print(f"Positional embedding shape for span {start}:{end}: {pos_embed.shape}")
            
            distilbert_embeds = get_distilbert_embedding(embeddings, start, end, device)
            
            tokens_with_pos = []
            for token in span_tokens:
                if token in ["[CLS]", "[SEP]", "[PAD]"] or token.startswith("##"):
                    tokens_with_pos.append(("X", "None", "None"))
                else:
                    clean_token = token.replace("##", "")
                    for spacy_token in spacy_doc:
                        if spacy_token.text.lower() == clean_token.lower():
                            tokens_with_pos.append((spacy_token.pos_, spacy_token.dep_, spacy_token.ent_type_ or "None"))
                            break
                    else:
                        tokens_with_pos.append(("X", "None", "None"))
            spacy_features = enhanced_syntactic_features(tokens_with_pos).to(device)
            
            gazetteer_features = get_gazetteer_features(
                span_text=span["text"],
                gazetteer=expanded_gazetteer,
                device=device
            )
            
            concatenated = torch.cat([
                fasttext_embeds[:128],  # Truncate to 128D
                pos_embed[:128],       # Truncate to 128D
                distilbert_embeds,     # 128D
                spacy_features,        # 46D
                gazetteer_features,     # 33D
                torch.zeros(49, device=device)
            ], dim=-1)
            
            if concatenated.shape[-1] != 512:
                print(f"Error: Concatenated feature dimension {concatenated.shape[-1]} != 512")
                skipped_spans += 1
                continue
                
            print(f"Concatenated feature shape for span {start}:{end}: {concatenated.shape}")
            features.append({
                "start": start,
                "end": end,
                "feature": concatenated,
                "label": span["label"]
            })
            
        except Exception as e:
            print(f"Error processing span {span}: {e}")
            skipped_spans += 1
            continue
    
    print(f"Processed {processed_spans} spans, skipped {skipped_spans}, final feature count: {len(features)}")
    return features
def fuse_features(feature_paths, output_dir="fused_features", batch_size=32, device="cuda"):
    device = "cpu"
    print(f"Using device: {device} for feature fusion")
    feature_dims = [128, 128, 128, 46, 33]  # FastText, Pos, DistilBERT, spaCy, Gazetteer
    model = SpanFeatureAggregator(feature_dims, d_model=512, num_heads=8, num_layers=2).to(device)
    model.eval()
    
    os.makedirs(output_dir, exist_ok=True)
    fused_results = []
    
    for feature_path in feature_paths:
        try:
            with np.load(feature_path) as data:
                features = data["features"]
                starts = data["starts"]
                ends = data["ends"]
                labels = data["labels"]
            
            if features.shape[-1] != 512:
                print(f"Error: Feature dimension {features.shape[-1]} != 512 in {feature_path}")
                continue
                
            num_features = len(features)
            fused_features = []
            
            for i in range(0, num_features, batch_size):
                batch_features = features[i:i+batch_size]
                batch_size_actual = len(batch_features)
                
                feature_list = [
                    torch.tensor(batch_features[:, :128], dtype=torch.float, device=device),      # FastText
                    torch.tensor(batch_features[:, 128:256], dtype=torch.float, device=device),   # Pos
                    torch.tensor(batch_features[:, 256:384], dtype=torch.float, device=device),   # DistilBERT
                    torch.tensor(batch_features[:, 384:430], dtype=torch.float, device=device),   # spaCy
                    torch.tensor(batch_features[:, 430:463], dtype=torch.float, device=device)    # Gazetteer
                ]
                
                with torch.no_grad():
                    fused = model(feature_list).cpu().numpy()  # (batch_size, 512)
                fused_features.append(fused)
            
            fused_features = np.concatenate(fused_features, axis=0)
            fused_path = os.path.join(output_dir, os.path.basename(feature_path).replace("features_", "fused_"))
            np.savez(
                fused_path,
                features=fused_features,
                starts=starts,
                ends=ends,
                labels=labels
            )
            fused_results.append({
                "original_path": feature_path,
                "fused_path": fused_path,
                "fused_count": len(fused_features)
            })
            print(f"Saved {len(fused_features)} fused features to {fused_path}")
        
        except Exception as e:
            print(f"Error fusing features for {feature_path}: {e}")
            continue
    
    return fused_results
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
distilbert_model = DistilBertModel.from_pretrained("distilbert-base-uncased")
distilbert_model.eval()

def process_question(data, idx):
    """Process a single question with span tracking and validation"""
    try:
        # Step 1: Tokenize
        tokenized = tokenize_text(data["text"])
        if tokenized is None:
            return None
        print(f"Tokenized: {len(tokenized['distilbert_tokens'])} tokens")
        
        # Step 2: Align spans
        aligned_spans = align_spans(
            data["spans"],
            data["text"],
            tokenized["offset_mapping"],
            tokenized["distilbert_tokens"]
        )
        print(f"Aligned spans: {len(aligned_spans)} of {len(data['spans'])}")
        
        # Step 3: Enumerate spans
        max_len = len(tokenized["distilbert_tokens"])
        max_span_len = 12
        enumerated_spans, expected_span_count = enumerate_spans(max_len, max_span_len)
        print(f"Enumerated spans: {len(enumerated_spans)}, Expected: {expected_span_count}")
        
        # Step 4: Label spans
        labeled_spans = label_spans(
            enumerated_spans,
            aligned_spans,
            tokenized["distilbert_tokens"]
        )
        print(f"Labeled spans: {len(labeled_spans)}")
        
        # Step 5: Prepare features
        encodings = tokenized["distilbert_encoding"]
        # Exclude offset_mapping from encodings
        encodings = {k: v.to(device) for k, v in encodings.items() if k in ["input_ids", "attention_mask"]}
        with torch.no_grad():
            outputs = distilbert_model(**encodings)
        embeddings = outputs.last_hidden_state[0]
        
        features = prepare_features(
            labeled_spans=labeled_spans,
            tokenized=tokenized,
            fasttext_model=fasttext_model,
            embeddings=embeddings,
            text=data["text"],
            spacy_doc=tokenized["spacy_doc"],
            device=device
        )
        
        # Save features
        feature_dir = "fused_features"
        os.makedirs(feature_dir, exist_ok=True)
        feature_path = os.path.join(feature_dir, f"features_{idx}.npz")
        np.savez(
            feature_path,
            features=np.array([f["feature"].detach().cpu().numpy() for f in features]),
            starts=np.array([f["start"] for f in features]),
            ends=np.array([f["end"] for f in features]),
            labels=np.array([f["label"] for f in features])
        )
        print(f"Saved {len(features)} features to {feature_path}")
        
        return {
            "text": data["text"],
            "tokenized_length": len(tokenized["distilbert_tokens"]),
            "aligned_spans": aligned_spans,
            "enumerated_span_count": len(enumerated_spans),
            "expected_span_count": expected_span_count,
            "labeled_span_count": len(labeled_spans),
            "feature_count": len(features),
            "feature_path": feature_path
        }
    except Exception as e:
        print(f"Error processing question: {e}")
        traceback.print_exc()
        return None
def preprocess_dataset(dataset_path, output_path="preprocessed_dataset.json"):
    try:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        if not dataset or not isinstance(dataset, list):
            raise ValueError("Dataset must be a non-empty list")
        
        preprocessed_data = []
        feature_paths = []  # Collect feature paths for fusion
        
        for idx, item in enumerate(tqdm(dataset, desc="Processing dataset")):
            result = process_question(item, idx)
            if result:
                preprocessed_data.append(result)
                feature_paths.append(result["feature_path"])  # Add feature path to list
            else:
                print(f"Warning: Failed to process item {idx}")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(preprocessed_data, f, indent=2)
        
        print(f"Saved preprocessed dataset with {len(preprocessed_data)} items to {output_path}")
        
        for idx, item in enumerate(preprocessed_data):
            if item["feature_count"] == 0:
                print(f"Warning: Item {idx} has no features")
            feature_path = item["feature_path"]
            if os.path.exists(feature_path):
                with np.load(feature_path) as data:
                    if "features" in data:
                        features = data["features"]
                        for f_idx, feature in enumerate(features):
                            if len(feature) != 512:
                                print(f"Error: Feature vector in item {idx}, feature {f_idx} has length {len(feature)}, expected 512")
        
        # Fuse features and return both preprocessed data and fusion results
        fused_results = fuse_features(feature_paths, device="cpu")
        
        return preprocessed_data, fused_results
    except Exception as e:
        print(f"Error preprocessing dataset: {e}")
        traceback.print_exc()
        return None, None  # Return None for both values in case of error
def create_test_question():
    test_question = {
        "text": "What does the name 'Meni' imply about King Narmer's reign?",
        "spans": [
            {"start": 4, "end": 5, "text": "'Meni'", "label": "PERSONAL_DETAILS"},
            {"start": 8, "end": 9, "text": "Narmer", "label": "PHARAOH"},
            {"start": 3, "end": 5, "text": "name 'Meni'", "label": "PERSONAL_DETAILS"},
            {"start": 7, "end": 11, "text": "King Narmer's reign", "label": "PERSONAL_DETAILS"}
        ]
    }
    with open("test_question.json", "w", encoding="utf-8") as f:
        json.dump([test_question], f, indent=2)
    print("Created test_question.json")
    return "test_question.json"
if __name__ == "__main__":
    label_map = {
        "PHARAOH": 0, "PERSONAL_DETAILS": 1, "CONTRADICTIONS": 2, "DEATH": 3, "LEGACY": 4,
        "ADMINISTRATION_AND_GOVERNANCE": 5, "RELIGIOUS_PRACTICES": 6, "ARCHITECTURAL_ACHIEVEMENTS": 7,
        "ECONOMIC_POLICIES": 8, "MILITARY_CAMPAIGNS": 9, "SOCIAL_REFORMS": 10, "O": 11
    }
    
    # Use the uploaded questions.json file
    dataset_path = "new_dataset.json"
    
    # Process the dataset
    preprocessed_data, fused_results = preprocess_dataset(dataset_path)