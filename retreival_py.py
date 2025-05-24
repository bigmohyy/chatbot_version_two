import json
import spacy
import import_ipynb
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
import sentence_transformers
import transformers
import torch
import pickle
from sentence_transformers import SentenceTransformer
from preprocessing_py import spacy_model
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from nltk.corpus import wordnet
from sentence_transformers import util
from ner_model_py import BiLSTMCRF, predict_tags_from_text  




def process_new_question_with_ner(text, model_path="best_bilstm_crf_span.pt", label_map_path="label_map.pkl"):
    """
    Process a new question with tokenization and span-based NER.
    
    Args:
        text: Input question text
        model_path: Path to the NER model
        label_map_path: Path to the label map
    
    Returns:
        dict: Dictionary containing tokens and NER predictions
    """
    # Process text with spaCy for tokens
    doc = spacy_model(text)
    tokens = [token.text for token in doc]
    lemmas = [token.lemma_.lower() for token in doc]
    non_stop_lemmas = [token.lemma_.lower() for token in doc if not token.is_stop]
    
    # Get NER predictions using the multi-view span-based model
    # predictions = predict_tags_from_text(
    #     text, 
    #     model_path=model_path, 
    #     label_map_path=label_map_path
    # )
    
    return {
        "tokens": tokens,
        "lemmas": lemmas,
        "non_stop_lemmas": non_stop_lemmas,
        "predictions": []
    }
    
    

with open("preprocessed_knowledge_base.json", "r") as f:
    knowledge_base = json.load(f)



def get_pharaoh_from_predictions(predictions):
    """
    Extract pharaoh from span-based NER predictions.
    
    Args:
        predictions: List of prediction dictionaries from predict_tags_from_text
    
    Returns:
        str: Extracted pharaoh name or None
    """
    pharaoh_predictions = [p for p in predictions if p["label"] == "PHARAOH"]
    # Sort by confidence
    pharaoh_predictions = sorted(pharaoh_predictions, key=lambda x: x["confidence"], reverse=True)
    
    if pharaoh_predictions:
        return pharaoh_predictions[0]["text"].title()
    return None

def extract_entities_from_predictions(predictions):
    """
    Extract entities from span-based NER predictions.
    
    Args:
        predictions: List of prediction dictionaries from predict_tags_from_text
    
    Returns:
        list: List of tuples (entity, entity_type)
    """
    entities = []
    for pred in predictions:
        entities.append((pred["text"].lower(), pred["label"]))
    return entities

def convert_ner_to_labeled_query(ner_output):
    """
    Convert NER output to a list of tuples with combined entities and their types.
    e.g., [('co', 'B-CONTRADICTIONS'), ('-', 'I-CONTRADICTIONS'), ('regency', 'I-CONTRADICTIONS')]
    → [('co-regency', 'CONTRADICTIONS')]
    
    Args:
        ner_output: List of tuples [(token, tag), ...] from NER model.
    
    Returns:
        List of tuples [(entity, entity_type), ...].
    """
    labeled_entities = []
    i = 0
    while i < len(ner_output):
        token, tag = ner_output[i]
        if tag.startswith("B-"):
            entity_type = tag.split('-')[-1].upper()  # e.g., 'B-CONTRADICTIONS' → 'CONTRADICTIONS'
            entity_tokens = [token.lower()]
            # Collect subsequent I- tags of the same type
            j = i + 1
            while j < len(ner_output):
                next_token, next_tag = ner_output[j]
                if next_tag == f"I-{tag.split('-')[-1]}":
                    entity_tokens.append(next_token.lower())
                    j += 1
                else:
                    break
            # Combine tokens
            if '-' in entity_tokens:
                # Handle hyphenated terms like 'co-regency'
                entity = ''.join(entity_tokens)
            else:
                # Join with spaces for terms like '12th dynasty'
                entity = ' '.join(entity_tokens)
            labeled_entities.append((entity, entity_type))
            i = j
        else:
            i += 1
    return labeled_entities

def map_synonym_to_dictionary(word, kb_dictionary, kb_word_embeddings, sentence_model):
    """
    Map a word to the closest word in the knowledge base dictionary using WordNet synonyms.
    
    Args:
        word (str): Query word to map.
        kb_dictionary (set): Set of words from knowledge base.
        kb_word_embeddings (dict): Dictionary of {word: embedding} for knowledge base words.
        sentence_model (SentenceTransformer): Model to compute embeddings.
    
    Returns:
        str: Closest word in kb_dictionary or original word if no match.
    """
    word = word.lower()
    
    # If word is in dictionary, return it
    if word in kb_dictionary:
        return word
    
    # Get WordNet synonyms
    synonyms = set()
    for synset in wordnet.synsets(word):
        for lemma in synset.lemmas():
            synonym = lemma.name().lower().replace('_', ' ')
            synonyms.add(synonym)
    
    if not synonyms:
        return word  # No synonyms found, return original
    
    # Compute embedding for synonyms
    synonym_embeddings = sentence_model.encode(list(synonyms), convert_to_numpy=True)
    
    # Find closest dictionary word
    max_similarity = -1
    closest_word = word
    for dict_word, dict_embedding in kb_word_embeddings.items():
        for syn_embedding in synonym_embeddings:
            similarity = util.cos_sim(syn_embedding, dict_embedding).item()
            if similarity > max_similarity:
                max_similarity = similarity
                closest_word = dict_word
    
    # Only replace if similarity is high enough
    return closest_word if max_similarity > 0.5 else word

def expand_query(tokens, kb_dictionary, kb_word_embeddings, sentence_model):
    """
    Expand query by mapping out-of-vocabulary words to knowledge base words.
    
    Args:
        tokens (list): Query tokens to expand.
        kb_dictionary (set): Set of knowledge base words.
        kb_word_embeddings (dict): Dictionary of {word: embedding} for knowledge base words.
        sentence_model (SentenceTransformer): Model to compute embeddings.
    
    Returns:
        list: Expanded list of tokens.
    """
    expanded = []
    for token in tokens:
        token_lower = token.lower()
        # Map token to closest dictionary word if not in kb_dictionary
        mapped_token = map_synonym_to_dictionary(token_lower, kb_dictionary, kb_word_embeddings, sentence_model)
        expanded.append(mapped_token)
        # Add domain-specific synonyms for key terms
        domain_synonyms = {
            "campaign": ["expedition", "military operation"],
            "region": ["territory", "area", "land"],
            "wife": ["spouse", "queen"],
            "parent": ["father", "mother"],
            "dynasty": ["family", "lineage"],
            "battle": ["conflict", "war"],
            "temple": ["shrine", "monument"]
        }
        if mapped_token in domain_synonyms:
            expanded.extend(domain_synonyms[mapped_token])
    
    return list(set(expanded))
def retrieve_bm25_approach1(question_tokens, predictions, kb_dictionary, kb_word_embeddings, sentence_model, metadata,documents,bm25, top_k=10):
    # Map entity types to knowledge base sections
    section_mapping = {
        "MILITARY_CAMPAIGNS": "military_campaigns",
        "PERSONAL_DETAILS": "personal_details",
        "ADMINISTRATION_AND_GOVERNANCE": "administration_and_governance",
        "ECONOMIC_POLICIES": "economic_policies",
        "SOCIAL_REFORMS": "social_reforms",
        "ARCHITECTURAL_ACHIEVEMENTS": "architectural_achievements",
        "RELIGIOUS_PRACTICES": "religious_practices",
        "LEGACY": "legacy",
        "DEATH": "death",
        "CONTRADICTIONS": "contradictions"
    }

    # Extract entities from predictions, weighting by confidence
    entities = []
    section_filter = None
    max_confidence = 0.0
    max_section = None
    
    # Extract entities and find the section with highest confidence
    labeled_entities = extract_entities_from_predictions(predictions)
    for entity, entity_type in labeled_entities:
        # Find corresponding prediction to get confidence score
        matching_pred = next((p for p in predictions if p["text"].lower() == entity.lower() and p["label"] == entity_type), None)
        confidence = matching_pred["confidence"] if matching_pred else 0.5
        
        entities.append(entity.lower())
        if entity_type == "PHARAOH":
            # Add pharaoh multiple times based on confidence
            if confidence > 0.8:
                # High confidence pharaoh - add extra times
                entities.append(entity.lower())
                entities.append(entity.lower())
            elif confidence > 0.6:
                # Medium confidence - add one extra time
                entities.append(entity.lower())
        
        # Determine section filter based on highest confidence entity
        if entity_type in section_mapping and confidence > max_confidence:
            max_confidence = confidence
            max_section = section_mapping[entity_type]
    
    if max_section and max_confidence > 0.7:
        section_filter = max_section

    print("Ana hena gowa bm25")
    print(f"Entities: {entities}")
    print(f"Section Filter: {section_filter}\n")
    
    # Expand query with synonym mapping
    cleaned_question_tokens = [token for token in question_tokens if token.isalnum()]
    combined_query = cleaned_question_tokens + entities
    combined_query = expand_query(combined_query, kb_dictionary, kb_word_embeddings, sentence_model)
    print("Ana hena gowa bm25 #2")
    print(f"Combined Query: {combined_query}\n")
    
    pharaoh = get_pharaoh_from_predictions(predictions)
    print("Detected Pharaoh:", pharaoh)
    
    if pharaoh and pharaoh in knowledge_base:
        filtered_docs = []
        filtered_meta = []
        filtered_indices = []
        for i, meta in enumerate(metadata):
            if meta["pharaoh"].lower().replace(" ", "") == pharaoh.lower().replace(" ", ""):
                if section_filter and meta["section"] != section_filter:
                    continue
                filtered_docs.append(documents[i])
                filtered_meta.append(meta)
                filtered_indices.append(i)
        
        print(f"Filtered Documents ({len(filtered_docs)}):")
        for doc, meta in zip(filtered_docs, filtered_meta):
            print(f"Doc: {doc}, Text: {meta['original_text']}")
        
        if not filtered_docs:
            print(f"No documents found for pharaoh: {pharaoh} in section: {section_filter}")
            scores = bm25.get_scores(combined_query)
            print("BM25 Scores (fallback):", scores)
            top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
            results = []
            for idx in top_indices:
                results.append({
                    "score": scores[idx],
                    "metadata": metadata[idx],
                    "text": metadata[idx]["original_text"],
                    "global_index": idx
                })
            return results
        
        temp_bm25 = BM25Okapi(filtered_docs)
        scores = temp_bm25.get_scores(combined_query)
        print("BM25 Scores:", scores)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "score": scores[idx],
                "metadata": filtered_meta[idx],
                "text": filtered_meta[idx]["original_text"],
                "global_index": filtered_indices[idx]
            })
        return results
    else:
        print("No pharaoh detected, using full BM25 search")
        scores = bm25.get_scores(combined_query)
        print("BM25 Scores:", scores)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for idx in top_indices:
            results.append({
                "score": scores[idx],
                "metadata": metadata[idx],
                "text": metadata[idx]["original_text"],
                "global_index": idx
            })
        return results
    
    
sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
sentences = [entry["original_text"] if isinstance(entry, dict) else entry for _, sections in knowledge_base.items() for section, entries in sections.items() for entry in entries]
embeddings = sentence_model.encode(sentences, convert_to_numpy=True)
embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dim)
index.add(embeddings)

def retrieve_faiss(question, predictions,metadata, top_k=3, candidate_metadata=None):
    entities = []
    for pred in predictions:
        if pred["label"] == "PHARAOH":
            entities.append(pred["text"].lower())
        else:
            entities.append(pred["text"].lower())
    
    print("Ana hena gowa faiss")
    print(f"Entities: {entities}\n")
    
    enhanced_query = question + " " + " ".join(entities)
    print("Ana hena gowa faiss #2")
    print(enhanced_query)
    
    query_embedding = sentence_model.encode([enhanced_query], convert_to_numpy=True)
    
    if candidate_metadata is None:
        distances, indices = index.search(query_embedding, top_k)
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "distance": distances[0][i],
                "metadata": metadata[idx],
                "text": metadata[idx]["original_text"],
                "index": idx
            })
    else:
        candidate_sentences = [meta["original_text"] for meta in candidate_metadata]
        candidate_embeddings = sentence_model.encode(candidate_sentences, convert_to_numpy=True)
        temp_index = faiss.IndexFlatL2(embedding_dim)
        temp_index.add(candidate_embeddings)
        distances, indices = temp_index.search(query_embedding, min(top_k, len(candidate_metadata)))
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "distance": distances[0][i],
                "metadata": candidate_metadata[idx],
                "text": candidate_metadata[idx]["original_text"],
                "index": idx
            })
    
    return results
def retrieve_hybrid_approach1(question, question_tokens, predictions, kb_dictionary, kb_word_embeddings, sentence_model,metadata,documents,bm25, top_k=3, bm25_threshold=0.1, bm25_weight=0.7, faiss_weight=0.3):
    # Debug: Inspect knowledge base
    pharaoh = get_pharaoh_from_predictions(predictions)
    print(f"Knowledge Base for {pharaoh} (military_campaigns):")
    print(knowledge_base.get(pharaoh, {}).get("military_campaigns", []))
    
    bm25_results = retrieve_bm25_approach1(question_tokens, predictions, kb_dictionary, kb_word_embeddings, sentence_model,metadata=metadata, documents=documents, bm25=bm25, top_k=10)
    
    if not bm25_results or all(res["score"] <= 0 for res in bm25_results):
        print("No valid BM25 candidates, using FAISS")
        faiss_results = retrieve_faiss(question, predictions,metadata=metadata, top_k=top_k, candidate_metadata=None)
        results = [{
            "combined_score": faiss_weight * (1 - (res["distance"] / (res["distance"] + 1))),
            "bm25_score": 0.0,
            "faiss_distance": res["distance"],
            "metadata": res["metadata"],
            "text": res["text"]
        } for res in faiss_results]
        return results
    
    bm25_candidates = [(i, res["score"]) for i, res in enumerate(bm25_results) if res["score"] > bm25_threshold]
    bm25_indices = [i for i, score in sorted(bm25_candidates, key=lambda x: x[1], reverse=True)]
    
    if not bm25_indices:
        print(f"No BM25 candidates above threshold {bm25_threshold}, using BM25 only")
        results = []
        max_bm25 = max(res["score"] for res in bm25_results if res["score"] > 0) if any(res["score"] > 0 for res in bm25_results) else 1
        for res in bm25_results[:top_k]:
            bm25_norm = res["score"] / max_bm25 if res["score"] > 0 else 0.0
            results.append({
                "combined_score": bm25_weight * bm25_norm,
                "bm25_score": res["score"],
                "faiss_distance": None,
                "metadata": res["metadata"],
                "text": res["text"]
            })
        return results
    
    candidate_metadata = [bm25_results[i]["metadata"] for i in bm25_indices]
    faiss_results = retrieve_faiss(question, predictions, metadata=metadata, top_k=min(top_k, len(candidate_metadata)), candidate_metadata=candidate_metadata)
    
    results = []
    max_bm25 = max(res["score"] for res in bm25_results if res["score"] > 0) if any(res["score"] > 0 for res in bm25_results) else 1
    for faiss_res in faiss_results:
        faiss_idx = faiss_res["index"]
        orig_idx = bm25_indices[faiss_idx]
        bm25_score = bm25_results[orig_idx]["score"]
        bm25_norm = bm25_score / max_bm25 if bm25_score > 0 else 0.0
        faiss_norm = 1 - (faiss_res["distance"] / (faiss_res["distance"] + 1))
        # Add section relevance bonus for military_campaigns
        section_bonus = 0.1 if faiss_res["metadata"]["section"] == "military_campaigns" else 0.0
        combined_score = bm25_weight * bm25_norm + faiss_weight * faiss_norm + section_bonus
        results.append({
            "combined_score": combined_score,
            "bm25_score": bm25_score,
            "faiss_distance": faiss_res["distance"],
            "metadata": faiss_res["metadata"],
            "text": faiss_res["text"]
        })
    
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]

# # Example usage
# question = "How did Seti I contribute to the New Kingdom's prosperity?"

# # Process question with new NER approach
# processed_question = process_new_question_with_ner(question)
# question_tokens = processed_question["non_stop_lemmas"]
# predictions = processed_question["predictions"]

# print("Question Tokens:", question_tokens)
# print("NER Predictions:")
# for pred in predictions:
#     print(f"{pred['text']} ({pred['label']}) - Confidence: {pred['confidence']:.4f}")

# # Get hybrid retrieval results
# hybrid_results = retrieve_hybrid_approach1(
#     question=question,
#     question_tokens=question_tokens,
#     predictions=predictions,
#     kb_dictionary=kb_dictionary,
#     kb_word_embeddings=kb_word_embeddings,
#     sentence_model=sentence_model
# )

# # Display results
# for result in hybrid_results:
#     print(f"Combined Score: {result['combined_score']:.4f}")
#     print(f"BM25: {result['bm25_score']:.4f}")
#     faiss_dist = result['faiss_distance']
#     print(f"FAISS: {faiss_dist:.4f}" if faiss_dist is not None else "FAISS: N/A")
#     print(f"Pharaoh: {result['metadata']['pharaoh']}, Section: {result['metadata']['section']}")
    print(f"Text: {result['text']}\n")
    
# Run the test
if __name__ == "__main__":
    dataset_path = "processed_questions.json"
    output_path = "retrieval_results.json"
    #save_retrieval_results(dataset_path, output_path)