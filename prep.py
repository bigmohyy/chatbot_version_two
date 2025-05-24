import json
import re

def correct_spans(dataset_path, output_path="new_dataset.json"):
    """
    Checks and corrects only the start and end indices of spans in a dataset,
    preserving the original text and labels.
    
    Args:
        dataset_path (str): Path to the input dataset JSON file
        output_path (str): Path where the corrected dataset will be saved
    """
    try:
        # Load the dataset
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        
        corrected_dataset = []
        corrections_made = 0
        total_spans = 0
        
        # Process each question in the dataset
        for item_idx, item in enumerate(dataset):
            text = item["text"]
            spans = item["spans"]
            
            # Split text by words for reference
            words = text.split()
            
            corrected_spans = []
            for span_idx, span in enumerate(spans):
                total_spans += 1
                start = span["start"]
                end = span["end"]
                original_span_text = span["text"]
                label = span["label"]
                
                # Check if start and end are valid
                if start < 0 or end > len(words) or start >= end:
                    print(f"Item {item_idx}: Invalid span indices - start: {start}, end: {end}, max: {len(words)}")
                    
                    # Try to find the correct position of the span text in the original text
                    corrected = False
                    
                    # First try direct text search - keep original text exactly
                    for i in range(len(words) - 1 + 1):
                        # Try different span lengths
                        for j in range(i + 1, min(i + 10, len(words) + 1)):
                            candidate = " ".join(words[i:j])
                            if candidate == original_span_text or clean_text(candidate) == clean_text(original_span_text):
                                corrected_start = i
                                corrected_end = j
                                print(f"  Corrected: {original_span_text} -> start={corrected_start}, end={corrected_end}")
                                corrected_spans.append({
                                    "start": corrected_start,
                                    "end": corrected_end,
                                    "text": original_span_text,  # Keep original text
                                    "label": label
                                })
                                corrected = True
                                corrections_made += 1
                                break
                        if corrected:
                            break
                    
                    # If direct search fails, try fuzzy matching in full text
                    if not corrected:
                        # Try finding the text in the original string
                        original_full_text = text
                        clean_span = clean_text(original_span_text)
                        
                        # First try exact match
                        pattern = re.escape(clean_span)
                        matches = list(re.finditer(pattern, clean_text(original_full_text), re.IGNORECASE))
                        
                        if not matches:
                            # Try with flexible whitespace
                            pattern = re.escape(clean_span).replace("\\ ", "\\s+")
                            matches = list(re.finditer(pattern, clean_text(original_full_text), re.IGNORECASE))
                        
                        if matches:
                            # Find the best match
                            best_match = matches[0]
                            
                            # Get the corresponding word indices
                            match_start_char = best_match.start()
                            match_end_char = best_match.end()
                            
                            # Count words up to these character positions
                            words_before_match = len(original_full_text[:match_start_char].split())
                            full_words_to_match_end = len(original_full_text[:match_end_char].split())
                            
                            # Adjust for word boundaries
                            corrected_start = max(0, words_before_match - 1)
                            corrected_end = full_words_to_match_end
                            
                            # Verify the correction makes sense
                            potential_text = " ".join(words[corrected_start:corrected_end])
                            if clean_text(potential_text).find(clean_text(original_span_text)) == -1:
                                # Fallback - search for each word and calculate range
                                span_words = original_span_text.split()
                                for i in range(len(words)):
                                    if i + len(span_words) <= len(words):
                                        if all(clean_text(words[i+j]) == clean_text(span_words[j]) for j in range(len(span_words))):
                                            corrected_start = i
                                            corrected_end = i + len(span_words)
                                            break
                            
                            print(f"  Fuzzy corrected: {original_span_text} -> start={corrected_start}, end={corrected_end}")
                            corrected_spans.append({
                                "start": corrected_start,
                                "end": corrected_end,
                                "text": original_span_text,  # Always keep original text
                                "label": label
                            })
                            corrections_made += 1
                        else:
                            print(f"  WARNING: Could not find match for span '{original_span_text}' - keeping original")
                            corrected_spans.append(span)  # Keep original span as is
                else:
                    # The indices are valid, but check if they match what we expect
                    span_from_words = " ".join(words[start:end])
                    
                    if clean_text(span_from_words) != clean_text(original_span_text):
                        print(f"Item {item_idx}: Text mismatch - '{original_span_text}' vs '{span_from_words}'")
                        
                        # Try to find the correct position for the original text
                        corrected = False
                        
                        # Search for the original text in the full sentence
                        for i in range(len(words)):
                            for j in range(i + 1, min(i + 10, len(words) + 1)):
                                candidate = " ".join(words[i:j])
                                if candidate == original_span_text or clean_text(candidate) == clean_text(original_span_text):
                                    corrected_start = i
                                    corrected_end = j
                                    print(f"  Found correct position: {original_span_text} -> start={corrected_start}, end={corrected_end}")
                                    corrected_spans.append({
                                        "start": corrected_start,
                                        "end": corrected_end,
                                        "text": original_span_text,  # Keep original text
                                        "label": label
                                    })
                                    corrected = True
                                    corrections_made += 1
                                    break
                            if corrected:
                                break
                        
                        if not corrected:
                            print(f"  WARNING: Keeping original span with mismatch: {original_span_text}")
                            corrected_spans.append(span)  # Keep original if can't find a match
                    else:
                        # Span is correct, keep as is
                        corrected_spans.append(span)
            
            # Create corrected item
            corrected_item = {
                "text": text,
                "spans": corrected_spans
            }
            corrected_dataset.append(corrected_item)
        
        # Save the corrected dataset
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(corrected_dataset, f, indent=2)
        
        print(f"Saved corrected dataset with {len(corrected_dataset)} items to {output_path}")
        print(f"Total spans: {total_spans}, Corrections made: {corrections_made}")
        
        return corrected_dataset
    
    except Exception as e:
        print(f"Error correcting spans: {e}")
        return None

def clean_text(text):
    """Normalize text for comparison by removing punctuation and standardizing whitespace"""
    # Remove punctuation except apostrophes in words like "don't" or "king's"
    text = re.sub(r"([^\w\s']|(?<=\s)'|'(?=\s))", "", text)
    # Standardize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

if __name__ == "__main__":
    # You can provide your dataset path here
    dataset_path = "questions.json"  # Change this to your dataset path
    correct_spans(dataset_path)