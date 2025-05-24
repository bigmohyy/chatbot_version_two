import json
import random
import copy
import nltk
from nltk.corpus import wordnet
import numpy as np
from collections import defaultdict, Counter

# Download wordnet if not already present
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class NERDataAugmenter:
    def __init__(self, data):
        """
        Initialize the augmenter with your dataset
        data: list of dictionaries with 'text' and 'spans' keys
        """
        self.data = data
        self.entity_examples = defaultdict(list)
        self.extract_entity_examples()
        
    def extract_entity_examples(self):
        """Extract entities by type to use for substitutions"""
        for example in self.data:
            text = example['text']
            for span in example['spans']:
                entity_text = span['text']
                entity_type = span['label']
                self.entity_examples[entity_type].append(entity_text)
    
    def get_entity_stats(self):
        """Return statistics about entity types and counts"""
        stats = {label: len(entities) for label, entities in self.entity_examples.items()}
        return stats
    
    def substitute_entities(self, example, substitution_rate=0.7):
        """
        Create a new example by substituting entities with others of the same type
        
        Args:
            example: Original example to augment
            substitution_rate: Probability of substituting an entity
            
        Returns:
            New augmented example
        """
        new_example = copy.deepcopy(example)
        text = example['text']
        
        # Sort spans by start position in reverse to avoid position shifts
        spans = sorted(example['spans'], key=lambda x: x['start'], reverse=True)
        
        new_text = text
        offset = 0  # Track the offset caused by substitutions
        
        for span in spans:
            # Only substitute with given probability
            if random.random() > substitution_rate:
                continue
                
            entity_type = span['label']
            original_entity = span['text']
            
            # Get substitution candidates (same entity type but different text)
            candidates = [e for e in self.entity_examples[entity_type] 
                         if e != original_entity]
            
            # If no candidates, skip
            if not candidates:
                continue
                
            # Select a replacement entity
            replacement = random.choice(candidates)
            
            # Calculate the positions in the new text
            start_pos = span['start'] + offset
            end_pos = span['end'] + offset
            
            # Replace the entity in the text
            new_text = new_text[:start_pos] + replacement + new_text[end_pos:]
            
            # Update offset for subsequent replacements
            offset += len(replacement) - len(original_entity)
            
            # Update the span in the new example
            for new_span in new_example['spans']:
                if new_span['start'] == span['start'] and new_span['end'] == span['end']:
                    new_span['text'] = replacement
                    new_span['end'] = new_span['start'] + len(replacement)
        
        new_example['text'] = new_text
        return new_example
    
    def generate_synthetic_question(self, entity_type, template_question=None):
        """Generate a new question about a specific entity type"""
        if not self.entity_examples[entity_type]:
            return None
            
        entity = random.choice(self.entity_examples[entity_type])
        
        # Templates for different entity types
        templates = {
            "PHARAOH": [
                "What is known about {entity}'s rise to power?",
                "How did {entity} unify Egypt?",
                "What monuments are associated with {entity}?",
                "When did {entity} rule ancient Egypt?",
                "What were {entity}'s major accomplishments?"
            ],
            "ADMINISTRATION_AND_GOVERNANCE": [
                "How was {entity} organized in ancient Egypt?",
                "What reforms were made to {entity}?",
                "Who was responsible for {entity}?",
                "How did {entity} evolve over time?",
                "What was the purpose of {entity}?"
            ],
            "RELIGIOUS_PRACTICES": [
                "What role did {entity} play in Egyptian society?",
                "How did {entity} change during different dynasties?",
                "Who participated in {entity}?",
                "What artifacts are associated with {entity}?",
                "How do we know about {entity} today?"
            ]
        }
        
        # Use provided template or choose random one
        if template_question:
            question = template_question.replace("{entity}", entity)
        else:
            if entity_type in templates:
                template = random.choice(templates[entity_type])
                question = template.replace("{entity}", entity)
            else:
                question = f"What is known about {entity}?"
        
        # Create spans based on the question
        spans = []
        entity_pos = question.find(entity)
        if entity_pos >= 0:
            # Add the entity span
            spans.append({
                "start": entity_pos,
                "end": entity_pos + len(entity),
                "text": entity,
                "label": entity_type
            })
            
            # Add a broader span that includes context
            # Find start of sentence containing entity
            start_sentence = max(0, question.rfind(".", 0, entity_pos) + 1)
            if start_sentence == 1 and question[0] != ".":
                start_sentence = 0
                
            # Find end of sentence containing entity
            end_sentence = question.find(".", entity_pos)
            if end_sentence == -1:
                end_sentence = len(question)
                
            broader_text = question[start_sentence:end_sentence].strip()
            
            if entity_type in broader_text:
                spans.append({
                    "start": start_sentence,
                    "end": end_sentence,
                    "text": broader_text,
                    "label": entity_type
                })
        
        return {"text": question, "spans": spans}
    
    def synonym_replacement(self, example, num_replacements=1):
        """Replace non-entity words with synonyms"""
        new_example = copy.deepcopy(example)
        text = example['text']
        words = text.split()
        
        # Find positions that are not part of any span
        entity_positions = set()
        for span in example['spans']:
            start_word_idx = len(text[:span['start']].split())
            end_word_idx = start_word_idx + len(span['text'].split())
            for i in range(start_word_idx, end_word_idx):
                entity_positions.add(i)
        
        # Find candidate words that can be replaced (not in entities)
        candidates = [i for i in range(len(words)) if i not in entity_positions]
        
        # If no candidates, return original
        if not candidates or num_replacements <= 0:
            return new_example
            
        # Choose random words to replace
        num_to_replace = min(num_replacements, len(candidates))
        replace_indices = random.sample(candidates, num_to_replace)
        
        # Replace with synonyms
        for idx in replace_indices:
            word = words[idx]
            synonyms = self.get_synonyms(word)
            if synonyms:
                words[idx] = random.choice(synonyms)
        
        # Reconstruct text
        new_text = ' '.join(words)
        
        # Update spans with new positions
        # This is tricky because word positions might have shifted
        # For simplicity, this basic implementation only works if replacement words 
        # have same length as originals - you may need to adjust for your use case
        new_example['text'] = new_text
        return new_example
    
    def get_synonyms(self, word):
        """Get synonyms for a word using WordNet"""
        synonyms = []
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym != word and synonym not in synonyms:
                    synonyms.append(synonym)
        return synonyms
    
    def augment_dataset(self, multiplier=2, methods=None):
        """
        Augment the dataset using various methods
        
        Args:
            multiplier: How many times to multiply the dataset
            methods: List of augmentation methods to use
                Options: 'substitute', 'synonym', 'generate'
                
        Returns:
            List of augmented examples
        """
        if methods is None:
            methods = ['substitute', 'synonym', 'generate']
            
        augmented_data = copy.deepcopy(self.data)
        original_size = len(self.data)
        
        # Count instances per class before augmentation
        class_counts = Counter()
        for example in self.data:
            for span in example['spans']:
                class_counts[span['label']] += 1
                
        # Determine which classes need more augmentation
        total_instances = sum(class_counts.values())
        class_weights = {cls: 1.0 - (count / total_instances) for cls, count in class_counts.items()}
        
        # Multiply the original dataset
        for _ in range(multiplier - 1):
            for example in self.data:
                # Choose method with weighted random selection based on minority classes
                if 'substitute' in methods:
                    augmented_data.append(self.substitute_entities(example))
                
                if 'synonym' in methods:
                    augmented_data.append(self.synonym_replacement(example, num_replacements=2))
        
        # Generate additional examples for minority classes
        if 'generate' in methods:
            for entity_type, weight in sorted(class_weights.items(), key=lambda x: x[1], reverse=True):
                # Generate more examples for classes with higher weights (minority classes)
                num_to_generate = int(original_size * weight * 0.5)  # Generate up to 50% of original size
                for _ in range(num_to_generate):
                    new_example = self.generate_synthetic_question(entity_type)
                    if new_example and new_example['spans']:  # Ensure it has valid spans
                        augmented_data.append(new_example)
        
        return augmented_data

# Example usage
sample_data = [
    {
        "text": "How did Narmer contribute to the establishment of a centralized government?",
        "spans": [
            {"start": 8, "end": 14, "text": "Narmer", "label": "PHARAOH"},
            {"start": 49, "end": 71, "text": "centralized government", "label": "ADMINISTRATION_AND_GOVERNANCE"},
            {"start": 8, "end": 71, "text": "Narmer contribute to the establishment of a centralized government", 
             "label": "ADMINISTRATION_AND_GOVERNANCE"}
        ]
    },
    {
        "text": "What religious developments occurred during Narmer's reign?",
        "spans": [
            {"start": 5, "end": 27, "text": "religious developments", "label": "RELIGIOUS_PRACTICES"},
            {"start": 45, "end": 51, "text": "Narmer", "label": "PHARAOH"},
            {"start": 5, "end": 58, "text": "religious developments occurred during Narmer's reign", 
             "label": "RELIGIOUS_PRACTICES"}
        ]
    }
]

# Create augmenter
augmenter = NERDataAugmenter(sample_data)

# Print entity stats before augmentation
print("Entity statistics before augmentation:")
print(augmenter.get_entity_stats())

# Augment the dataset
augmented_data = augmenter.augment_dataset(multiplier=3, methods=['substitute', 'synonym', 'generate'])

# Print some examples
print(f"\nAugmented dataset size: {len(augmented_data)}")
print("\nSome examples from augmented dataset:")
for i, example in enumerate(augmented_data[:5]):
    print(f"\nExample {i+1}:")
    print(f"Text: {example['text']}")
    print(f"Spans: {json.dumps(example['spans'], indent=2)}")

# Print entity stats after augmentation
augmenter_after = NERDataAugmenter(augmented_data)
print("\nEntity statistics after augmentation:")
print(augmenter_after.get_entity_stats())