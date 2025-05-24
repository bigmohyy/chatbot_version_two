import os
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    BertTokenizer,
    EncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
class PharaohQADataset(Dataset):
    """Dataset for Pharaoh QA that can handle both with and without context scenarios"""

    def __init__(self, data, tokenizer, include_context=True, max_source_length=512, max_target_length=128):
        """
        Args:
            data: List of dictionaries containing questions, answers and optional contexts
            tokenizer: Tokenizer for encoding inputs and outputs
            include_context: Whether to include context in the input
            max_source_length: Maximum length for input sequence
            max_target_length: Maximum length for output sequence
        """
        self.data = data
        self.tokenizer = tokenizer
        self.include_context = include_context
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]
        question = example["question"]
        answer = example["answer"]

        # Format input based on whether to include context and tokenizer type
        if self.include_context and "context" in example:
            context = example["context"]
            # Format differently depending on the model type
            if "t5" in self.tokenizer.__class__.__name__.lower():
                source_text = f"question: {question} context: {context}"
            else:  # BERT-based models
                source_text = f"{question} [SEP] {context}"
        else:
            # No context, just the question
            if "t5" in self.tokenizer.__class__.__name__.lower():
                source_text = f"question: {question}"
            else:  # BERT-based models
                source_text = question

        # Tokenize inputs
        source_encoding = self.tokenizer(
            source_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Tokenize outputs
        target_encoding = self.tokenizer(
            answer,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Prepare return values
        input_ids = source_encoding.input_ids.squeeze()
        attention_mask = source_encoding.attention_mask.squeeze()
        labels = target_encoding.input_ids.squeeze()

        # Replace padding token id with -100 for loss calculation
        if "t5" not in self.tokenizer.__class__.__name__.lower():  # Only for non-T5 models
            labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
class PharaohQASystem:
    """End-to-end system for training and using encoder-decoder models for Pharaoh QA"""

    def __init__(self, model_type="t5", pretrained_model="t5-base"):
        """
        Initialize the QA system

        Args:
            model_type: Type of model to use ("t5" or "bert")
            pretrained_model: Name or path of pretrained model
        """
        self.model_type = model_type.lower()
        self.pretrained_model = pretrained_model
        self.model = None
        self.tokenizer = None
        self.trained_with_context = None

    def initialize_model(self):
        """Initialize model and tokenizer based on model type"""
        if self.model_type == "t5":
            self.model = T5ForConditionalGeneration.from_pretrained(self.pretrained_model)
            self.tokenizer = T5Tokenizer.from_pretrained(self.pretrained_model)
            # Add padding token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        else:  # BERT-based encoder-decoder
            self.model = EncoderDecoderModel.from_encoder_decoder_pretrained(
                self.pretrained_model, self.pretrained_model)
            self.tokenizer = BertTokenizer.from_pretrained(self.pretrained_model)

            # Configure the decoder for BERT models
            self.model.config.decoder_start_token_id = self.tokenizer.cls_token_id
            self.model.config.eos_token_id = self.tokenizer.sep_token_id
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
            self.model.config.vocab_size = self.model.config.encoder.vocab_size

            # Set generation parameters
            self.model.config.max_length = 128
            self.model.config.min_length = 10
            self.model.config.no_repeat_ngram_size = 3
            self.model.config.early_stopping = True
            self.model.config.length_penalty = 2.0
            self.model.config.num_beams = 4

    def load_data(self, json_file):
        """Load QA data from JSON file"""
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Handle both formats: with "data" key or direct list
        if "data" in data:
            return data["data"]
        return data

    def train(self, data_file, output_dir="./pharaoh_qa_model", include_context=True,
             epochs=3, batch_size=8, learning_rate=5e-5, validation_split=0.2,
             early_stopping_patience=2):
        """
        Train the model on pharaoh QA data using a custom training loop

        Args:
            data_file: Path to JSON file with training data
            output_dir: Directory to save model checkpoints
            include_context: Whether to include context in training
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate
            validation_split: Proportion of data to use for validation
            early_stopping_patience: Number of epochs with no improvement before stopping
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Initialize model and tokenizer if not already done
        if self.model is None or self.tokenizer is None:
            self.initialize_model()

        # Load and split data
        data = self.load_data(data_file)
        train_data, eval_data = train_test_split(
            data, test_size=validation_split, random_state=42)

        print(f"Training on {len(train_data)} examples, validating on {len(eval_data)} examples")
        print(f"Using context: {include_context}")

        # Save the context setting for later use
        self.trained_with_context = include_context

        # Create datasets
        train_dataset = PharaohQADataset(
            train_data, self.tokenizer, include_context=include_context)
        eval_dataset = PharaohQADataset(
            eval_data, self.tokenizer, include_context=include_context)

        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        eval_loader = DataLoader(eval_dataset, batch_size=batch_size)

        # Set up the device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)

        # Set up optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        # Set up learning rate scheduler
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )

        # Early stopping variables
        best_eval_loss = float('inf')
        early_stopping_counter = 0

        # Training loop
        print("Starting training...")
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            total_train_loss = 0

            for batch in train_loader:
                # Move batch to device
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                # Forward pass
                self.model.zero_grad()
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss

                # Backward pass
                loss.backward()
                optimizer.step()
                scheduler.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # Evaluation phase
            self.model.eval()
            total_eval_loss = 0

            with torch.no_grad():
                for batch in eval_loader:
                    # Move batch to device
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch["attention_mask"].to(device)
                    labels = batch["labels"].to(device)

                    # Forward pass
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels
                    )
                    loss = outputs.loss

                    total_eval_loss += loss.item()

            avg_eval_loss = total_eval_loss / len(eval_loader)

            print(f"Epoch {epoch+1}/{epochs} - Train loss: {avg_train_loss:.4f}, Eval loss: {avg_eval_loss:.4f}")

            # Save checkpoint
            checkpoint_path = os.path.join(output_dir, f"checkpoint-{epoch+1}")
            os.makedirs(checkpoint_path, exist_ok=True)
            self.model.save_pretrained(checkpoint_path)
            self.tokenizer.save_pretrained(checkpoint_path)

            # Early stopping check
            if avg_eval_loss < best_eval_loss:
                best_eval_loss = avg_eval_loss
                early_stopping_counter = 0
                # Save best model
                best_model_path = os.path.join(output_dir, "best")
                os.makedirs(best_model_path, exist_ok=True)
                self.model.save_pretrained(best_model_path)
                self.tokenizer.save_pretrained(best_model_path)
            else:
                early_stopping_counter += 1
                print(f"No improvement in eval loss. Counter: {early_stopping_counter}/{early_stopping_patience}")

                if early_stopping_counter >= early_stopping_patience:
                    print("Early stopping triggered!")
                    break

        # Save final model
        final_path = os.path.join(output_dir, "final")
        os.makedirs(final_path, exist_ok=True)
        self.model.save_pretrained(final_path)
        self.tokenizer.save_pretrained(final_path)

        # Save a config file indicating whether context was used
        with open(os.path.join(final_path, "qa_config.json"), 'w') as f:
            json.dump({
                "trained_with_context": include_context,
                "model_type": self.model_type
            }, f)

        # Try to load the best model
        best_model_path = os.path.join(output_dir, "best")
        if os.path.exists(best_model_path):
            self.load_trained_model(best_model_path)

        return {
            "train_loss": avg_train_loss,
            "eval_loss": avg_eval_loss,
        }

    def load_trained_model(self, model_path):
        """Load a trained model from path"""
        # Determine model type from saved config if available
        config_path = os.path.join(model_path, "qa_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.model_type = config.get("model_type", self.model_type)
                self.trained_with_context = config.get("trained_with_context", True)

        # Load model and tokenizer based on model type
        if self.model_type == "t5":
            self.model = T5ForConditionalGeneration.from_pretrained(model_path)
            self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        else:  # BERT
            self.model = EncoderDecoderModel.from_pretrained(model_path)
            self.tokenizer = BertTokenizer.from_pretrained(model_path)

        print(f"Model loaded from {model_path}")
        print(f"Model was trained {'with' if self.trained_with_context else 'without'} context")

    def answer_question(self, question, context=None, max_length=128, num_beams=4):
        """
        Generate an answer for a question

        Args:
            question: The question to answer
            context: Optional context for the question
            max_length: Maximum length of generated answer
            num_beams: Number of beams for beam search

        Returns:
            Generated answer as a string
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not initialized or trained. Call initialize_model() or load_trained_model() first.")

        # Format input based on model type and whether it was trained with context
        if self.trained_with_context and context is not None:
            if self.model_type == "t5":
                input_text = f"question: {question} context: {context}"
            else:  # BERT
                input_text = f"{question} [SEP] {context}"
        else:
            if self.model_type == "t5":
                input_text = f"question: {question}"
            else:  # BERT
                input_text = question

        # Tokenize input
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )

        # Move to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate answer
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            num_beams=num_beams,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

        # Decode and return answer
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer

    def batch_evaluate(self, test_data_file, use_context=None):
        """
        Evaluate the model on a test dataset

        Args:
            test_data_file: Path to JSON file with test data
            use_context: Whether to use context in evaluation (defaults to training setting)

        Returns:
            DataFrame with questions, expected answers, generated answers, and context
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not initialized or trained")

        # Use the same context setting as training by default
        if use_context is None:
            use_context = self.trained_with_context

        # Load test data
        test_data = self.load_data(test_data_file)
        results = []

        for example in test_data:
            question = example["question"]
            expected_answer = example["answer"]
            context = example.get("context", None) if use_context else None

            generated_answer = self.answer_question(question, context)

            results.append({
                "question": question,
                "expected_answer": expected_answer,
                "generated_answer": generated_answer,
                "context": context
            })

        return pd.DataFrame(results)
def convert_data_to_json(qa_data, output_file="pharaoh_qa_data.json"):
    """
    Convert simple QA pairs to JSON format

    Args:
        qa_data: List of tuples (question, answer, context)
        output_file: Path to save JSON file
    """
    json_data = {"data": []}

    for item in qa_data:
        if len(item) == 2:  # Just question and answer
            question, answer = item
            json_data["data"].append({
                "question": question,
                "answer": answer
            })
        elif len(item) >= 3:  # Question, answer, and context
            question, answer, context = item[0], item[1], item[2]
            json_data["data"].append({
                "question": question,
                "answer": answer,
                "context": context
            })

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    return output_file
if __name__ == "__main__":
    # Create and train a model without context
    qa_system_without_context = PharaohQASystem(model_type="t5", pretrained_model="t5-small")


    data_file = "/content/questions_answers.json"


    #Train the model
    qa_system_without_context.train(
        data_file=data_file,
        output_dir="./pharaoh_t5_without_context",
        include_context=False,
        epochs=24,
        batch_size=2
    )

    # Example of answering questions
    print("\nTesting without context:")
    test_question = "Hi my name is mostafa"
    # answer = qa_system_without_context.answer_question(test_question)
    # print(f"Q: {test_question}")
    # print(f"A: {answer}")

    # Create and train a model with context
    print("\nCreating and training a model with context...")
    qa_system_with_context = PharaohQASystem(model_type="t5", pretrained_model="t5-small")
    qa_system_with_context.train(
        data_file=data_file,
        output_dir="./pharaoh_t5_with_context",
        include_context=True,
        epochs=15,
        batch_size=2
    )
    
    #Example of answering questions
    print("\nTesting without context:")
    test_question = "What legal reforms did Senusret I implement?"
    answer = qa_system_without_context.answer_question(test_question)
    print(f"Q: {test_question}")
    print(f"A: {answer}")
    print("\nTesting with context:")
    test_question = "How did Senusret I reinforce his divine authority?"
    test_context = "Senusret I's temple constructions and alignment with gods like Amun reinforced his divine status, a key aspect of Middle Kingdom royal legitimacy."
    answer = qa_system_with_context.answer_question(test_question, test_context)
    print(f"Q: {test_question}")
    print(f"A: {answer}")