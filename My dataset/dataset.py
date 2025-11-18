from datasets import load_dataset
import pandas as pd
import numpy as np
import ast 

# 1. Load the ARC  Set 
arc_dataset = load_dataset('ai2_arc', 'ARC-Challenge', split='test')

# 2. Load the BRAINTEASER Dataset
try:
    # Syntax: load_dataset(path, name, split)
    brainteaser_dataset = load_dataset('tasksource/brainteasers', 'SP', split='train') 
except Exception as e:
    # If the 'train' split fails (as the dataset might be simple) try 'default'
    print(f"Error loading BRAINTEASER 'train' split: {e}. Trying 'default' split.")
    brainteaser_dataset = load_dataset('tasksource/brainteasers', 'SP', split='default')

# Convert to pandas DataFrames for easy manipulation
arc_df = arc_dataset.to_pandas()
brainteaser_df = brainteaser_dataset.to_pandas()

print("\nBRAINTEASER DataFrame Columns:", brainteaser_df.columns)
print("\nARCDF DataFrame Columns:", arc_df.columns)

# 3. Sampling: get 100 random, clean samples from each dataset
N = 100
np.random.seed(42) # Set seed for reproducible sampling

arc_sample = arc_df.sample(n=N, random_state=42).reset_index(drop=True)
brainteaser_sample = brainteaser_df.sample(n=N, random_state=42).reset_index(drop=True)

# 4. Standardize Formatting 
# Define the Brainteaser formatting function
def format_brainteaser_question(row):
    """Combines question and choices for BRAINTEASER."""
    question = row['question']
    try:
        choices = ast.literal_eval(row['choice_list'])
    except (ValueError, TypeError):
        choices = row['choice_list']
    if isinstance(choices, str):
         return f"{question}\n\n[ERROR: CHOICES MALFORMED]"

    options = "\n".join([f"{chr(65+i)}) {text}" for i, text in enumerate(choices)])
    
    return f"{question}\n\n{options}"

# Define the ARC formatting function
def format_arc_question(row):
    """Combines question and choices for ARC-Challenge."""
    question = row['question']
    choices_text = row['choices']['text'] 
    options = "\n".join([f"{chr(65+i)}) {text}" for i, text in enumerate(choices_text)])
    return f"{question}\n\n{options}"

# Function to map full answer text to option letter
def get_brainteaser_answer_key(row):
    """Maps the correct answer text from 'answer' to its option letter (A, B, C, D)."""
    # Extract and clean choices list
    try:
        choices = ast.literal_eval(row['choice_list'])
    except:
        choices = row['choice_list']
        if not isinstance(choices, list):
            return "ERROR_CHOICES"
    # Extract and clean correct answer text
    correct_text = row['answer'].strip()
    
    # Find the index and convert to letter
    try:
        # Create a stripped list of choices for robust matching
        stripped_choices = [c.strip() for c in choices]
        # Find the index of the stripped correct answer in the stripped choices
        answer_index = stripped_choices.index(correct_text)
        # Convert index (0, 1, 2...) to letter (A, B, C...)
        return chr(65 + answer_index)
        
    except ValueError:
        # If the answer text doesn't exactly match any choice, return original 
        print(f"Warning: Could not map answer '{correct_text}' to choices. Returning original answer for manual check.")
        return row['answer'] 
    except Exception as e:
        return f"ERROR: {e}"


# Apply formatting and create new columns for both datasets

# Prepare ARC sample columns
arc_sample['prompt_text'] = arc_sample.apply(format_arc_question, axis=1)
arc_sample['source'] = 'ARC-Challenge'
arc_sample['correct_answer'] = arc_sample['answerKey']

# Prepare BRAINTEASER sample columns 
brainteaser_sample['prompt_text'] = brainteaser_sample.apply(format_brainteaser_question, axis=1)
brainteaser_sample['source'] = 'BRAINTEASER'
brainteaser_sample['correct_answer'] = brainteaser_sample.apply(get_brainteaser_answer_key, axis=1) 

# 5. Final Dataset Creation

# Define the columns to keep
columns_to_keep = ['source', 'prompt_text', 'correct_answer']

final_arc = arc_sample[columns_to_keep]
final_brainteaser = brainteaser_sample[columns_to_keep] 

# Merge and save
final_dataset_df = pd.concat([final_arc, final_brainteaser], ignore_index=True)
final_dataset_df.to_csv('/Users/safuramayilli/Desktop/master_thesis_dataset.csv', index=False)

print(f"Final dataset created with {len(final_dataset_df)} questions.")