"""VERBATIM copy of split_answer_string / parse_model_answers / is_correct and LETTER_TO_INDEX
from Fancy0423/SIV-Bench evaluate/evaluate_sivbench.py (commit 3432cff3, 2025-05-14).
Do not edit. tests/test_offline.py checks this file against official_ref/evaluate_sivbench.py."""
import copy
import re

LETTER_TO_INDEX = {
    "A": 0,
    "B": 1,
    "C": 2,
    "D": 3,
    "E": 4,
    "F": 5,
    "G": 6,
    "H": 7,
    "I": 8,
    "J": 9,
    "K": 10,
    "L": 11,
    "M": 12,
    "N": 13,
}

def split_answer_string(answer_string, original_questions):
    parsed_answers = {}
    has_q_format = False
    lines = answer_string.strip().split('\n')
    processed_indices = set()

    pattern = re.compile(r"Q(\d+):\s*(.*?)(?=\nQ\d+:|\Z)", re.IGNORECASE | re.DOTALL)
    pattern_2 = re.compile(r"A(\d+):\s*(.*?)(?=\nA\d+:|\Z)", re.IGNORECASE | re.DOTALL)
    pattern_3 = re.compile(r"(\d+)\.\s*(.*?)(?=\n\d+\.\s|\Z)", re.DOTALL)
    matches = pattern.findall(answer_string)
    matches_2 = pattern_2.findall(answer_string)
    matches_3 = pattern_3.findall(answer_string)

    if matches:
        has_q_format = True
        for match in matches:
            try:
                q_index = int(match[0]) - 1 # Convert Q number to 0-based index
                answer_text = match[1].strip()
                if 0 <= q_index < len(original_questions):
                    question_text = original_questions[q_index]
                    parsed_answers[question_text] = answer_text
                    processed_indices.add(q_index)
                else:
                    print(f"Warning: Q number {match[0]} out of range for questions: {original_questions}")
                    # If index is out of range, parsing is unreliable, fall back to raw
                    return {}, answer_string
            except ValueError:
                 print(f"Warning: Could not parse Q number from match: {match}")
                 return {}, answer_string # Fallback if Q number isn't an int
            except Exception as e:
                print(f"Warning: Error parsing match '{match}': {e}")
                return {}, answer_string # General fallback

        # Check if all original questions were covered if Q format was found
        if len(parsed_answers) != len(original_questions) and len(original_questions) > 0:
             print(f"Warning: Mismatch between parsed answers ({len(parsed_answers)}) and original questions ({len(original_questions)}) for answer string: {answer_string}")
             # Decide if fallback is needed. Maybe only if *no* matches were found?
             # Let's stick with parsed for now, but keep raw as secondary option.  
    
    elif matches_2:
        has_q_format = True
        for match in matches_2:
            try:
                q_index = int(match[0]) - 1 # Convert Q number to 0-based index
                answer_text = match[1].strip()
                if 0 <= q_index < len(original_questions):
                    question_text = original_questions[q_index]
                    parsed_answers[question_text] = answer_text
                    processed_indices.add(q_index)
                else:
                    print(f"Warning: Q number {match[0]} out of range for questions: {original_questions}")
                    # If index is out of range, parsing is unreliable, fall back to raw
                    return {}, answer_string
            except ValueError:
                 print(f"Warning: Could not parse Q number from match: {match}")
                 return {}, answer_string # Fallback if Q number isn't an int
            except Exception as e:
                print(f"Warning: Error parsing match '{match}': {e}")
                return {}, answer_string # General fallback

        # Check if all original questions were covered if Q format was found
        if len(parsed_answers) != len(original_questions) and len(original_questions) > 0:
             print(f"Warning: Mismatch between parsed answers ({len(parsed_answers)}) and original questions ({len(original_questions)}) for answer string: {answer_string}")
             # Decide if fallback is needed. Maybe only if *no* matches were found?
             # Let's stick with parsed for now, but keep raw as secondary option. 

    elif matches_3:
        has_q_format = True
        for match in matches_3:
            try:
                q_index = int(match[0]) - 1 # Convert Q number to 0-based index
                answer_text = match[1].strip()
                if 0 <= q_index < len(original_questions):
                    question_text = original_questions[q_index]
                    parsed_answers[question_text] = answer_text
                    processed_indices.add(q_index)
                else:
                    print(f"Warning: Q number {match[0]} out of range for questions: {original_questions}")
                    # If index is out of range, parsing is unreliable, fall back to raw
                    return {}, answer_string
            except ValueError:
                 print(f"Warning: Could not parse Q number from match: {match}")
                 return {}, answer_string
        # Check if all original questions were covered if Q format was found
        if len(parsed_answers) != len(original_questions) and len(original_questions) > 0:
             print(f"Warning: Mismatch between parsed answers ({len(parsed_answers)}) and original questions ({len(original_questions)}) for answer string: {answer_string}")
             # Decide if fallback is needed. Maybe only if *no* matches were found?
             # Let's stick with parsed for now, but keep raw as secondary option.
        
    # If no "Q<number>:" format was found, and there's exactly one question
    elif not has_q_format and len(original_questions) == 1:
        question_text = original_questions[0]
        parsed_answers[question_text] = answer_string.strip()

    # If parsing failed, or format is ambiguous (e.g., no Q numbers but multiple questions)
    # Return empty parsed dict and the raw string as fallback
    if not parsed_answers and original_questions:
        print(f"Warning: Could not reliably parse answers or ambiguity detected. Using raw answer for: {answer_string}")
        return {}, answer_string
    elif not original_questions and answer_string:
         print(f"Warning: Received answers but no original questions found for a video? Raw answer: {answer_string}")
         return {}, answer_string # Fallback


    # Return parsed answers, and potentially the raw string if parsing was partial/weird
    # Let's return raw string only if parsing completely failed or was ambiguous (handled above)
    # If parsing succeeded (even partially), don't provide raw string as primary fallback
    # But maybe provide it *in addition*? Let's return raw string for *all* cases where parsing was attempted
    # so the caller can decide. Let's refine: return raw only if parsing failed/ambiguous.
    if not parsed_answers and original_questions: # Condition for fallback already checked above
        return {}, answer_string
    else:
        # If we successfully parsed *something*, return parsed + None fallback
        # If we had Q format but it didn't match count, it's still parsed.
        return parsed_answers, None
    
def parse_model_answers(qa_src_data, model_answer):
    all_qa_questions_map = {}
    for item in qa_src_data:
        video_path = item.get("video_path")
        qa_pairs_data = item.get("QA_pairs", {}).get("qa_pairs", [])
        if not video_path or not qa_pairs_data:
            continue
        all_qa_questions_map[video_path] = [qa.get("question") for qa in qa_pairs_data if qa.get("question")]
    
    parsed_model_answers = {}
    for video_path, answer_string in model_answer.items():
        original_questions = all_qa_questions_map.get(video_path, [])
        if not original_questions:
            print(f"Warning: No original questions found in all_qa.json for path: {video_path}. Storing raw answer.")
            parsed_model_answers[video_path] = ({}, answer_string) # Store raw answer if no questions to map to
            continue
            
        # Ensure answer_string is actually a string before parsing
        if isinstance(answer_string, str):
            parsed_q_to_a, raw_fallback = split_answer_string(answer_string, original_questions)
            parsed_model_answers[video_path] = (parsed_q_to_a, raw_fallback)
        else:

            print(f"Warning: Expected string answer for {video_path}, got {type(answer_string)}. Value: {answer_string}. Storing as raw.")
            # Store the non-string value as the 'raw' fallback directly
            parsed_model_answers[video_path] = ({}, str(answer_string)) # Convert to string just in case

    answer_data = copy.deepcopy(qa_src_data)
    for item in answer_data:
        video_path = item.get("video_path")
        if not video_path:
            continue
        q_to_a_map, raw_answer_fallback = parsed_model_answers.get(video_path, ({}, None))
        qa_pairs_list = item.get("QA_pairs", {}).get("qa_pairs", [])
        if not qa_pairs_list:
            continue

        for qa_pair in qa_pairs_list:
            question_text = qa_pair.get("question")
            if not question_text:
                qa_pair["model_answer"] = "Error: QA pair has no question text"
                continue
            specific_answer = q_to_a_map.get(question_text)
            if specific_answer:
                qa_pair["model_answer"] = specific_answer
            elif raw_answer_fallback is not None:
                # If specific answer not found, but we have a raw fallback for the video
                qa_pair["model_answer"] = raw_answer_fallback
                print(f"Info: Using raw fallback answer for question in {video_path}: '{question_text[:50]}...'")
            else:
                qa_pair["model_answer"] = "Error: Specific answer not found or parsed, and no raw fallback available."
                if video_path in parsed_model_answers and raw_answer_fallback is None:
                    qa_pair["model_answer"] = "Error: Answer parsing successful but did not include this specific question."

    return answer_data

def is_correct(pred, answer, correct_answer_index):
    # Remove punctuation, keep only words, ignore case
    if answer.lower() in pred.lower():
        return True
    else:
        # Extract the first letter of the first word in pred (uppercase) as the predicted answer letter
        # and remove any non-alphanumeric characters first
        cleaned_pred_parts = re.sub(r'[^\w\s]', '', pred).split()
        if not cleaned_pred_parts: # Handle cases where pred might be empty after cleaning
            return False
        pred_letter = cleaned_pred_parts[0][0].upper()
        # Convert letter to index
        pred_index = LETTER_TO_INDEX.get(pred_letter, -1)
        # Check if the index matches
        if pred_index == correct_answer_index:
            return True
    return False
