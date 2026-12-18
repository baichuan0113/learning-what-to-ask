---
license: cc-by-4.0
language:
  - en
task_categories:
  - question-answering
pretty_name: mt_puzzles
dataset_info: null
configs:
  - config_name: circuit_decoding
    data_files:
      - split: test
        path: circuit_decoding/test*
  - config_name: movie_recommendation
    data_files:
      - split: test
        path: movie_recommendation/test*
  - config_name: twenty_questions
    data_files:
      - split: test
        path: twenty_questions/test*
  - config_name: word_chaining
    data_files:
      - split: test
        path: word_chaining/test*
  - config_name: word_guess
    data_files:
      - split: test
        path: word_guess/test*
tags:
  - multi_turn
  - reasoning
  - word_guess
  - movie_recommendation
  - question_answering
  - twenty_questions
  - circuit_decoding
  - croissant
---

# Multi-Turn Puzzles: Evaluating Interactive Reasoning and Strategic Dialogue in LLMs

MT-Puzzles is a novel benchmark comprising a suite of multi-turn tasks each designed to test specific reasoning, interactive dialogue, and information-seeking abilities:

1. **Word Guess** Guess the secret word in min attempts while environment gives feedback on how close the guess is at each turn.
2. **Movie Recommendation:** Probe the user to decode the user preference function for N turns. Pick a movie for the same user at N+1 turn.
3. **Circuit Decoding:** Probe the C different boolean circuits for N turns. Predict the joint truth table of all the circuits at N+1 turn.
4. **Word Chaining:** Model and user take turns choosing allow-listed words that start with the last letter of the previously chosen word.
5. **Twenty Questions:** Model chooses a secret word. The user asks questions to determine what the word is.

## Instructions and Last Turn Prompts

Each task's instruction and last turn prompt (if applicable) can be found in the text file in the task's directory.

Word Guess: [Instruction 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/word_guess/instruction.txt)

Movie Recommendation: [Instruction 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/movie_recommendation/instruction.txt) and [Last Turn Prompt 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/movie_recommendation/last_turn_prompt.txt)

Circuit Decoding: [Instruction 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/circuit_decoding/instruction.txt) and [Last Turn Prompt 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/circuit_decoding/last_turn_prompt.txt)

Word Chaining: [Instruction 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/word_chaining/instruction.txt)

Twenty Questions: [Instruction 🔗](https://huggingface.co/datasets/arianhosseini/mt_puzzles/blob/main/twenty_questions/instruction.txt)

-----------------

Paper: [arxiv.org/abs/2508.10142](arxiv.org/abs/2508.10142)