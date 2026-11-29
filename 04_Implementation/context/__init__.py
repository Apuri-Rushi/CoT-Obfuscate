"""LLM contextual representation pipeline (Milestone 6 minimum viable implementation, D49).

defender-known operator profile --(schema validation)--> prompt --(TinyLlama 1.1B Chat, GGUF Q4_K_M,
llama.cpp, greedy)--> concise context description --(all-MiniLM-L6-v2)--> 384-d unit-norm embedding
--(cache)--> appended to the RL observation once per episode (outside the 1 s decision loop).
"""
