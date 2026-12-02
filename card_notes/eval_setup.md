**Evaluation setup.** IMaSC test = every clip of the held-out speaker *Vidhya*
(3242 clips); FLEURS = the full `ml_in` test split (958 clips). Greedy decoding,
fp16, batch size 8; clips over 30 s (14 in FLEURS) are transcribed in 30 s chunks.
