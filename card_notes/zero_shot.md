**Why is zero-shot WER above 100%?** Even with `language="malayalam"` forced, the
base turbo model often writes the Malayalam speech phonetically in Devanagari
script (7 of the 10 saved IMaSC examples and 7 of 10 FLEURS examples) and
sometimes repeats itself, so it inserts more errors than there are reference words.
