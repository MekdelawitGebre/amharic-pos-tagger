# Task 7: Error Analysis Report

- **WIC test errors**: 6 representative errors analysed.
- **GPAC manual error analysis**: COMPLETE.

## Selected Errors

  source   word  gold predicted                                                   primary_cause                                               secondary_factors                                                                                                                          evidence
WIC test በበሽታውና    NP       NPC                                  unknown word (rich morphology) first-order limit: two previous tags favour gold tag (possible)                 unknown word, class <UNK-PREP-CONJ>; gold tag training count 26730; after PUNC: P(gold)=0.312, P(predicted)=0.060
WIC test    የጋራ   ADJ        NP                      ambiguous word: the tag depends on context                                                            none  training tags of word {'NP': 17, 'ADJ': 12, 'ADJP': 9}; gold tag training count 7228; after N: P(gold)=0.044, P(predicted)=0.157
WIC test     ምቹ     N       ADJ first-order limit: two previous tags favour gold tag (possible)                      ambiguous word: the tag depends on context              training tags of word {'ADJ': 20, 'N': 5}; gold tag training count 56925; after N: P(gold)=0.292, P(predicted)=0.044
WIC test   ሁሉንም PRONC       ADJ                             rare tag with few training examples                      ambiguous word: the tag depends on context  training tags of word {'ADJ': 4, 'PRONC': 3, 'ADJC': 2}; gold tag training count 52; after NP: P(gold)=0.000, P(predicted)=0.042
WIC test  ከህክምና    NC        NP          context/smoothing: gold tag rarely seen with this word                                                            none                        training tags of word {'NP': 2}; gold tag training count 3661; after NC: P(gold)=0.013, P(predicted)=0.258
WIC test      ።  CONJ      PUNC   tokenisation/preprocessing: punctuation tagged inconsistently                      ambiguous word: the tag depends on context training tags of word {'PUNC': 6428, 'V': 2, 'NUMC': 1}; gold tag training count 1088; after V: P(gold)=0.003, P(predicted)=0.651
    GPAC    ጥቂት   ADV       ADJ                      ambiguous word: the tag depends on context                                                            none          training tags of word {'ADJ': 4, 'ADV': 1}; gold tag training count 1841; after START: P(gold)=0.032, P(predicted)=0.033
    GPAC     ኪሱ     N        VP                 unknown word (rich morphology) and domain shift first-order limit: two previous tags favour gold tag (possible)                           unknown word, class <UNK>; gold tag training count 56925; after PREP: P(gold)=0.249, P(predicted)=0.178
    GPAC   አሰቡና    VC        NC                             rare tag with few training examples                 unknown word (rich morphology) and domain shift                         unknown word, class <UNK-CONJ>; gold tag training count 152; after ADJ: P(gold)=0.001, P(predicted)=0.032

## Smoothing Analysis

Task 2 Alpha Comparison (Validation):
 alpha  k  normalise unk_mode  val_accuracy  val_macro_f1  val_unknown_accuracy
 1.000  1       True  classes      0.809723      0.472046              0.562751
 0.100  1       True  classes      0.839382      0.550865              0.568768
 0.010  1       True  classes      0.842201      0.578530              0.570487
 0.001  1       True  classes      0.842619      0.601954              0.570774

Effect of add-alpha smoothing:
- pi: adds alpha to sentence-initial tag counts; prevents 0 start probability.
- A: adds alpha to tag-to-tag transitions; prevents 0 transition probability.
- B: adds alpha to word-tag emissions; reserves mass for <UNK> classes.
- Selected alpha=0.001 achieves highest validation accuracy (84.26%) and macro F1 (0.6020).
  Excessive smoothing (alpha=1.0, 80.97%) flattens informative lexical/transition differences.

## Improvement Suggestions

- Second-order (trigram) HMM with interpolation to use two previous tags.
- Suffix and prefix based unknown-word model instead of a few fixed classes.
- Morphological segmentation to split prepositions, conjunctions and articles.
- Discriminative taggers (MaxEnt/MEMM, CRF) with prefix, suffix and neighbour features.
- Correct annotation inconsistencies in WIC and annotate some non-news text.