# Abstract bullets (7)

Raw material for the abstract. Bullets, not sentences to paste. Each points to its claim.

1. **Question.** Does installing a behavior in weight space (LoRA) vs activation space (CAA) change which circuit carries it, and does the locus predict how the behavior fails? → framing, `CLAUDE.md` "What this repo is about"
2. **Instrument, one clause.** Llama-3.2-3B, behavioral axis built from three Stoic corpora, measured at style, content, a judge-free forced-choice decision instrument, and circuit level. Stoic text is the instrument, not the subject. → `claims.md` setup
3. **Methods finding.** A silent `generation_config` fallback decoded steered and baseline text differently and manufactured CAA effects (content +0.41 to +0.77, style +1.00 to +1.58) that do not survive matched decoding. → Claim 1
4. **Locus contrast at one dose.** At coefficient 0.11, CAA did not move 40-item forced-choice decisions (all p > 0.25). LoRA did on the same items (Seneca Δlog-odds t=2.39), with no control arm. → Claim 2
5. **Pre-registered test.** At n=100, Seneca's adapter-specific shift tracks the options' wording (idiom vs plain, p=0.0149, Holm) and not their content (reasoning cell CI excludes +0.15). Marcus and Epictetus show no axis effect. → Claim 3
6. **Controls.** Fine-tuning on unrelated text also moves the choice, and one control moves it more than any philosopher adapter (−0.2047, p=0.0151). → Claim 3
7. **Altitude and open items.** 3B probe, one behavioral axis, one CAA dose, circuit evidence is a pilot (2 and 10 items). Not a mitigation. → `outline.md` Limitations

- Possible cut if length is tight: bullet 2 merges into 1, bullet 7 shrinks to the altitude clause.
- Do not let bullet 4 read as "CAA cannot move decisions". It is one dose.
