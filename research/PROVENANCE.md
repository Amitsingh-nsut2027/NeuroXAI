# Recovered research evidence

Source inspection on 6 December 2026 found:

- `phase2_best.keras`: full functional ResNet50 checkpoint, 217,799,072 bytes, saved with Keras 3.13.2 on 2 December 2026. Checksum is in `provenance.json`.
- `BTP_XAI_Results_v6.zip`: complete historical evaluation and XAI result artifacts. Top-level CSV, PNG and NPZ files were copied unchanged into this folder; per-image archive subdirectories were not required for the app.
- `brain-tumor-xai-btp-2026 (1).ipynb`: recovered research code. Code cells are preserved in `notebook_code.py` as evidence, not as an executable website module. It includes Kaggle/Colab-specific paths and old cells; do not run it wholesale locally.
- `archive`: local research images. The full dataset is not copied into this deliverable.
- The referenced ChatGPT chat described 89.99% accuracy and the expected preprocessing; those claims were checked against artifacts rather than taken as proof.

## Conflicting runs

The V6 classification report and test prediction CSV agree on 1,421 correct predictions out of 1,579, accuracy 0.8999366687777074, macro F1 0.897748628886629. The newer notebook's later cells (58–59) report a separate phase-2 run with 1,420 correct, accuracy 0.8993033565547816 and macro F1 0.897325. Training history validation losses also differ between these runs. The app retains V6 metrics as historical, never blends the runs and only claims current-checkpoint agreement after full replay against image hashes.

## Preprocessing evidence

Cell 12 of the newer notebook decodes with `tf.io.decode_image(channels=3, expand_animations=False)`, applies `tf.image.resize` to 224×224, then ResNet50 `preprocess_input`. Class indices are glioma=0, meningioma=1, notumor=2, pituitary=3. Training augmentation is not used for validation/testing. This supersedes the older downloaded notebook's `/255` code.

## Explanation evidence

Cell 17 constructs Grad-CAM from pre-softmax logits, `conv5_block3_out`, penultimate features and the final Dense kernel/bias. Cell 21 uses LIME on 49 fixed grid regions with 1,000 perturbations and black masking. Cell 34 uses SHAP permutation attribution over the same regions, 990 evaluations and an all-zero mask background. The website follows those methods and reports diagnostics.

The artifacts include 100-image faithfulness experiments using black and blurred baselines, adjusted pairwise comparisons, baseline interaction analyses and random-order controls. Their rankings depend on evaluation setup; the website makes no universal superiority claim.

## Validation evidence

`checkpoint_verification.json`, when generated, records a full or partial replay. Only `matches_archive: true`, with `full_replay: true`, applies to a fully verified matching checkpoint fingerprint. `smoke_result.json`, when generated, records a real local-image inference/explanation run. It is a technical integration check, not a new model evaluation or clinical finding.

## Completed full replay

The recovered checkpoint reproduced all 1,579 archived predicted classes on the hash-checked local test images. Accuracy remained 1,421/1,579. The maximum confidence difference was 8.881674194327616e-06. Full structured results and the checkpoint fingerprint are in `checkpoint_verification.json`. This verifies software/artifact agreement, not external or clinical validation.
