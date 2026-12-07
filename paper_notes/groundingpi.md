# [GroundingPI: A Grounding Foundation Model towards Physical Intelligence with Visual Primitives](https://arxiv.org/abs/2609.39601)

## Key sentences and findings

- Visual grounding connects language to objects, locations, and interaction-relevant structures. (§1, p. 4.)
- Learn where to interact before limited action data teach how to act; better perceptual pretraining may let scarce demonstrations focus on control. This is the authors' interpretation of their transfer and data-efficiency results, not a separate measurement of perceptual versus motor-learning costs. (§5.2.3, p. 14; §5.3.3, p. 17; Appendix C.1, p. 34.)
- Precise grounding matters: GroundingPI is a foundation for precise, language-conditioned perception. (§3.1, p. 6.)
- Even System 1 needs precise grounding. The proposed role is to supply perception for execution, not to replace the complete controller. (Appendix D.4, pp. 38–39.)
- Prioritize precise spatial perception before action learning: with 50% of RoboCasa-GR1 demonstrations, GroundingPI reaches 28.75% success, exceeding every compared backbone at 75% demonstrations. **先做题，再上路。** (§5.2.3, p. 14; Appendix C.1, p. 34.)
- Generalization tracks perceptual gains most closely as grounding-training exposure increases. Across four checkpoints, OOD success improves monotonically, while ID success drops at the final checkpoint. This is not an established scaling law. (§5.3.1, p. 15; Appendix C.2, Table 16, p. 34.)
- The OCR/layout/GUI group alone transfers poorly, but removing it causes the largest manipulation losses. OCR as a perceptual catalyst is a hypothesis; the group-removal study does not isolate OCR. (§5.3.2, pp. 15–16; Appendices C.3–C.4, pp. 35–36.)
- Grounding transfer depends on both scale and composition. Dense grounding has strong marginal value; auxiliary supervision contributes in combination. (§5.3.2, pp. 15–16.)

## Personal takeaways and research ideas

These are Patrick's interpretations and proposals, not findings established by GroundingPI.

- Precise task-conditioned perception is central to grounding for physical interaction. I connect its interaction-relevant component to **affordance**: identifying where and how an agent could act. Grounding is broader than affordance; ordinary object localization and OCR need not describe feasible actions.
- Accurate perception does not always imply accurate action prediction. Affordance may provide part of the bridge between scene understanding and action, alongside dynamics, contact, and feedback control.
- Research idea: use deterministic geometric or trajectory-based pipelines to generate affordance supervision. My comparison is graspability supervision in GraspNet; a driving analogue could use counterfactual PET (post-encroachment time) under a nominal trajectory to annotate dense turnability. The GraspNet comparison requires its own citation before publication, and the proposed driving labels require validation, including their dependence on the nominal trajectory and other agents' assumed motion.
- Useful shorthand for the output interface: boxes, points, and text. These are output primitives, not the paper's complete taxonomy of spatial-training tasks. (§3.1, p. 6; Appendix A.2, Table 7, p. 26.)
- A compact specialist can match or exceed a frontier generalist on an evaluated capability: GroundingPI scores 73.68 versus GPT-6 Astra's 71.54 on the paper's aggregate grounding evaluation. This does not imply general capability parity or dominance on every task; Astra's size is unknown in the paper. GroundingPI's complete parameter count is 4.844B, although it is branded as 4B. (§5.1; Appendix A.2, Table 9, p. 27; Appendix D.4, p. 39.)

## Questions and answers

### 1. Does “4B” include the visual encoder?

- **“4B” names the Qwen3-4B language-backbone family.** The complete multimodal model has **4,843,664,384 parameters**: vision encoder 401,214,464; projector 27,267,584; decoder excluding vocabulary matrices 3,633,511,936; input embedding 390,835,200; output head 390,835,200. The input and output vocabulary matrices are untied. (Appendix A.2, Table 9, p. 27.)
- In rounded billions: **0.401 vision + 0.027 projector + 3.634 decoder + 0.391 input embeddings + 0.391 output head = 4.844B**. The language-side subtotal is approximately 4.415B. (Same source.)

### 2. Can Astra clean language-related labels or relabel high-loss examples?

- **Proposed use: yes, as a candidate reviewer/annotator, with validation.** Route ambiguous or high-loss examples to a capable teacher for semantic review; retain verified fields and request more evidence for disagreements. This follows the paper's multi-teacher, field-level validation approach, but the paper does not establish Astra specifically as its cleaning teacher or test high-loss relabeling. (§3.2, p. 6; Appendix A.3, p. 27.)
- **Do not discard an example solely because Astra fails, or overwrite its label solely because training loss is high.** Either can indicate a hard valid example, model error, or bad annotation. The paper states: “Multi-teacher agreement supports validation but does not guarantee annotation correctness.” Validate semantics, geometry, and coverage separately; quarantine unresolved supervision. (Exact quotation: Appendix A.3, p. 27; recommendation is our interpretation.)

### 3. What data are mixed in Stages 1–4?

- **Stages 1–2:** Stage 1 uses image-caption pairs and trains only the projector. Stage 2 mixes text-only and general image–text data and trains all modules; its loss sums separately normalized text and multimodal losses. (Appendix A.4, pp. 27–28; Table 10, p. 29.)
- **Stages 3–4:** Stage 3 jointly uses general visual QA/instruction following, image captions, and videos, without a separate text-only quota or spatial-specialization mixture. Stage 4 trains all modules on detection, GUI grounding, referring-expression grounding, referring-expression pointing, OCR, document layout, dense pointing/counting, and visual prompting. These sections disclose categories, not a complete named-dataset inventory or mixing ratios; evaluation benchmarks must not be substituted for training datasets. RL follows Stage 4 as a separate phase. (Appendices A.4–A.6, pp. 27–29.)

### 4. What is the difference between R_set and R_strict?

- **R_set: “Did you cover the target objects?”** For each ground-truth object, take its best-overlapping prediction, then check the predicted class; combine overlaps into a soft precision/recall-style coverage score. It permits prediction reuse across references and can exceed one, so it is not ordinary one-to-one detection F1. (Appendix A.6.1, p. 30.)
- **R_strict: “Are the detections precise and the response well formed?”** It combines detection F1 at IoU 0.50/0.75/0.95, matched-box IoU, format, count, and ordering, with duplicate/oversized-box penalties. GRPO separately standardizes both rewards within each prompt's eight samples, weights them 0.7 for set coverage and 0.3 for strict quality, then standardizes across the response batch. These are complementary rewards within the same RL objective. (Appendices A.6–A.6.1, pp. 29–30; Table 12.)

### 5. What is the paper saying about autonomous-driving transfer?

- The exact sentence is: “This modest, consistent gain suggests that embodied specialization alone need not supply the perception most useful for driving.” GroundingPI's average open-loop L2 is 0.296 m versus Qwen3-VL's 0.301 m and RynnBrain's 0.308 m. Meaning: being pretrained specifically for embodied tasks does not guarantee the best driving representation; precise grounding pretraining can also help. (§5.2.1, p. 12.)
- **Support for a perception-focused foundation-model approach, with limited evidence.** This comparison motivates choosing relevant pretraining objectives; it does not reject foundation models or establish that grounding universally wins. The driving test uses the current front camera and ego history to predict future waypoints offline; it does not demonstrate closed-loop driving gains, road-sign-reading causality, or deployment latency. (Appendix B.1, pp. 31–32; Appendix E, p. 39.)

### 6. How is the controlled backbone comparison connected to the action expert?

- **Yes to layer-wise cross-attention; no to assuming a wholly frozen backbone.** One backbone pass supplies eight evenly spaced relative-depth hidden states. Each is normalized/projected, given a depth embedding, and resampled into 64 tokens of width 1024. A shared π-style Action DiT alternates eight cross-attention blocks with eight action self-attention blocks. Conditions are cached for the four denoising steps within that observation. (Appendix B.2.1–B.2.2, pp. 32–33; Table 14.)
- **Backbone adaptation is included:** Table 15 specifies learning rates of 1e-5 for “adapted backbone parameters” and 1e-4 for the action expert/interface. It does not enumerate the exact trainable backbone subset or establish full-backbone fine-tuning. Action data, expert architecture, training budget, and inference procedure are matched; native heads and model-specific raw-text/proprioceptive cross-attention bypasses are removed. This is their controlled π-style construction, not proof of an identical π0.5 implementation. (§5.2.2, p. 12; Appendix B.2, pp. 32–33.)
