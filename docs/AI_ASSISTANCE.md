# Generative AI assistance statement

*Template for the report. Edit it so that it describes accurately what **you** did.*

This project was developed with the help of **Claude (Anthropic, model Claude Opus 5.5)**, used as a coding and writing assistant in the Claude Code desktop app in December 2026.

**What the AI assistant did**
- Proposed the project plan: dataset choice, class list, protocol and runtime estimate. I reviewed and approved it before any code was written.
- Checked the dataset sources and licenses on the web (GTSRB/GTSDB official pages, Udacity repository license), and wrote the download script.
- Wrote most of the Python code in `src/`: data pipeline, feature extraction, model pipelines, nested cross-validation, statistical tests, robustness experiments, decision rules, demo. It also wrote the notebook generator.
- Ran the pipeline on my laptop, fixed errors it ran into, and produced the figures and tables in `results/`.
- Drafted documentation: README, license notes, ethics notes, the list of key findings, and a first draft of the final report.
- After seeing the robustness results, it proposed and ran an extra *post-hoc* experiment: averaging the SVM and small-CNN probabilities. This is reported separately from the pre-planned benchmark and labelled as exploratory.

**What I did**
- Defined the project idea, requirements and contribution track (D: robustness and ablation).
- Reviewed and approved the plan and dataset choices, including accepting the license limitations of GTSRB/GTSDB.
- *[Describe your own review: e.g. "read and tested every module", "changed the decision rules for X", "re-ran the benchmark", "wrote the report text in my own words", "checked the statistics".]*
- Interpreted the results, reviewed and edited the report draft, and made the slides. *[Adjust to what you actually did.]*

**Verification.** All numbers in the report come from running the code in this repository, not from the AI's text. Each result can be regenerated with the commands in the README, using the seeds in `config.yaml`.

**Responsibility.** I am responsible for the content of this project, including any errors the AI assistance may have introduced.
